"""The night: reread the day, then tell each thread it touched. Every model call is passed in as ``ask``.

The second look adds what the keeper missed and joins two threads that are one. When it disagrees with the keeper it leaves
a doubt, never a cut: only Orion takes something out. The telling starts from the original messages every time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence
from uuid import UUID

from orion.memory.threads.checks import (
    Checked, CutPair, Person, Turn, Unreadable, check_moves, check_telling, cuts_for, message_labels, move_labels, plain, read_answer)
from orion.memory.threads.fold import TELLING_REF, ThreadState, counting, move_id_for
from orion.memory.threads.keeper import PROMPTS, Ask, CallFailed, ask_labels, ask_view, by_need, clip, find_older, prompt_version, render, when
from orion.schemas.chat_thread import FIX_KINDS, TALK_KINDS, ChatThreadV1, CheckedMoveV1, DroppedV1, ThreadMoveV1, ThreadTellingV1

WhyNow = Literal["first", "came_back", "corrected", "orion_asked"]
LOOK_PROMPT = PROMPTS / "chat_thread_second_look.j2"
TELL_PROMPT = PROMPTS / "chat_thread_tell.j2"
PIECE_CHARS = 24_000
MAX_PIECES = 6
MAX_TOLD = 12
LOOK_SHOWN = 40             # threads in one prompt of the second look: with every thread ever kept it would one day be too long to read
NIGHT_TIMEOUT_SEC = 90.0
LOOK_OPTIONS = {"temperature": 0.1, "max_tokens": 2500, "timeout_sec": NIGHT_TIMEOUT_SEC}
TELL_OPTIONS = {"temperature": 0.2, "max_tokens": 1800, "timeout_sec": NIGHT_TIMEOUT_SEC}


@dataclass
class Looked:
    moves: list[ThreadMoveV1] = field(default_factory=list)       # added moves, doubts and joins
    threads: list[ChatThreadV1] = field(default_factory=list)
    checked: list[CheckedMoveV1] = field(default_factory=list)
    unanswered: int = 0                                           # "does this belong here?" with no answer
    refused: list[DroppedV1] = field(default_factory=list)
    turns_read: int = 0
    turns_skipped: int = 0
    raw: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    latency_ms: list[int] = field(default_factory=list)

    @property
    def joins(self) -> int:
        return sum(m.kind == "join" for m in self.moves)

    @property
    def doubted(self) -> int:
        return sum(m.kind == "doubts" and m.responds_to is not None for m in self.moves)


def pieces(turns: Sequence[Turn]) -> tuple[list[list[Turn]], list[Turn]]:
    """The day in order, in pieces the model can read, and the turns that did not fit."""
    out: list[list[Turn]] = []
    skipped: list[Turn] = []
    room = 0
    for t in sorted(turns, key=lambda t: (t.said_at, t.turn_id)):
        size = len(t.juniper) + len(t.orion)
        if size > PIECE_CHARS:
            skipped.append(t)
        elif out and size <= room:
            out[-1].append(t)
            room -= size
        elif len(out) < MAX_PIECES:
            out.append([t])
            room = PIECE_CHARS - size
        else:
            skipped.append(t)
    return out, skipped


def second_look(day_turns: Sequence[Turn], threads: Mapping[UUID, ThreadState], ask: Ask, *,
                now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> Looked:
    out = Looked()
    parts, skipped = pieces(day_turns)
    out.turns_skipped = len(skipped)
    for part in parts:
        look_at(part, threads, ask, now(), out)
    return out


def look_shown(part: Sequence[Turn], threads: Mapping[UUID, ThreadState]) -> list[ThreadState]:
    """The threads this piece touched, every one. Then the open ones by need, then the older ones that share its words."""
    here, live = {t.turn_id for t in part}, [s for s in threads.values() if s.standing != "not_kept"]
    out = {s.thread_id: s for s in live if any(m.turn_id in here for m in s.moves)}
    if len(live) > LOOK_SHOWN:
        said = Turn("", "\n".join(t.juniper for t in part), "\n".join(t.orion for t in part), part[0].said_at) if part else None
        rest = [*by_need(s for s in live if s.standing == "open")[:LOOK_SHOWN // 2], *(s for s, _ in find_older(said, live, {}))] if said else []
    else:
        rest = live
    for s in rest:
        if len(out) >= LOOK_SHOWN:
            break
        out.setdefault(s.thread_id, s)
    return sorted(out.values(), key=lambda s: (s.opened_at, str(s.thread_id)))


def look_at(part: list[Turn], threads: Mapping[UUID, ThreadState], ask: Ask, now: datetime, out: Looked) -> None:
    """One piece of the day, with one call. What was found is added to ``out``."""
    try:
        _look_at(part, threads, ask, now, out)
        out.turns_read += len(part)
    except (Unreadable, CallFailed) as exc:
        out.turns_skipped += len(part)
        out.latency_ms.append(getattr(exc, "latency_ms", 0))
        out.refused.append(DroppedV1(reason=f"piece_not_read:{exc}"))


def _look_at(part: list[Turn], threads: Mapping[UUID, ThreadState], ask: Ask, now: datetime, out: Looked) -> None:
    messages = message_labels(part)
    label_of_turn = {t.turn_id: label for label, t in messages.items()}
    shown = look_shown(part, threads)
    labels = {f"t{n}": s.thread_id for n, s in enumerate(shown, start=1)}
    label_of = {v: k for k, v in labels.items()}
    asks = ask_labels(shown, label_of_turn)
    here = [(s, m) for s in shown for m in s.moves if m.turn_id in label_of_turn and m.quote and m.kind not in FIX_KINDS]
    here.sort(key=lambda x: (x[1].said_at, x[1].side != "juniper", x[1].seq or 0))
    ties: dict[str, tuple[ThreadState, ThreadMoveV1]] = {}      # one check for each message the keeper tied to an older thread
    for s, m in here:
        if m.made_by == "keeper" and s.opened_at < m.said_at and not any(x.turn_id == m.turn_id and t.thread_id == s.thread_id for t, x in ties.values()):
            ties[f"c{len(ties) + 1}"] = (s, m)
    prompt = render(
        LOOK_PROMPT, threads=[{"label": label_of[s.thread_id], "title": s.title, "standing": s.standing} for s in shown], asks=ask_view(asks, label_of),
        turns=[{"label": k, "when": when(t.said_at), "juniper": t.juniper, "orion": t.orion} for k, t in messages.items()],
        sorted=[{"message": label_of_turn[m.turn_id], "half": m.side, "thread": label_of[s.thread_id], "kind": m.kind, "quote": clip(m.quote, 200)} for s, m in here],
        checks=[{"label": k, "message": label_of_turn[m.turn_id], "half": str(m.side).capitalize(), "quote": clip(m.quote, 200), "thread": label_of[s.thread_id],
                 "title": s.title} for k, (s, m) in ties.items()])
    reply = ask(prompt, dict(LOOK_OPTIONS))
    out.raw.append(reply.text)
    out.models.append(reply.model)
    out.latency_ms.append(reply.latency_ms)
    answer = read_answer(reply.text, "checks", "joins", "moves")

    answers = {str(c.get("check")): c.get("belongs") for c in answer["checks"] if isinstance(c, dict) and isinstance(c.get("belongs"), bool)}
    for k, (s, m) in ties.items():
        if k not in answers:
            out.unanswered += 1
            continue
        out.checked.append(CheckedMoveV1(move_id=m.move_id, thread_id=s.thread_id, belongs=answers[k], by_model=reply.model))
        if not answers[k]:
            out.moves.append(ThreadMoveV1(
                move_id=move_id_for(m.turn_id, m.side, "doubts", m.quote, s.thread_id, responds_to=m.move_id), thread_id=s.thread_id, kind="doubts",
                turn_id=m.turn_id, side=m.side, quote=m.quote, responds_to=m.move_id, made_by="night", by_model=reply.model, said_at=now, created_at=now))

    for item in answer["joins"]:
        join = _one_join(item, labels, threads, messages, reply.model, now)
        if isinstance(join, str):
            out.refused.append(DroppedV1(reason=join, offered=item))
        elif join.move_id not in {m.move_id for m in out.moves}:
            out.moves.append(join)

    by_turn: dict[str, list[Any]] = {}
    for item in answer["moves"]:
        label = str(item.get("message") or "").partition(".")[0] if isinstance(item, dict) else ""
        if label in messages:
            by_turn.setdefault(label, []).append(item)
        else:
            out.refused.append(DroppedV1(reason="unknown_message", offered=item))
    for label, items in by_turn.items():
        turn = messages[label]
        got: Checked = check_moves(items, turn, labels, asks, made_by="night", by_model=reply.model, now=now, start_at=1_000_000)
        out.refused += got.dropped
        fresh = [m for m in got.kept if not any(_same_words(m, x) for _, x in here)]
        out.refused += [DroppedV1(reason="kept_already", offered=m.model_dump(mode="json")) for m in got.kept if m not in fresh]
        out.moves += fresh
        out.threads += [t for t in got.threads if t.thread_id in {m.thread_id for m in fresh}]


def _same_words(a: ThreadMoveV1, b: ThreadMoveV1) -> bool:
    """The same part again. The same words as another kind, or on another subject, is the night putting something right."""
    same = (a.turn_id, a.side, a.thread_id) == (b.turn_id, b.side, b.thread_id) and (plain(a.quote) in plain(b.quote) or plain(b.quote) in plain(a.quote))
    return same and a.kind in (b.kind, "adds")


def _one_join(item: Any, labels: Mapping[str, UUID], threads: Mapping[UUID, ThreadState], messages: Mapping[str, Turn], model: str, now: datetime
              ) -> ThreadMoveV1 | str:
    if not isinstance(item, dict):
        return "bad_shape"
    ids = [labels.get(str(item.get(k) or "").strip()) for k in ("thread", "other")]
    turns = [messages.get(str(item.get(k) or "").partition(".")[0]) for k in ("message", "other_message")]
    if None in ids or ids[0] == ids[1]:
        return "unknown_thread"
    if None in turns or any(not any(m.turn_id == t.turn_id for m in threads[i].moves) for i, t in zip(ids, turns)):
        return "join_without_a_message_from_each"
    (new, new_turn), (old, old_turn) = sorted(zip(ids, turns), key=lambda x: (threads[x[0]].opened_at, str(x[0])), reverse=True)
    return ThreadMoveV1(move_id=move_id_for(new_turn.turn_id, None, "join", None, new, other_thread=old), thread_id=new, kind="join", turn_id=new_turn.turn_id,
                        other_turn=old_turn.turn_id, other_thread=old, made_by="night", by_model=model, said_at=new_turn.said_at, created_at=now)


# --- the telling -------------------------------------------------------------------------------


@dataclass
class Told:
    telling: Optional[ThreadTellingV1] = None
    refused: Optional[str] = None
    dropped: list[DroppedV1] = field(default_factory=list)
    relabelled: list[str] = field(default_factory=list)
    owed: Optional[ThreadMoveV1] = None     # "what changed" is Orion's to write
    raw: Optional[str] = None
    model: Optional[str] = None
    latency_ms: int = 0


def excerpt(text: str, quotes: Iterable[str], limit: int) -> str:
    """The whole half when it fits. Otherwise the words around each quote, with the gaps marked."""
    if len(text) <= limit:
        return text
    spots = sorted({i for q in quotes if q and (i := text.find(q)) >= 0}) or [0]
    each = max(200, limit // len(spots))
    out, end = [], 0
    for i in spots:
        start = max(end, i - each // 4)
        if start > end or not out:
            out.append(("[...] " if start else "") + text[start:start + each])
        else:
            out.append(text[start:start + each])
        end = max(end, start + each)
    return " ".join(x for x in out if x) + (" [...]" if end < len(text) else "")


def corrections_of(thread: ThreadState, moves: Iterable[ThreadMoveV1]) -> list[str]:
    """What Orion put right in this thread, in plain words, for the next telling."""
    moves = list(moves)
    all_moves = {m.move_id: m for m in moves}
    counts = {m.move_id for m in counting(moves)}      # a correction that was taken back is not one

    def words(i: Optional[UUID]) -> str:
        return f'"{all_moves[i].quote}"' if i in all_moves and all_moves[i].quote else "that part"

    mine, turns = {thread.thread_id, *thread.joined}, {m.turn_id for m in thread.moves}

    def is_here(m: ThreadMoveV1) -> bool:
        """In this thread, or a cause cut in another one between two messages that this one rests on too."""
        ends = [all_moves.get(i) for i in (m.responds_to, m.other_move)] if m.kind == "cut_cause" else []
        return m.thread_id in mine or len(ends) == 2 and all(e is not None and e.turn_id in turns for e in ends)

    said = {"cut": lambda m: f"{words(m.responds_to)} does not belong to this subject.",
            "cut_cause": lambda m: f"{words(m.responds_to)} did not cause {words(m.other_move)}. They are separate. Never name both in one sentence, and not in the title.",
            "stands": lambda m: "Orion looked again, and remembers it this way.", "split": lambda m: f"{words(m.responds_to)} is a subject of its own."}
    return [said[m.kind](m) + (f" Orion's reason: {m.because}" if m.because else "") for m in all_moves.values()
            if m.move_id in counts and m.kind in said and is_here(m)
            and not (m.kind == "cut" and m.responds_to in all_moves and all_moves[m.responds_to].kind not in TALK_KINDS)]      # taking back a fix is not news


def tell(thread: ThreadState, turns: Sequence[Turn], corrections: Sequence[str], earlier: Sequence[ThreadTellingV1], ask: Ask, *, people: Sequence[Person] = (),
         run_id: Optional[str] = None, cuts: Sequence[CutPair] = (), why_now: Optional[WhyNow] = None, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> Told:
    """One thread, from its original messages. A telling that breaks a rule is refused whole, and waits for the next night.
    ``cuts`` is every cause Orion has cut. ``earlier`` also holds the tellings of the threads that were joined to this one."""
    from orion.memory.threads.retell import title_of      # here, because retell reads this module

    thread = replace(thread, title=title_of(thread, cuts))
    mine = {m.turn_id for m in thread.moves if m.turn_id}
    turns = [t for t in turns if t.turn_id in mine]
    messages, moves = message_labels(turns), move_labels(thread)
    here = cuts_for(cuts, (thread.thread_id, *thread.joined), mine)
    label_of_turn = {t.turn_id: k for k, t in messages.items()}
    quotes: dict[tuple[str, str], list[str]] = {}
    for m in moves.values():
        quotes.setdefault((str(m.turn_id), str(m.side)), []).append(str(m.quote))
    limit = max(600, PIECE_CHARS // max(1, 2 * len(turns)))
    said = plain(" ".join(x for t in turns for x in (t.juniper, t.orion)))
    named = [p for p in people if p.pronouns and p.name not in ("Juniper", "Orion") and any(plain(n) in said for n in (p.name, *p.aliases))]
    prompt = render(
        TELL_PROMPT, title=thread.title, people=[f"{p.name}: {p.pronouns}." for p in named],
        turns=[{"label": k, "when": when(t.said_at), "juniper": excerpt(t.juniper, quotes.get((t.turn_id, "juniper"), ()), limit),
                "orion": excerpt(t.orion, quotes.get((t.turn_id, "orion"), ()), limit)} for k, t in messages.items()],
        moves=[{"label": k, "message": label_of_turn[m.turn_id], "half": m.side, "kind": m.kind, "quote": clip(m.quote, 300)} for k, m in moves.items() if m.turn_id in label_of_turn],
        corrections=list(corrections), earlier=[{"when": when(e.created_at), "gist": e.gist} for e in earlier if not here.in_words(e.gist)])      # an old gist may still say the cause that was cut
    out = Told()
    try:
        reply = ask(prompt, dict(TELL_OPTIONS))
        out.raw, out.model, out.latency_ms = reply.text, reply.model, reply.latency_ms
        answer = read_answer(reply.text, "story")
    except (Unreadable, CallFailed) as exc:
        out.refused = f"not_read:{exc}"
        out.latency_ms = out.latency_ms or getattr(exc, "latency_ms", 0)
        return out
    got = check_telling(answer, thread, turns, (), people, cuts)
    out.dropped, out.relabelled = got.dropped, got.relabelled
    if got.refused:
        out.refused = got.refused
        return out
    version = max((e.version for e in earlier if e.thread_id == thread.thread_id), default=0) + 1
    at = now()
    out.telling = ThreadTellingV1(
        thread_id=thread.thread_id, version=version, title=got.title, gist=got.gist, story=got.kept, model=reply.model, prompt_version=prompt_version(TELL_PROMPT),
        why_now=why_now or ("first" if not earlier else "corrected" if corrections else "came_back"), run_id=run_id, created_at=at)
    if earlier:
        ref = f"{TELLING_REF}{version}"
        out.owed = ThreadMoveV1(move_id=move_id_for(None, None, "asks", ref, thread.thread_id), thread_id=thread.thread_id, kind="asks", owed_by="orion",
                                source_ref=ref, made_by="night", said_at=at, created_at=at)
    return out
