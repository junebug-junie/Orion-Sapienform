"""The keeper: one saved turn in, its moves out. One model call, passed in as ``ask``.

What the keeper is shown is chosen here and written down by id (``ThreadKeepV1.shown``). With those ids and the moves up to
``seen_through_seq``, ``prompt_again`` builds the same prompt, so a later correction can become a clean example.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from uuid import UUID
from zoneinfo import ZoneInfo

from orion.memory.threads.checks import Checked, OpenAsk, Turn, Unreadable, check_moves, plain, read_answer
from orion.memory.threads.fold import ThreadState, fold
from orion.schemas.chat_thread import ChatThreadV1, FoundThreadV1, KeeperShownV1, LeftOutV1, ThreadKeepV1, ThreadMoveV1

PROMPTS = Path(__file__).resolve().parents[2] / "cognition" / "prompts"
KEEP_PROMPT = PROMPTS / "chat_thread_keep.j2"
TZ = ZoneInfo("America/Denver")
RECENT_TURNS = 6
OPEN_SHOWN = 12
OLDER_SHOWN = 3
KEEP_TIMEOUT_SEC = 20.0
KEEP_OPTIONS = {"temperature": 0.1, "max_tokens": 1200, "timeout_sec": KEEP_TIMEOUT_SEC}
CONTEXT_CHARS = 700      # of each half of an earlier turn. The new turn is always whole


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    latency_ms: int = 0
    prompt_tokens: int = 0
    answer_tokens: int = 0


# ask(prompt, options) -> Reply. ``Unreadable`` is an answer that was cut off. ``NotAsked`` is a call the background route
# refused, which is not a try. Any other error is a try that failed.
Ask = Callable[[str, dict], Reply]
Embed = Callable[[str], Optional[Sequence[float]]]


class NotAsked(RuntimeError):
    """The machines were hot or busy, and no model was asked."""


class CallFailed(RuntimeError):
    """The model was asked and gave no answer in time."""


@dataclass
class Kept:
    keep: ThreadKeepV1
    moves: list[ThreadMoveV1] = field(default_factory=list)
    threads: list[ChatThreadV1] = field(default_factory=list)


def template_id(path: Path) -> str:
    """The git blob id of the file, the same as ``git hash-object``, so ``git cat-file -p`` gives the old template back."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def prompt_version(path: Path) -> str:
    """Its name and the file's git blob id, so a changed prompt can not keep its version."""
    name = re.search(r"prompt_version:\s*(\S+)", path.read_text(encoding="utf-8")[:200])
    return f"{name.group(1) if name else path.stem}@{template_id(path)}"


@lru_cache(maxsize=8)
def _template(path: Path):
    from jinja2 import Environment, StrictUndefined

    return Environment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True).from_string(path.read_text(encoding="utf-8"))


def render(path: Path, **values: Any) -> str:
    return _template(path).render(**values)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def half_sha(text: str) -> Optional[str]:
    """A half with no text has none, which is not the same as a hash that matches nothing."""
    return sha(text) if text.strip() else None


def when(at: datetime) -> str:
    return at.astimezone(TZ).strftime("%A %d %B, %H:%M")


def ago(then: datetime, now: datetime) -> str:
    gone = now - then
    if gone < timedelta(minutes=90):
        return f"{max(0, int(gone.total_seconds() // 60))} minutes ago"
    if gone < timedelta(hours=36):
        return f"{round(gone.total_seconds() / 3600)} hours ago"
    return f"{round(gone.total_seconds() / 86400)} days ago"


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit * 2 // 3]} [...] {text[-limit // 3:]}"


# --- what it is shown --------------------------------------------------------------------------


def by_need(states: Iterable[ThreadState]) -> list[ThreadState]:
    """In doubt first, then what Orion owes, then what is owed to them, then the most recent."""
    def key(s: ThreadState):
        owes = {o.by for o in s.owed}
        return (0 if s.in_doubt else 1 if "orion" in owes else 2 if owes else 3, -s.last_touched.timestamp(), str(s.thread_id))

    return sorted(states, key=key)


_COMMON = frozenset("the and for that this with you your was are but not have has had they them she her his him its it's did does about just been from what when "
                    "then there here will would could should can our out all one get got like some into over also too very really yes okay".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W_][\w'-]*", plain(text)) if len(w) > 2 and w not in _COMMON}


def find_older(turn: Turn, older: Iterable[ThreadState], gists: Mapping[UUID, str], embed: Optional[Embed] = None) -> list[tuple[ThreadState, float]]:
    """Older threads that this message may be about, best first, by words and by meaning. ``embed`` None: by words only."""
    said = f"{turn.juniper}\n{turn.orion}".strip()
    mine, vector = _words(said), embed(clip(said, 2000)) if embed else None
    found = []
    for state in older:
        text = " ".join([state.title, gists.get(state.thread_id, ""), *(m.quote or "" for m in state.moves)])
        theirs = _words(text)
        score = len(mine & theirs) / math.sqrt(len(mine) * len(theirs)) if mine and theirs else 0.0
        if vector is not None and (other := embed(clip(text, 2000))) is not None:
            score += max(0.0, _cosine(vector, other))
        if score > 0:
            found.append((state, round(score, 6)))
    return sorted(found, key=lambda f: (-f[1], str(f[0].thread_id)))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    size = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def choose(turn: Turn, recent: Sequence[Turn], states: Mapping[UUID, ThreadState], older: Sequence[tuple[ThreadState, float]], seen_through_seq: int,
           tellings: Mapping[UUID, int] = {}) -> tuple[KeeperShownV1, LeftOutV1]:
    open_ones = by_need(s for s in states.values() if s.standing == "open")
    before = sorted((t for t in recent if t.turn_id != turn.turn_id), key=lambda t: (t.said_at, t.turn_id))[-RECENT_TURNS:]
    shown = KeeperShownV1(
        recent_turns=[t.turn_id for t in before], recent_halves={t.turn_id: (half_sha(t.juniper), half_sha(t.orion)) for t in before},
        open_threads=[s.thread_id for s in open_ones[:OPEN_SHOWN]],
        older_threads=[FoundThreadV1(thread_id=s.thread_id, rank=n, score=score) for n, (s, score) in enumerate(older[:OLDER_SHOWN], start=1)],
        seen_through_seq=seen_through_seq, now=turn.said_at)
    here = {*shown.open_threads, *(f.thread_id for f in shown.older_threads)}
    shown.tellings = {t: n for t, n in tellings.items() if t in here}
    return shown, LeftOutV1(open_threads=[s.thread_id for s in open_ones[OPEN_SHOWN:]], older_threads=[s.thread_id for s, _ in older[OLDER_SHOWN:]])


@dataclass(frozen=True)
class Input:
    prompt: str
    threads: dict[str, UUID]
    asks: dict[str, OpenAsk]


def ask_labels(states: Sequence[ThreadState], also_paid_in: Iterable[str] = ()) -> dict[str, OpenAsk]:
    """What is owed, and what was asked in the last few turns even if it was answered: a yes can follow an opinion."""
    recent = set(also_paid_in)
    found: list[tuple[datetime, OpenAsk]] = []
    for s in states:
        owed = {o.move_id: o for o in s.owed if not o.about_a_telling}
        found += [(o.since, OpenAsk(o.move_id, s.thread_id, o.kind, o.by, o.quote or "")) for o in owed.values() if o.quote]
        found += [(m.said_at, OpenAsk(m.move_id, s.thread_id, m.kind, str(m.owed_by), m.quote or "", paid=True)) for m in s.moves
                  if m.kind in ("asks", "proposes") and m.quote and m.turn_id in recent and m.move_id not in owed and m.responds_to is None]
    return {f"q{n}": a for n, (_, a) in enumerate(sorted(found, key=lambda f: (f[0], str(f[1].move_id))), start=1)}


def ask_view(asks: Mapping[str, OpenAsk], label_of: Mapping[UUID, str]) -> list[dict[str, str]]:
    name = {"juniper": "Juniper", "orion": "Orion", "other": "somebody else"}
    asker = {"juniper": "Orion", "orion": "Juniper", "other": "somebody"}
    return [{"label": label, "thread": label_of[a.thread_id], "who": asker[a.by], "verb": "proposed" if a.kind == "proposes" else "asked", "quote": clip(a.quote, 240),
             "owed": " (already answered)" if a.paid else f", {name[a.by]} owes the answer" if a.by != "other" else ", waiting for a fix"}
            for label, a in asks.items()]


def build_input(turn: Turn, turns: Mapping[str, Turn], states: Mapping[UUID, ThreadState], shown: KeeperShownV1) -> Input:
    """The prompt, from ids alone."""
    ordered = [states[t] for t in [*shown.open_threads, *(f.thread_id for f in shown.older_threads)]]
    labels = {f"t{n}": s.thread_id for n, s in enumerate(ordered, start=1)}
    label_of = {v: k for k, v in labels.items()}
    asks = ask_labels(ordered, shown.recent_turns)
    prompt = render(
        KEEP_PROMPT,
        threads=[{"label": label_of[s.thread_id], "title": s.title, "standing": s.standing, "touched": ago(s.last_touched, turn.said_at),
                  "lines": [f'{str(m.side).capitalize()}: "{clip(m.quote, 160)}"' for m in [m for m in s.moves if m.quote][-4:]]} for s in ordered],
        asks=ask_view(asks, label_of),
        recent=[{"when": when(t.said_at), "juniper": clip(t.juniper, CONTEXT_CHARS), "orion": clip(t.orion, CONTEXT_CHARS)}
                for t in (turns[i] for i in shown.recent_turns)],
        new={"when": when(turn.said_at), "juniper": turn.juniper, "orion": turn.orion})
    return Input(prompt, labels, asks)


def prompt_again(keep: ThreadKeepV1, turns: Mapping[str, Turn], moves: Iterable[ThreadMoveV1], threads: Iterable[ChatThreadV1]) -> str:
    """The prompt this row was answered from, built again out of what was saved. A half that was not there yet is left out again."""
    if keep.shown is None:
        raise ValueError("a turn that waits was never asked about")

    def as_read(turn: Turn, hers: Optional[str], orions: Optional[str]) -> Turn:
        return replace(turn, juniper=turn.juniper if hers else "", orion=turn.orion if orions else "")

    turns = {**turns, **{i: as_read(turns[i], *halves) for i, halves in keep.shown.recent_halves.items()}}
    turn = replace(as_read(turns[keep.turn_id], keep.juniper_sha256, keep.orion_sha256), said_at=keep.shown.now or turns[keep.turn_id].said_at)
    from orion.memory.threads.retell import with_titles      # here, because retell reads this module

    moves = [m for m in moves if m.seq is not None and m.seq <= keep.shown.seen_through_seq]
    states = with_titles(fold(moves, turn.said_at, threads), moves)
    return build_input(turn, turns, states, keep.shown).prompt


# --- the step ----------------------------------------------------------------------------------


def _only_orions(checked: Checked, threads: Mapping[UUID, ThreadState]) -> Optional[str]:
    """Take out what she said in threads we have: it was kept the first time. A thread that is new now keeps its first words, and a
    question that Orion answers here stays too."""
    answered = {m.responds_to for m in checked.kept if m.side == "orion"}
    again = [m for m in checked.kept if m.side == "juniper" and m.thread_id in threads and m.move_id not in answered]
    checked.kept = [m for m in checked.kept if m not in again]
    for m in again:
        checked.drop("read_before", {"half": "juniper", "quote": m.quote})
    return "nothing" if again and not checked.kept else None


def keep_turn(turn: Turn, recent: Sequence[Turn], threads: Mapping[UUID, ThreadState], older: Sequence[tuple[ThreadState, float]], ask: Ask, *,
              attempt: int = 1, read_no: int = 1, her_half_was_read: bool = False, seen_through_seq: int = 0, tellings: Mapping[UUID, int] = {}, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> Kept:
    """One turn. A refused call raises ``NotAsked``: no row, and no try used up. An answer nobody could read is ``failed``, and so is
    one that our own checks fell over: the answer is kept, so the fault can be found.

    ``her_half_was_read``: an earlier read of this turn kept what she said, and Orion's reply came later."""
    shown, left_out = choose(turn, recent, threads, older, seen_through_seq, tellings)
    inp = build_input(turn, {t.turn_id: t for t in [*recent, turn]}, threads, shown)
    checked, raw, model, latency = Checked(), None, None, 0
    try:
        reply = ask(inp.prompt, dict(KEEP_OPTIONS))
        raw, model, latency = reply.text, reply.model, reply.latency_ms
        checked = check_moves(read_answer(raw, "moves")["moves"], turn, inp.threads, inp.asks, by_model=model, now=now())
        outcome = checked.outcome
        if her_half_was_read:
            outcome = _only_orions(checked, threads) or outcome
    except (Unreadable, CallFailed) as exc:
        outcome = "failed"
        raw, model = raw or getattr(exc, "raw", None), model or getattr(exc, "model", None)
        latency = latency or getattr(exc, "latency_ms", 0)      # a call that timed out took its time too
        checked.drop(str(exc) or type(exc).__name__, None)
    except Exception as exc:
        if raw is None:
            raise      # no answer came, so this is not about one
        checked, outcome = Checked(), "failed"
        checked.drop(f"check_crashed:{type(exc).__name__}", None)      # the message could hold chat words
    keep = ThreadKeepV1(turn_id=turn.turn_id, read_no=read_no, outcome=outcome, attempts=attempt, shown=shown, input_sha256=sha(inp.prompt), asked_at=now(),
                        juniper_sha256=half_sha(turn.juniper), orion_sha256=half_sha(turn.orion), raw_answer=raw, dropped=checked.dropped, left_out=left_out, model=model,
                        prompt_version=prompt_version(KEEP_PROMPT), latency_ms=latency, finished_at=now())
    return Kept(keep, list(checked.kept), list(checked.threads))
