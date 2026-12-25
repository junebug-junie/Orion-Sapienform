"""What code refuses. The model offers, and this decides what may be kept.

Two rules run through it. A quote is the stored text, character for character: no quote is tidied into matching. And what is
refused is returned whole with its reason, never lost quietly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence
from uuid import UUID, uuid5

from pydantic import ValidationError

from orion.memory.threads.fold import ThreadState, move_id_for
from orion.schemas.chat_thread import (
    MAX_GIST_SENTENCES, MAX_STORY_SENTENCES, TALK_KINDS, CauseV1, ChatThreadV1, DroppedV1, MadeBy, MessageRefV1, StorySentenceV1, ThreadMoveV1)

_NS = UUID("b7b9a0a4-0f6c-4a4e-8a35-1a9f0f1f4c02")
TITLE_CHARS = 60


class Unreadable(ValueError):
    """An answer that was cut off or is not the JSON that was asked for. The turn is failed, never "nothing"."""

    def __init__(self, why: str, raw: Optional[str] = None, model: Optional[str] = None):
        super().__init__(why)
        self.raw, self.model = raw, model


@dataclass(frozen=True)
class Turn:
    """One exchange. Either half may be empty: Orion can speak first, and a reply can be lost."""

    turn_id: str
    juniper: str
    orion: str
    said_at: datetime

    def half(self, side: str) -> str:
        return self.juniper if side == "juniper" else self.orion


@dataclass(frozen=True)
class OpenAsk:
    """Something that was really asked or proposed, that an answer may point to."""

    move_id: UUID
    thread_id: UUID
    kind: str
    by: str
    quote: str
    paid: bool = False


@dataclass(frozen=True)
class Person:
    name: str
    pronouns: Optional[str] = None
    aliases: tuple[str, ...] = ()


@dataclass
class Checked:
    kept: list[Any] = field(default_factory=list)
    dropped: list[DroppedV1] = field(default_factory=list)
    threads: list[ChatThreadV1] = field(default_factory=list)     # the new threads that the kept moves open
    offered: int = 0
    # of a telling
    title: str = ""
    gist: str = ""
    refused: Optional[str] = None
    relabelled: list[str] = field(default_factory=list)            # why a sentence became Orion's own reading

    @property
    def outcome(self) -> Literal["kept", "nothing", "failed"]:
        return "kept" if self.kept else "failed" if self.offered else "nothing"

    def drop(self, reason: str, offered: Any) -> None:
        self.dropped.append(DroppedV1(reason=reason, offered=offered))


def read_answer(text: Optional[str], *lists: str) -> dict[str, Any]:
    """The model's text as an object that holds every list it was asked for."""
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text or "").strip()).strip()
    try:
        data = json.loads(raw, strict=False)
    except json.JSONDecodeError as exc:
        raise Unreadable(f"not_json:{exc.msg}") from None
    if not isinstance(data, dict):
        raise Unreadable("not_an_object")
    for name in lists:
        if not isinstance(data.get(name), list):
            raise Unreadable(f"no_list:{name}")
    return data


# --- moves -------------------------------------------------------------------------------------


def check_moves(raw: Sequence[Any], turn: Turn, shown: Mapping[str, UUID], open_asks: Mapping[str, OpenAsk], *, made_by: MadeBy = "keeper",
                by_model: Optional[str] = None, now: Optional[datetime] = None, start_at: int = 0) -> Checked:
    """``shown`` and ``open_asks`` are the labels the model saw. An answer may also point at an earlier move of the same
    answer, as m1, m2, ...: a question and its reply are often one exchange."""
    out = Checked(offered=len(raw))
    created = now or turn.said_at
    here: dict[str, ThreadMoveV1] = {}
    new: dict[str, ChatThreadV1] = {}
    for n, item in enumerate(raw, start=start_at + 1):
        move = _one_move(item, turn, shown, open_asks, here, new, made_by, by_model, created)
        if isinstance(move, str):
            out.drop(move, item)
        elif any(k.move_id == move.move_id for k in out.kept):
            out.drop("same_move_twice", item)
        else:
            out.kept.append(move)
            here[f"m{n}"] = move
    used = {m.thread_id for m in out.kept}
    out.threads = [t for t in new.values() if t.thread_id in used]
    return out


def _one_move(item: Any, turn: Turn, shown: Mapping[str, UUID], open_asks: Mapping[str, OpenAsk], here: Mapping[str, ThreadMoveV1],
              new: dict[str, ChatThreadV1], made_by: MadeBy, by_model: Optional[str], created: datetime) -> ThreadMoveV1 | str:
    if not isinstance(item, dict):
        return "bad_shape"
    kind, side, quote = item.get("kind"), item.get("half"), item.get("quote")
    if kind not in TALK_KINDS or side not in ("juniper", "orion"):
        return "bad_shape"
    if not isinstance(quote, str) or not quote.strip():
        return "quote_not_found"
    if quote not in turn.half(side):
        other = "orion" if side == "juniper" else "juniper"
        return "wrong_side" if quote in turn.half(other) else "quote_not_found"

    label = str(item.get("thread") or "").strip()
    target = str(item.get("answers") or "").strip()
    asked = open_asks.get(target)
    thread_id: Optional[UUID] = None
    responds_to: Optional[UUID] = None
    if target:
        if asked is not None:
            responds_to, thread_id = asked.move_id, asked.thread_id
        elif target in here and here[target].kind in ("asks", "proposes"):
            responds_to, thread_id = here[target].move_id, here[target].thread_id
    if kind in ("answers", "decides"):
        if responds_to is None:
            return "nothing_like_that_was_asked"
    elif responds_to is not None and kind != "asks":      # only a question asked again may point back
        responds_to = thread_id = None

    if thread_id is None:     # an answer belongs where its question is, so its own label is not read
        if label in shown:
            thread_id = shown[label]
            kind = "adds" if kind == "opens" else kind     # it was open already
        elif label.startswith("new"):
            if label not in new:
                title = " ".join(str(item.get("title") or "").split()) or " ".join(quote.split()[:6])
                new[label] = ChatThreadV1(thread_id=uuid5(_NS, json.dumps([turn.turn_id, side, quote, label])), title=title[:TITLE_CHARS],
                                          opened_turn=turn.turn_id, created_at=created)
            thread_id = new[label].thread_id
        else:
            return "unknown_thread"

    closes = bool(item.get("closes")) if kind == "happens" else None
    owed_by = item.get("owed_by") if kind in ("asks", "proposes") else None
    try:
        return ThreadMoveV1(
            move_id=move_id_for(turn.turn_id, side, kind, quote, thread_id, responds_to=responds_to), thread_id=thread_id, kind=kind,
            turn_id=turn.turn_id, side=side, quote=quote, owed_by=owed_by, closes=closes, responds_to=responds_to, made_by=made_by, by_model=by_model,
            said_at=turn.said_at, created_at=created)
    except ValidationError:
        return "bad_shape"


# --- a telling ---------------------------------------------------------------------------------

_CAUSE_WORDS = re.compile(r"\b(because|caused?|causing|due to|led to|leading to|as a result|resulted in|thanks to|so that|that is why|that's why|"
                          r"broke|triggered|made (?:it|them|him|her|the)|after which it)\b", re.I)
_SAID = r"(?:said|says|asked|asks|told|wanted|decided|agreed|proposed|suggested|mentioned|reported|confirmed|answered|explained|replied|complained|admitted|noted)"
_SPEAKS = {side: re.compile(rf"\b{side}\s+(?:also\s+|then\s+|later\s+)?{_SAID}\b", re.I) for side in ("juniper", "orion")}
_QUOTED = re.compile(r'"([^"]+)"')
_WORD = re.compile(r"[^\W\d_][\w'-]*")
_KNOWN_CAPITALS = {"i", "i'd", "i'm", "i'll", "i've", "pr", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february",
                   "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "juniper", "orion"}
_STRAIGHT = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2028: " ", 0x2029: " "}


def plain(text: str) -> str:
    """For comparing the model's own prose with a chat. Never for a quote that is stored."""
    return " ".join(str(text or "").translate(_STRAIGHT).split()).casefold()


def message_labels(turns: Iterable[Turn]) -> dict[str, Turn]:
    return {f"m{i}": t for i, t in enumerate(sorted(turns, key=lambda t: (t.said_at, t.turn_id)), start=1)}


def move_labels(state: ThreadState) -> dict[str, ThreadMoveV1]:
    return {f"v{i}": m for i, m in enumerate((m for m in state.moves if m.kind in TALK_KINDS and m.quote), start=1)}


def cause_words(text: str) -> list[str]:
    return [m.group(0).casefold() for m in _CAUSE_WORDS.finditer(text)]


def quotes_in(text: str) -> list[str]:
    return [q.strip(" .,!?") for q in _QUOTED.findall(str(text).translate(_STRAIGHT)) if q.strip(" .,!?")]


def text_problem(text: str, said: str, all_said: str, people: Iterable[Person]) -> Optional[str]:
    """``said`` is what the sentence cites, ``all_said`` everything in the thread."""
    if any(plain(q) not in plain(said) for q in quotes_in(text)):
        return "quoted_words_not_in_the_message"
    people = list(people)
    known = plain(all_said + " " + " ".join(n for p in people for n in (p.name, *p.aliases)))
    known_words = set(_WORD.findall(known)) | _KNOWN_CAPITALS
    straight = str(text).translate(_STRAIGHT)
    for m in _WORD.finditer(straight):
        starts = not straight[:m.start()].strip(' "(') or straight[:m.start()].rstrip(' "(')[-1:] in ".!?:"
        word = re.sub(r"'s$", "", m.group(0)).casefold()
        if m.group(0)[0].isupper() and not starts and word not in known_words:
            return "unknown_name"
    return _pronoun_problem(straight, known_words, people)


def _pronoun_problem(text: str, known_words: set[str], people: list[Person]) -> Optional[str]:
    from orion.person_model.person import _FORMS, normalize_pronouns

    words = set(_WORD.findall(text.casefold()))
    named = [p for p in people if any(set(n.casefold().split()) <= words for n in (p.name, *p.aliases) if n)]
    stated = {normalize_pronouns(p.pronouns) for p in named}
    for key, forms in _FORMS.items():
        own = {forms.subject, forms.object, forms.possessive, forms.reflexive}
        if key == normalize_pronouns("they/them") or key in stated or not own & words:
            continue
        if named and not own & known_words:      # nobody named here uses it, and nobody said it in the chat
            return "wrong_pronoun"
    return None


def check_telling(raw: Any, thread: ThreadState, turns: Sequence[Turn], cuts: Iterable[frozenset[UUID]] = (), people: Iterable[Person] = ()) -> Checked:
    out = Checked()
    if not isinstance(raw, dict) or not isinstance(raw.get("story"), list):
        out.refused = "bad_shape"
        return out
    messages, moves, people = message_labels(turns), move_labels(thread), list(people)
    all_said = "\n".join(x for t in turns for x in (t.juniper, t.orion))
    cut_pairs = set(cuts) | set(thread.cut_causes)
    out.offered = len(raw["story"])
    out.title = " ".join(str(raw.get("title") or thread.title).split())[:TITLE_CHARS]
    gist = " ".join(str(raw.get("gist") or "").split())
    if not gist:
        out.refused = "no_gist"
        return out
    parts = [s for s in re.split(r"(?<=[.!?])\s+", gist) if s]
    if len(parts) > MAX_GIST_SENTENCES:
        out.drop("gist_too_long", gist)
        gist = " ".join(parts[:MAX_GIST_SENTENCES])
    if (why := text_problem(gist, all_said, all_said, people)) or (why := text_problem(out.title, all_said, all_said, people)):
        out.refused = why
        out.drop(why, gist)
        return out
    out.gist = gist

    for item in raw["story"]:
        cause = item.get("cause") if isinstance(item, dict) else None
        pair = [moves.get(str(cause.get(k) or "").strip()) for k in ("from", "to")] if isinstance(cause, dict) else [None, None]
        if pair[0] and pair[1] and frozenset(m.move_id for m in pair) in cut_pairs:
            out.refused, out.kept = "a_cut_cause_came_back", []
            out.drop(out.refused, item)
            return out
        sentence = _one_sentence(item, messages, pair, all_said, people, len(out.kept) + 1, out.relabelled)
        if isinstance(sentence, str):
            out.drop(sentence, item)
        elif len(out.kept) == MAX_STORY_SENTENCES:
            out.drop("too_many_sentences", item)
        else:
            out.kept.append(sentence)
    if not out.kept:
        out.refused = "no_story"
    return out


def _one_sentence(item: Any, messages: Mapping[str, Turn], pair: list[Optional[ThreadMoveV1]], all_said: str, people: list[Person], n: int,
                  relabelled: list[str]) -> StorySentenceV1 | str:
    if not isinstance(item, dict) or not str(item.get("text") or "").strip():
        return "bad_shape"
    text = " ".join(str(item["text"]).split())
    refs: list[MessageRefV1] = []
    for ref in item.get("messages") if isinstance(item.get("messages"), list) else []:
        label, _, side = str(ref).strip().partition(".")
        turn = messages.get(label)
        if turn is not None and side in ("juniper", "orion") and turn.half(side).strip():
            made = MessageRefV1(id=turn.turn_id, side=side)
            if made not in refs:
                refs.append(made)
    if not refs:
        return "no_message"
    by_id = {t.turn_id: t for t in messages.values()}
    said = "\n".join(by_id[r.id].half(r.side) for r in refs)
    for side, speaks in _SPEAKS.items():
        if speaks.search(text) and not any(r.side == side for r in refs):
            return "wrong_side"
    if why := text_problem(text, said, all_said, people):
        return why

    basis: Literal["said", "orion_reading"] = "orion_reading" if item.get("basis") == "orion_reading" else "said"
    cause = None
    if pair[0] and pair[1] and pair[0].move_id != pair[1].move_id:
        quote = str((item.get("cause") or {}).get("quote") or "")
        words = quote if quote.strip() and any(quote in t.half(s) for t in messages.values() for s in ("juniper", "orion")) else None
        cause = CauseV1(from_move=pair[0].move_id, to_move=pair[1].move_id, quote=words)
        if words is None and basis == "said":
            basis = "orion_reading"
            relabelled.append("cause_with_no_quote")
    elif basis == "said" and any(w not in plain(said) for w in cause_words(text)):
        basis = "orion_reading"
        relabelled.append("cause_with_no_moves")
    return StorySentenceV1(id=f"s{n}", text=text, messages=refs, basis=basis, cause=cause)
