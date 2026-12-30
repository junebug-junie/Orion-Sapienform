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

from orion.memory.threads.fold import ThreadState, counting, move_id_for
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
    data = _whole_letters(data)
    for name in lists:
        if not isinstance(data.get(name), list):
            raise Unreadable(f"no_list:{name}")
    return data


def _whole_letters(value: Any) -> Any:
    """Half an emoji cannot be saved. It becomes "?", and then no quote with it matches."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, list):
        return [_whole_letters(v) for v in value]
    if isinstance(value, dict):
        return {_whole_letters(k): _whole_letters(v) for k, v in value.items()}
    return value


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
        move, link_lost = _one_move(item, turn, shown, open_asks, here, new, made_by, by_model, created)
        if isinstance(move, str):
            out.drop(move, item)
        elif any(k.move_id == move.move_id for k in out.kept):
            out.drop("same_move_twice", item)
        else:
            if link_lost:
                out.drop("link_dropped", item)      # the words are kept, and what it was said to answer is not
            out.kept.append(move)
            here[f"m{n}"] = move
    used = {m.thread_id for m in out.kept}
    out.threads = [t for t in new.values() if t.thread_id in used]
    return out


def _one_move(item: Any, turn: Turn, shown: Mapping[str, UUID], open_asks: Mapping[str, OpenAsk], here: Mapping[str, ThreadMoveV1],
              new: dict[str, ChatThreadV1], made_by: MadeBy, by_model: Optional[str], created: datetime) -> tuple[ThreadMoveV1 | str, bool]:
    """The move or why not, and whether it is kept without the link it came with."""
    if not isinstance(item, dict):
        return "bad_shape", False
    kind, side, quote = item.get("kind"), item.get("half"), item.get("quote")
    if kind not in TALK_KINDS or side not in ("juniper", "orion"):
        return "bad_shape", False
    if not isinstance(quote, str) or not quote.strip():
        return "quote_not_found", False
    if quote not in turn.half(side):
        other = "orion" if side == "juniper" else "juniper"
        return ("wrong_side" if quote in turn.half(other) else "quote_not_found"), False

    label = str(item.get("thread") or "").strip()
    target = str(item.get("answers") or "").strip()
    asked = open_asks.get(target)
    if asked is not None and asked.kind == "stands" and (kind, side) != ("answers", "orion"):      # Orion has to tell her. Nothing she says pays that, or repeats it
        asked = None
    owes: Optional[str] = None
    thread_id: Optional[UUID] = None
    responds_to: Optional[UUID] = None
    if target:
        if asked is not None:
            responds_to, thread_id, owes = asked.move_id, asked.thread_id, asked.by
        elif target in here and here[target].kind in ("asks", "proposes"):
            first = here[target]      # a question asked again is one debt, held by the first time it was asked
            responds_to, thread_id, owes = first.responds_to or first.move_id, first.thread_id, first.owed_by
    link_lost = False
    if kind in ("answers", "decides"):
        if responds_to is None or (kind == "answers" and owes in ("juniper", "orion") and side != owes):
            link_lost, responds_to, thread_id = True, None, None      # nothing like that was asked, or it was not theirs to answer
            kind = "adds" if kind == "answers" else kind              # without its question it is not an answer, and it pays nothing
    elif kind == "asks" and target and responds_to is None:
        link_lost = True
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
            return "unknown_thread", False

    closes = item.get("closes") is True if kind == "happens" else None
    owed_by = item.get("owed_by") if kind in ("asks", "proposes") else None
    try:
        return ThreadMoveV1(
            move_id=move_id_for(turn.turn_id, side, kind, quote, thread_id, responds_to=responds_to), thread_id=thread_id, kind=kind,
            turn_id=turn.turn_id, side=side, quote=quote, owed_by=owed_by, closes=closes, responds_to=responds_to, made_by=made_by, by_model=by_model,
            said_at=turn.said_at, created_at=created), link_lost
    except ValidationError:
        return "bad_shape", False


# --- a telling ---------------------------------------------------------------------------------

_CAUSE_WORDS = re.compile(r"\b(because|caus(?:e|es|ed|ing)|reasons? (?:for|why|that)|the reason|behind it|to blame|fault of|due to|led to|leading to|as a result|resulted in|thanks to|so that|that is why|that's why|"
                          r"br(?:oke|oken|eaks|eaking)|trigger(?:s|ed)|made (?:it|them|him|her|the)|after which it)\b", re.I)
# Any verb in the past, so that no list has to grow: "promised", "clarified", and the ones that do not end in -ed.
_DID = (r"(?:(?:also|then|later|first|again|\w+ly)\s+)*(?:\w+ed|says?|said|asks|tells|told|wants|thinks|thought|felt|feels|knew|knows|gave|made|wrote|chose|spoke|meant|"
        r"brought|found|saw|heard|took)")      # not "was" or "had": "Juniper asked how Orion was" says nothing of what Orion said
_SPEAKS = {side: re.compile(rf"\b{side}(?:\s+and\s+(?:juniper|orion))?\s+{_DID}\b", re.I) for side in ("juniper", "orion")}
_BOTH = re.compile(rf"\b(?:juniper\s+and\s+orion|orion\s+and\s+juniper)\s+(?:both\s+)?{_DID}\b", re.I)
_SAYS = re.compile(rf"\b(juniper|orion)\b\s+{_DID}\b", re.I)
_STARTS_A_NAME = re.compile(rf"(?:^|[.!?:]\s+)([^\W\d_][\w'-]*)\s+(?:said|says|asked|told|wanted|decided|agreed|proposed|suggested|mentioned|reported|confirmed|answered|"
                            r"explained|replied|complained|admitted|noted|promised|fixed|thought|helped|joined|called|came|went|found)\b")
_NOT_NAMES = frozenset("he she they it we you i both this that these those everyone everybody nobody someone somebody each neither all one another others who which what "
                       "later then finally eventually and but so".split())
_QUOTED = re.compile(r'"([^"]+)"' + r"|(?<!\w)'(\S.*?)'(?!\w)")
_WORD = re.compile(r"[^\W\d_][\w'-]*")
_KNOWN_CAPITALS = {"i", "am", "pm", "i'd", "i'm", "i'll", "i've", "pr", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february",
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
    return [q for q, _ in _quotes_with_speaker(text)]


def _quotes_with_speaker(text: str) -> list[tuple[str, Optional[str]]]:
    """Each quote, and who the sentence says said it: the last name with a verb before the quote, in the same sentence."""
    straight, found = str(text).translate(_STRAIGHT), []
    for m in _QUOTED.finditer(straight):
        quote = (m.group(1) or m.group(2)).strip(" .,!?")
        before = re.split(r"[.!?]\s", straight[:m.start()])[-1]
        speakers = _SAYS.findall(before)
        if quote:
            found.append((quote, speakers[-1].casefold() if speakers else None))
    return found


def quote_problem(text: str, said_by: Mapping[str, str]) -> Optional[str]:
    """Quoted words must be in what the named speaker said. With no speaker named, in either half."""
    for quote, side in _quotes_with_speaker(text):
        where = [said_by.get(side, "")] if side else list(said_by.values())
        if not any(plain(quote) in plain(w) for w in where):
            return "quoted_words_not_in_the_message"
    return None


def text_problem(text: str, said_by: Mapping[str, str], all_said: str, people: Iterable[Person]) -> Optional[str]:
    """``said_by`` is what the sentence cites, for each half. ``all_said`` is everything in the thread."""
    if why := quote_problem(text, said_by):
        return why
    people = list(people)
    known = plain(all_said + " " + " ".join(n for p in people for n in (p.name, *p.aliases)))
    known_words = set(_WORD.findall(known)) | _KNOWN_CAPITALS
    straight = str(text).translate(_STRAIGHT)
    for m in _WORD.finditer(straight):
        starts = not straight[:m.start()].strip(' "(') or straight[:m.start()].rstrip(' "(')[-1:] in ".!?:"
        word = re.sub(r"'s$", "", m.group(0)).casefold()
        if m.group(0)[0].isupper() and not starts and word not in known_words:
            return "unknown_name"
    for m in _STARTS_A_NAME.finditer(straight):      # "Marta agreed": a first word that does what people do
        if (word := m.group(1)).casefold() not in known_words | _NOT_NAMES and word[0].isupper():
            return "unknown_name"
    return _pronoun_problem(straight, known_words, people)


def _all_forms(pronouns: str) -> set[str]:
    said = set(re.findall(r"[a-z]+", pronouns.casefold()))
    return said | ({"his"} if "he" in said else set()) | ({"her", "hers"} if "she" in said else set()) | ({"its"} if "it" in said else set())


def _pronoun_problem(text: str, known_words: set[str], people: list[Person]) -> Optional[str]:
    from orion.person_model.person import _FORMS, normalize_pronouns

    for p in people:      # "Orion said his replies", when they are they, and nobody else named here is he
        others = " ".join(str(o.pronouns or "").casefold() for o in people if o.name != p.name and o.name.casefold() in text.casefold())
        anyone = " ".join(str(o.pronouns or "").casefold() for o in people if o.name != p.name)      # "Orion said she had a fix" is about somebody else
        wrong = [w for w in ("his", "her", "he", "she", "its")
                 if p.pronouns and w not in _all_forms(p.pronouns) | _all_forms(anyone if w in ("he", "she") else others)]
        if wrong and re.search(rf"\b{re.escape(p.name)}\s+{_DID}\s+(?:that\s+)?(?:{'|'.join(wrong)})\b", text, re.I):
            return "wrong_pronoun"
    words = set(_WORD.findall(text.casefold()))
    words |= {re.sub(r"'s?$", "", w) for w in words}      # "Juniper's starter" names Juniper
    named = [p for p in people if any(set(n.casefold().split()) <= words for n in (p.name, *p.aliases) if n)]
    stated = {normalize_pronouns(p.pronouns) for p in named}
    for key, forms in _FORMS.items():
        own = {forms.subject, forms.object, forms.possessive, forms.reflexive}
        if key == normalize_pronouns("they/them") or key in stated or not own & words:
            continue
        if named and not own & known_words:      # nobody named here uses it, and nobody said it in the chat
            return "wrong_pronoun"
    return None


@dataclass(frozen=True)
class Part:
    """The words a move rests on. The same words can be kept again under another move id: when Orion puts a part elsewhere,
    or when the night adds it. So a cause that was cut is known by its words and not only by its ids."""

    turn_id: str
    side: str
    quote: str

    def is_in(self, m: Optional[ThreadMoveV1]) -> bool:
        if m is None or (m.turn_id, m.side) != (self.turn_id, self.side) or not m.quote:
            return False
        return plain(self.quote) in plain(m.quote) or plain(m.quote) in plain(self.quote)


@dataclass(frozen=True)
class CutPair:
    one: Part
    other: Part
    thread_id: Optional[UUID]      # where Orion cut it

    @property
    def ends(self) -> tuple[Part, Part]:
        return self.one, self.other


def cut_pairs(moves: Iterable[ThreadMoveV1]) -> list[CutPair]:
    """Every cause Orion has cut, in any thread. A cut that was itself taken back is not one."""
    moves = list(moves)
    by_id = {m.move_id: m for m in moves}
    out = []
    for m in counting(moves):
        ends = [by_id.get(i) for i in (m.responds_to, m.other_move)] if m.kind == "cut_cause" else []
        if len(ends) == 2 and all(e is not None and e.turn_id and e.side and e.quote for e in ends):
            out.append(CutPair(*(Part(str(e.turn_id), str(e.side), str(e.quote)) for e in ends), m.thread_id))
    return out


def says_both(text: str, pair: CutPair) -> bool:
    """Whether the words name something of each of the two parts that Orion took apart."""
    from orion.memory.threads.keeper import _words      # here, because the keeper reads this module

    text = _SAYS.sub(" ", text)      # "Juniper said" is how every story is told. It names no part, also when a part has the word "said" in it
    here, a, b = _words(text), _words(pair.one.quote), _words(pair.other.quote)
    return bool(here & (a - b)) and bool(here & (b - a))


def _says_a_part(text: str, pair: CutPair) -> bool:
    from orion.memory.threads.keeper import _words

    return bool(_words(text) & (_words(pair.one.quote) | _words(pair.other.quote)))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


@dataclass(frozen=True)
class Cuts:
    """The cut causes that one thread has to mind. ``here``: it was cut in this thread, or both messages are in it. That stays so when
    one of the two parts is taken out of the thread later. ``near``: only one of the messages is in it."""

    here: tuple[CutPair, ...] = ()
    near: tuple[CutPair, ...] = ()

    def says_why(self, text: str) -> bool:
        """The text says a cause, and it may be one that was cut. No text can be checked for which cause it means, so here none may."""
        return bool(cause_words(text)) and bool(self.here or any(says_both(text, c) for c in self.near))

    def in_words(self, text: str) -> bool:
        """The same for a title or a gist, sentence by sentence. A cause needs no "because" ("the late bread came from the hot oven"), and
        no list holds every way to say one. So two parts that Orion took apart may not share a sentence either."""
        return any(self.says_why(s) or any(says_both(s, c) for c in self.here) for s in sentences(text))


def cuts_for(cuts: Iterable[CutPair], thread_ids: Iterable[UUID], turn_ids: Iterable[Optional[str]]) -> Cuts:
    ids, turns = set(thread_ids), set(turn_ids)
    here, near = [], []
    for c in cuts:
        found = [p.turn_id in turns for p in c.ends]
        if c.thread_id in ids or all(found):
            here.append(c)
        elif any(found):
            near.append(c)
    return Cuts(tuple(here), tuple(near))


def cut_cause_in(story: Sequence[StorySentenceV1], title: str, gist: str, cuts: Cuts, by_id: Mapping[UUID, ThreadMoveV1]) -> Optional[str]:
    """Why this telling still says a cause that Orion cut, or nothing."""
    for sentence in story:
        ends = [by_id.get(i) for i in (sentence.cause.from_move, sentence.cause.to_move)] if sentence.cause else []
        cited = {(r.id, r.side) for r in sentence.messages}
        why = bool(cause_words(sentence.text))
        for c in cuts.here:
            a, b = c.ends
            if ends and (a.is_in(ends[0]) and b.is_in(ends[1]) or b.is_in(ends[0]) and a.is_in(ends[1])) or says_both(sentence.text, c):
                return "a_cut_cause_came_back"
            # Another pair can be named for the same words, or only one of the two messages.
            rests_on = {(p.turn_id, p.side) for p in (a, b)} & cited
            another = all(e is not None for e in ends) and bool(ends) and sentence.cause.quote is not None
            if why and not another and (len(rests_on) == len({(p.turn_id, p.side) for p in (a, b)}) or rests_on and _says_a_part(sentence.text, c)):
                return "a_cut_cause_came_back"
        if why and any(says_both(sentence.text, c) for c in cuts.near):
            return "a_cut_cause_came_back"
    return "a_cause_in_the_gist_after_a_cut" if cuts.in_words(gist) else "a_cause_in_the_title_after_a_cut" if cuts.in_words(title) else None


def check_telling(raw: Any, thread: ThreadState, turns: Sequence[Turn], cuts: Iterable[frozenset[UUID]] = (), people: Iterable[Person] = (),
                  cut_words: Sequence[CutPair] = ()) -> Checked:
    out = Checked()
    if not isinstance(raw, dict) or not isinstance(raw.get("story"), list):
        out.refused = "bad_shape"
        return out
    messages, moves, people = message_labels(turns), move_labels(thread), list(people)
    all_said = "\n".join(x for t in turns for x in (t.juniper, t.orion))
    each_said = {side: "\n".join(t.half(side) for t in turns) for side in ("juniper", "orion")}
    cut_pairs = set(cuts) | set(thread.cut_causes)
    out.offered = len(raw["story"])
    out.title = " ".join(str(raw.get("title") or thread.title).split())[:TITLE_CHARS]
    gist = " ".join(str(raw.get("gist") or "").split())
    if not gist:
        out.refused = "no_gist"
        return out
    parts = sentences(gist)
    if len(parts) > MAX_GIST_SENTENCES:
        out.drop("gist_too_long", gist)
        gist = " ".join(parts[:MAX_GIST_SENTENCES])
    here = cuts_for(cut_words, (thread.thread_id, *thread.joined), (t.turn_id for t in turns))
    if text_problem(out.title, each_said, all_said, people) or here.in_words(out.title):      # the keeper's title is still good
        out.drop("title_not_kept", out.title)
        out.title = thread.title[:TITLE_CHARS]
    if why := text_problem(gist, each_said, all_said, people) or text_problem(out.title, each_said, all_said, people):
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
    elif any(w not in plain(all_said) for w in cause_words(gist)) and not any(s.cause and s.cause.quote for s in out.kept):
        out.refused = "gist_says_a_cause_nobody_said"      # a gist has no place to say that it is Orion's own reading
        out.drop(out.refused, gist)
    elif why := cut_cause_in(out.kept, out.title, out.gist, here, {m.move_id: m for m in thread.moves}):
        out.refused = why
        out.drop(why, raw)
    if out.refused:
        out.kept = []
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
    said_by = {side: "\n".join(by_id[r.id].half(r.side) for r in refs if r.side == side) for side in ("juniper", "orion")}
    said = "\n".join(said_by.values())
    unquoted = _QUOTED.sub('""', text.translate(_STRAIGHT))
    for side, speaks in _SPEAKS.items():
        if (speaks.search(unquoted) or _BOTH.search(unquoted)) and not any(r.side == side for r in refs):
            return "wrong_side"
    if why := text_problem(text, said_by, all_said, people):
        return why

    basis: Literal["said", "orion_reading"] = "orion_reading" if item.get("basis") == "orion_reading" else "said"
    cause = None
    if pair[0] and pair[1] and pair[0].move_id != pair[1].move_id:
        quote = str((item.get("cause") or {}).get("quote") or "")
        cited = [by_id[r.id].half(r.side) for r in refs]
        cited += [by_id[m.turn_id].half(str(m.side)) for m in pair if m.turn_id in by_id]
        words = quote if cause_words(quote) and any(quote in c for c in cited) else None      # words that say a cause, from what this rests on
        cause = CauseV1(from_move=pair[0].move_id, to_move=pair[1].move_id, quote=words)
        if words is None and basis == "said":
            basis = "orion_reading"
            relabelled.append("cause_with_no_quote")
    elif basis == "said" and any(w not in plain(said) for w in cause_words(text)):
        basis = "orion_reading"
        relabelled.append("cause_with_no_moves")
    return StorySentenceV1(id=f"s{n}", text=text, messages=refs, basis=basis, cause=cause)
