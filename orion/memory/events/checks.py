"""Code's checks on what the event builder answers (spec sections 2, 3 and 5).

The model decides what belongs together. Code decides what may be kept:

1. ``check_answer``: ids must be ones it was shown, quotes must be in the cited message, and a quote is
   Juniper's words only when it is in Juniper's own message.
2. ``agree``: joining an earlier event, every ``led_to`` and every ``meant`` needs three answers that say the
   same. A join that fails becomes a new event. The others are dropped.
3. ``finish``: titles and account sentences, last, because a sentence rests on what survived 1 and 2.

Everything dropped is counted by reason, without its text. ``basis_label`` is the one place that says
whose words a link rests on.

What code cannot see: whether a real quote MEANS what the link says, and a cause hinted at in an account
sentence. A person judges those (``orion.memory.events.score.judgement_items``).
"""

from __future__ import annotations

import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Callable, Iterable, Optional, Sequence, get_args
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from orion.memory.episode.validate import _FOLD, _clean_quote, _contains_word, _parse_dt, fold_text, quote_in_text
from orion.memory.events.prompt import BuildInput
from orion.person_model.person import _FORMS, normalize_pronouns
from orion.schemas.memory_event import (
    EVENT_PREFIX,
    MAX_ACCOUNT_SENTENCES,
    AccountSentenceV1,
    AnswerDetailV1,
    AnswerLinkV1,
    AnswerSentenceV1,
    Basis,
    EventAnswerV1,
    EventGraphV1,
    EventLinkV1,
    InvolvedRole,
    MemoryEventV1,
    Relation,
    StoryThingV1,
    StoryTurnV1,
    is_detail,
    is_event,
)

_NS = uuid.UUID("0f6d0f52-6f1f-4f0b-9f52-5a5f0c8f2f3e")
RISKY_RELATIONS = frozenset({"led_to", "meant"})
VOTES = 3
SAME_EVENT_OVERLAP = 0.5   # two answers' new events are the same one when they share half their details
_NEW_KEY = re.compile(r"^n\d+$")


# --- the label ---------------------------------------------------------------------------------

_ROLE_WORDS = {"did": "did something in", "received": "was on the receiving end of",
               "affected": "was affected by", "present": "was there for"}


def basis_label(link: EventLinkV1, describe: Callable[[str], str]) -> str:
    """How a link is shown, everywhere. Code writes whose reading it is; the model never does.
    ``describe`` turns an id into words."""
    if link.basis == "juniper_words":
        lead = {"meant": "what it meant to Juniper, in her words",
                "led_to": "why it happened, in Juniper's words"}.get(link.relation, "in Juniper's words")
        return f'{lead}: "{link.quote}"'
    a, b = describe(link.from_ref), describe(link.to_ref)
    says = {
        "part_of": f"{a} was part of {b}",
        "led_to": f"{a} led to {b}",
        "involved": f"{a} {_ROLE_WORDS.get(link.role or '', 'was in')} {b}",
        "at": f"{a} happened at {b}",
        "meant": f"{a} is what {b} meant to {describe(link.held_by) if link.held_by else 'someone'}",
    }[link.relation]
    return f"my reading, Juniper did not say this: {says}"


def link_id_for(link: dict) -> str:
    content = "|".join(str(link.get(k) or "") for k in ("from_ref", "relation", "to_ref", "role", "held_by"))
    return str(uuid.uuid5(_NS, f"link|{content}"))


def event_id_for(conversation_id: str, details: Iterable[str], salt: str = "") -> str:
    return EVENT_PREFIX + str(uuid.uuid5(_NS, f"event|{conversation_id}|{'|'.join(sorted(details))}|{salt}"))


# --- quotes, names and pronouns ---------------------------------------------------------------


def her_words(quote: str, turn: StoryTurnV1) -> bool:
    """The quote is in Juniper's own message. A workflow command is not her talking."""
    return not turn.is_command and quote_in_text(quote, turn.prompt)


def quote_in_turn(quote: str, turn: StoryTurnV1) -> bool:
    return quote_in_text(quote, turn.prompt) or quote_in_text(quote, turn.response)


def words_in_her_messages(words: str, turns: Iterable[StoryTurnV1]) -> bool:
    """For words too short for the quote rule ("at 2am", "yesterday"): whole words, in her message."""
    folded = fold_text(_clean_quote(words))
    return bool(folded) and any(not t.is_command and _contains_word(fold_text(t.prompt), folded) for t in turns)


_WORD = re.compile(r"[^\W\d_][\w'-]*")
_SENTENCE_START = re.compile(r"(?:^|[.!?:]\s+|[\"(]\s*)$")
_QUOTED = re.compile(r'"([^"]+)"')
_POSSESSIVE = re.compile(r"'s$|'$")


def _plain(text: str) -> str:
    """Straight quotes and dashes, with the capitals kept."""
    return str(text or "").translate(_FOLD)


def _is_i(word: str) -> bool:
    return word == "I" or word.startswith("I'")


def _names(thing: StoryThingV1) -> list[str]:
    return [fold_text(n) for n in (thing.name, *thing.aliases) if n.strip()]


def grounding_text(turns: Sequence[StoryTurnV1], tz_name: str) -> str:
    """The chat itself, plus the day and month names of its messages ("on Tuesday" is not a stranger)."""
    tz = ZoneInfo(tz_name)
    days = " ".join(t.created_at.astimezone(tz).strftime("%A %B") for t in turns)
    return fold_text("\n".join([*(t.prompt for t in turns), *(t.response for t in turns), days]))


def unknown_names(text: str, things: Iterable[StoryThingV1], grounding: str) -> list[str]:
    """Capitalised words inside a sentence that are in neither the chat nor the list of people.

    The first word of a sentence is always capitalised, so code cannot tell a name there. A person
    checks every title and account sentence for that."""
    text = _plain(text)
    known = [n for t in things for n in _names(t)]
    out = []
    for m in _WORD.finditer(text):
        word = m.group(0)
        if not word[0].isupper() or _is_i(word) or _SENTENCE_START.search(text[:m.start()]):
            continue
        folded = _POSSESSIVE.sub("", fold_text(word))
        if not _contains_word(grounding, folded) and not any(_contains_word(n, folded) for n in known):
            out.append(word)
    return out


# "they" fits a group as well as one person, so only she and he can be proved wrong by code.
_GENDERED = {key: {f.subject, f.object, f.possessive, f.reflexive} | ({"hers"} if key == "she/her" else set())
             for key, f in _FORMS.items() if key != "they/them"}


_UNCHECKED = ("they", "them", "their", "theirs", "themselves", "it", "its", "itself")
PRONOUN_BASES = ("stated", "someone_in_the_story_has_it", "only_that_the_chat_uses_it", "they_or_it_not_checked", "no_pronoun")


def _named(folded: str, things: Iterable[StoryThingV1]) -> list[Optional[str]]:
    """The stated pronouns (or None) of everyone named in the text."""
    return [normalize_pronouns(t.pronouns) for t in things
            if t.kind in ("person", "animal") and any(_contains_word(folded, n) for n in _names(t))]


def pronoun_basis(text: str, things: Iterable[StoryThingV1]) -> str:
    """What ``wrong_pronouns`` had to go on for this text. Only "stated" checks a named person against the People page.
    They and it are never checked by code: they can be a group or a thing. A person judges every text."""
    folded = fold_text(text)
    used = [key for key, forms in _GENDERED.items() if any(_contains_word(folded, f) for f in forms)]
    if not used:
        return "they_or_it_not_checked" if any(_contains_word(folded, w) for w in _UNCHECKED) else "no_pronoun"
    beings = [t for t in things if t.kind in ("person", "animal")]
    named = _named(folded, beings)
    if set(used) <= set(named) or (len(named) == 1 and named[0]):
        return "stated"
    if not named and set(used) <= {normalize_pronouns(t.pronouns) for t in beings}:
        return "someone_in_the_story_has_it"   # nobody is named, so this does not say who is meant
    return "only_that_the_chat_uses_it"


def wrong_pronouns(text: str, things: Iterable[StoryThingV1], turns: Iterable[StoryTurnV1]) -> list[str]:
    """Pronoun sets used in ``text`` that nobody it could mean has stated.

    One person named: their stated pronouns decide. Nobody named, or someone with none stated: the
    pronoun must be one Juniper used in this chat. Strict on purpose: a refused sentence costs little."""
    folded = fold_text(text)
    beings = [t for t in things if t.kind in ("person", "animal")]
    named = _named(folded, beings)
    her_text = fold_text("\n".join(t.prompt for t in turns if not t.is_command))
    bad = []
    for key, forms in _GENDERED.items():
        if key in named or not any(_contains_word(folded, f) for f in forms):
            continue
        in_chat = any(_contains_word(her_text, f) for f in forms)
        if named:
            ok = in_chat and not (len(named) == 1 and named[0])
        else:
            ok = in_chat or any(normalize_pronouns(t.pronouns) == key for t in beings)
        if not ok:
            bad.append(key)
    return bad


def text_problem(text: str, things: Sequence[StoryThingV1], turns: Sequence[StoryTurnV1], grounding: str) -> Optional[str]:
    """Why a title or account sentence may not be kept, or None. The scorer asks the same question."""
    if not str(text or "").strip():
        return "empty_text"
    if any(not words_in_her_messages(q, turns) for q in _QUOTED.findall(_plain(text))):
        return "quoted_words_not_hers"
    if unknown_names(text, things, grounding):
        return "unknown_name"
    if wrong_pronouns(text, things, turns):
        return "wrong_pronoun"
    return None


# --- 1. the answer ----------------------------------------------------------------------------


@dataclass(frozen=True)
class DetailTime:
    happened_at: Optional[datetime] = None
    precision: str = "unknown"
    time_quote: Optional[str] = None


@dataclass
class Checked:
    """One answer after the id and quote checks, with real ids."""

    details_of: dict[str, dict[str, DetailTime]]
    parent: dict[str, str]
    none: list[str]
    joined: set[str]                              # earlier events this answer continues
    dropped: Counter
    titles: dict[str, str] = field(default_factory=dict)
    accounts: dict[str, list[AnswerSentenceV1]] = field(default_factory=dict)
    links: dict[str, EventLinkV1] = field(default_factory=dict)   # the answer's key (k1) -> link

    def members(self, event: str) -> set[str]:
        kids = [c for c, p in self.parent.items() if p == event]
        return {d for e in (event, *kids) for d in self.details_of.get(e, {})}

    def old_event_of(self, detail: str, old: set[str]) -> Optional[str]:
        """The earlier event this answer puts a detail in, directly or through a small event."""
        for event, details in self.details_of.items():
            if detail in details:
                return next((e for e in (event, self.parent.get(event)) if e in old), None)
        return None

    def is_risky(self) -> bool:
        return bool(self.joined) or any(link.relation in RISKY_RELATIONS for link in self.links.values())


class NothingAnswered(ValueError):
    """No detail was placed and none was called "not in an event". That is a failed build, not a quiet one."""


def _floor(dt: datetime, precision: str, tz: ZoneInfo) -> datetime:
    dt = dt.astimezone(tz).replace(second=0, microsecond=0)
    if precision == "minute":
        return dt
    return dt.replace(minute=0) if precision == "hour" else dt.replace(hour=0, minute=0)


def _time(d: AnswerDetailV1, inp: BuildInput, dropped: Counter) -> DetailTime:
    precision = str(d.precision or "unknown").strip().lower()
    if precision == "unknown" and not d.happened_at:
        return DetailTime()
    at = _parse_dt(d.happened_at)
    if at is None or precision not in ("minute", "hour", "day") or not words_in_her_messages(
            d.time_quote or "", inp.conversation.turns):
        dropped["time_without_her_words"] += 1
        return DetailTime()
    return DetailTime(_floor(at, precision, ZoneInfo(inp.tz_name)), precision, _clean_quote(d.time_quote or ""))


def check_answer(answer: EventAnswerV1, inp: BuildInput) -> Checked:
    dropped: Counter = Counter()
    dropped["malformed"] += answer.malformed
    ids = inp.labels
    current = {d.ref for d in inp.conversation.details}
    old = {c.event.event_id: c for c in inp.candidates}

    # Which events there are, and which details each one claims.
    refs: dict[str, str] = {}
    by_key = {}
    for event in answer.events:
        key = event.key.strip()
        shown = ids.get(key, "")
        if key in by_key:
            dropped["duplicate_event"] += 1
        elif is_event(shown) or _NEW_KEY.match(key):
            by_key[key] = event
            refs[key] = shown or event_id_for(inp.conversation.conversation_id, (ids.get(d.id, "") for d in event.details), key)
        else:
            dropped["unknown_event_id"] += 1

    where: dict[str, dict[str, AnswerDetailV1]] = {}   # detail -> {event key: what was said about it}
    for key, event in by_key.items():
        for d in event.details:
            ref = ids.get(d.id.strip(), "")
            if ref in current:
                where.setdefault(ref, {}).setdefault(key, d)
            elif not is_detail(ref):
                dropped["unknown_detail_id"] += 1
            elif refs[key] not in old or ref not in {x.ref for x in old[refs[key]].details}:
                dropped["moves_an_old_detail"] += 1   # an earlier event's own details stay where they are
    none: list[str] = []
    for label in answer.not_in_event:
        ref = ids.get(label.strip())
        if ref not in current:
            dropped["unknown_detail_id"] += 1
        elif ref not in none:
            none.append(ref)
    if not where and not none:
        raise NothingAnswered("event_answer_places_nothing")

    # A detail in two places is an answer that disagrees with itself. Neither place is kept.
    double = {ref for ref, keys in where.items() if len(keys) > 1 or ref in none}
    dropped["double_membership"] += len(double)
    details_of: dict[str, dict[str, DetailTime]] = {ref: {} for ref in refs.values()}
    for d in inp.conversation.details:
        if d.ref in where and d.ref not in double:
            key, said = next(iter(where[d.ref].items()))
            details_of[refs[key]][d.ref] = _time(said, inp, dropped)

    # Small events inside larger ones: one level, and an earlier event is never moved.
    parent: dict[str, str] = {}
    inside = {k: str(e.inside).strip() for k, e in by_key.items() if str(e.inside or "").strip()}
    for key, target_key in inside.items():
        shown = ids.get(target_key, "")
        target = refs.get(target_key) or (shown if is_event(shown) else None)
        if target is None or target == refs[key]:
            dropped["unknown_event_id"] += 1
        elif refs[key] in old:
            dropped["moves_an_old_event"] += 1
        elif target_key in inside or (target in old and old[target].has_parent):
            dropped["part_of_too_deep"] += 1
        else:
            parent[refs[key]] = target
            details_of.setdefault(target, {})

    # An event nothing belongs to says nothing.
    for ref in [r for r, d in details_of.items() if not d]:
        if not any(p == ref and details_of.get(c) for c, p in parent.items()):
            del details_of[ref]
            dropped["empty_event"] += 1
    checked = Checked(details_of=details_of, parent={c: p for c, p in parent.items() if c in details_of and p in details_of},
                      none=[ref for ref in none if ref not in double], joined=set(details_of) & set(old), dropped=dropped)
    for key, event in by_key.items():
        if refs[key] in details_of:
            checked.titles[refs[key]] = event.title.strip()
            checked.accounts[refs[key]] = event.account

    turns = {t.label: s for t, s in zip(inp.turns, sorted(inp.conversation.turns, key=lambda t: t.created_at))}
    seen: set[str] = set()
    for a in answer.links:
        link, why = _check_link(a, inp, {**ids, **refs}, turns, set(details_of) | set(old))
        if link is None:
            dropped[why] += 1
        elif link.link_id in seen or a.key.strip() in checked.links:
            dropped["duplicate_link"] += 1
        else:
            seen.add(link.link_id)
            checked.links[a.key.strip()] = link
    return checked


def _check_link(a: AnswerLinkV1, inp: BuildInput, ids: dict[str, str], turns: dict[str, StoryTurnV1],
                events: set[str]) -> tuple[Optional[EventLinkV1], str]:
    relation, basis = a.relation.strip(), a.basis.strip()
    if relation not in get_args(Relation) or relation == "part_of":   # belonging is said in "events"
        return None, "unknown_relation"
    if basis not in get_args(Basis):
        return None, "unknown_basis"
    ends = [ids.get(x.strip()) for x in (a.from_, a.to)]
    if None in ends:
        return None, "unknown_link_id"
    if any(is_event(e) and e not in events for e in ends):
        return None, "link_to_dropped_event"
    quote = _clean_quote(a.quote or "") or None
    turn = turns.get(str(a.turn or "").strip())
    if basis == "juniper_words":
        if quote is None:
            return None, "quote_missing"
        if turn is None or not her_words(quote, turn):
            return None, "quote_not_in_her_message"
    elif quote is not None and (turn is None or not quote_in_turn(quote, turn)):
        return None, "quote_not_in_chat"
    held_by = None
    if relation == "meant":
        held_by = ids.get(str(a.held_by or "").strip())
        if held_by is None:
            return None, "meant_without_holder"
        # Her sentence about how someone else felt is still her meaning (spec section 1).
        if basis == "juniper_words" and held_by != inp.juniper.ref:
            return None, "meant_holder_not_juniper"
    role = str(a.role or "").strip() or None
    if relation == "involved" and role not in get_args(InvolvedRole):
        return None, "role_invalid"
    fields = {"from_ref": ends[0], "relation": relation, "to_ref": ends[1], "held_by": held_by,
              "role": role if relation == "involved" else None, "basis": basis,
              "quote": quote, "turn_id": turn.turn_id if quote and turn else None}
    try:
        return EventLinkV1(link_id=link_id_for(fields), **fields), ""
    except ValidationError:
        return None, "link_shape"


# --- 2. three answers must agree -----------------------------------------------------------------


def _same_end(a: str, in_a: Checked, b: str, in_b: Checked) -> bool:
    if a == b:
        return True
    if not (is_event(a) and is_event(b)):
        return False
    x, y = in_a.members(a), in_b.members(b)
    return bool(x & y) and len(x & y) / len(x | y) >= SAME_EVENT_OVERLAP


def agree(first: Checked, others: Sequence[Checked], inp: BuildInput) -> Checked:
    """Keep only the risky parts of ``first`` that every other answer also gave. Changes ``first``."""
    drop = first.dropped
    enough = len(others) >= VOTES - 1
    old = {c.event.event_id for c in inp.candidates}
    for key, link in list(first.links.items()):
        if link.relation not in RISKY_RELATIONS:
            continue
        twins = [next((o for o in other.links.values() if o.relation == link.relation and o.held_by == link.held_by
                       and _same_end(link.from_ref, first, o.from_ref, other)
                       and _same_end(link.to_ref, first, o.to_ref, other)), None) for other in others]
        if not enough or None in twins:
            del first.links[key]
            drop[f"{link.relation}_not_agreed"] += 1
        elif link.basis == "juniper_words" and any(t.basis != "juniper_words" for t in twins):
            # They agree it is so, not that she said it. It becomes Orion's reading, never the reverse.
            first.links[key] = link.model_copy(update={"basis": "orion_reading"})
            drop["basis_lowered"] += 1

    for event in sorted(first.joined):
        direct = first.details_of[event]

        def refused(detail: str) -> bool:
            return not enough or any(o.old_event_of(detail, old) != event for o in others)

        for child in [c for c, p in first.parent.items() if p == event]:
            if any(refused(d) for d in first.details_of[child]):
                del first.parent[child]
                drop["join_not_agreed"] += 1
        lost = [d for d in direct if refused(d)]
        new = event_id_for(inp.conversation.conversation_id, lost, "split")
        if lost:
            drop["join_not_agreed"] += 1
            first.details_of[new] = {d: direct.pop(d) for d in lost}
            first.titles[new] = first.titles.get(event, "")
            first.accounts[new] = list(first.accounts.get(event, []))
        if not direct and event not in first.parent.values():
            del first.details_of[event]
            first.joined.discard(event)
            for key, link in list(first.links.items()) if lost else []:
                if event in (link.from_ref, link.to_ref):   # what it said about that event was about the new one
                    moved = {end: new if getattr(link, end) == event else getattr(link, end) for end in ("from_ref", "to_ref")}
                    moved["link_id"] = link_id_for({**link.model_dump(), **moved})
                    first.links[key] = link.model_copy(update=moved)
    return first


# --- 3. titles and accounts --------------------------------------------------------------------


def _i_think(text: str, things: Sequence[StoryThingV1], her_text: str) -> str:
    """Code marks a sentence that rests on Orion's reading."""
    text = text.strip()
    if _contains_word(fold_text(text)[:8], "i think"):
        return text
    m = _WORD.match(_plain(text))
    word = m.group(0) if m else ""
    bare = _POSSESSIVE.sub("", word)
    keep_capital = _is_i(word) or any(_contains_word(n, fold_text(bare)) for t in things for n in _names(t)) or bool(
        bare and re.search(r"[a-z,;] " + re.escape(bare) + r"\b", _plain(her_text)))
    return "I think " + (text if keep_capital else text[0].lower() + text[1:])


def finish(checked: Checked, inp: BuildInput) -> EventGraphV1:
    """The checked answer as a graph of the events it made or continued. An earlier event that a link
    points at comes along, so the graph stands alone."""
    drop = checked.dropped
    things = inp.things
    old = {c.event.event_id: c for c in inp.candidates}
    old_links = {k.link_id: k for c in inp.candidates for k in c.links}

    def checker(event: str) -> tuple[list[StoryTurnV1], Callable[[str], Optional[str]]]:
        turns = [*inp.conversation.turns, *(old[event].turns if event in old else ())]
        return turns, partial(text_problem, things=things, turns=turns, grounding=grounding_text(turns, inp.tz_name))

    # Titles first: an event without one goes, and no account may then cite its details.
    titles: dict[str, str] = {}
    for event in checked.details_of:
        if event in old and event not in checked.titles:
            continue
        _, problem = checker(event)
        title = checked.titles.get(event, "")
        why = problem(title)
        if why:
            drop[f"title_{why}"] += 1
            # Real words that belong to the event, never a placeholder.
            mine = checked.members(event)
            title = old[event].event.title if event in old else next(
                (d.statement for d in inp.conversation.details if d.ref in mine and not problem(d.statement)), "")
        if not title:
            drop["event_without_title"] += 1
            continue
        titles[event] = title
    for event in [x for x in checked.details_of if x not in titles and x in checked.titles]:
        checked.details_of.pop(event, None)
        outer = checked.parent.pop(event, None)
        if outer and not checked.members(outer):   # nothing of this chat is left in it
            checked.details_of.pop(outer, None)
            checked.joined.discard(outer)

    # An earlier event gains people or a place only when this conversation really continues it.
    for key, link in list(checked.links.items()):
        if link.relation in ("involved", "at") and any(
                r in old and r not in checked.joined for r in (link.from_ref, link.to_ref)):
            del checked.links[key]
            drop["link_without_join"] += 1

    events: dict[str, MemoryEventV1] = {}
    for event in checked.details_of:
        if event not in titles:   # only a small event was added to it: it stays as it was
            events[event] = old[event].event
            continue
        title, (turns, problem) = titles[event], checker(event)
        members = checked.members(event) | ({d.ref for d in old[event].details} if event in old else set())
        account: list[AccountSentenceV1] = []
        for s in checked.accounts.get(event, []):
            sentence, why = _check_sentence(s, checked, inp, members, old_links, problem)
            if sentence is None:
                drop[f"account_{why}"] += 1
            elif len(account) == MAX_ACCOUNT_SENTENCES:
                drop["account_too_long"] += 1
            else:
                by_id = {**old_links, **{k.link_id: k for k in checked.links.values()}}
                if any(by_id[x].basis == "orion_reading" for x in sentence.links):
                    sentence = sentence.model_copy(update={"text": _i_think(
                        sentence.text, things, "\n".join(t.prompt for t in turns))})
                account.append(sentence)
        if event in old and not account:
            drop["account_kept_old"] += 1
            account = list(old[event].event.account)
        events[event] = MemoryEventV1(event_id=event, title=title, account=account)

    links: dict[str, EventLinkV1] = {}

    def add(link: EventLinkV1) -> None:
        links[link.link_id] = link

    for event in list(events):
        for detail, t in checked.details_of[event].items():
            add(_part_of(detail, event, t))
        if checked.parent.get(event) in events:
            add(_part_of(event, checked.parent[event], None))
    for link in checked.links.values():
        if all(not is_event(r) or r in events or r in old for r in (link.from_ref, link.to_ref)):
            add(link)
        else:
            drop["link_to_dropped_event"] += 1
    # Bring along what the kept parts point at: earlier events, and the links their accounts rest on.
    while True:
        want_events = {r for k in links.values() for r in (k.from_ref, k.to_ref) if is_event(r)} - set(events)
        want_links = {x for e in events.values() for s in e.account for x in s.links} - set(links)
        if not want_events and not want_links:
            break
        events.update({r: old[r].event for r in want_events})
        links.update({x: old_links[x] for x in want_links})
    checked.dropped = +drop   # only the reasons that happened
    return EventGraphV1(events=list(events.values()), links=list(links.values()), not_in_event=checked.none)


def _part_of(member: str, event: str, t: Optional[DetailTime]) -> EventLinkV1:
    # Grouping is always the builder's own reading: nobody says "these details belong together".
    fields = {"from_ref": member, "relation": "part_of", "to_ref": event}
    time = {} if t is None else {"happened_at": t.happened_at, "happened_precision": t.precision, "time_quote": t.time_quote}
    return EventLinkV1(link_id=link_id_for(fields), basis="orion_reading", **fields, **time)


def _check_sentence(s: AnswerSentenceV1, checked: Checked, inp: BuildInput, members: set[str],
                    old_links: dict[str, EventLinkV1], problem: Callable[[str], Optional[str]]
                    ) -> tuple[Optional[AccountSentenceV1], str]:
    cites = [inp.labels.get(c.strip(), "") for c in s.cites]
    if not cites:
        return None, "uncited"
    if not all(is_detail(c) for c in cites):
        return None, "unknown_cite"
    if not set(cites) <= members:
        return None, "cites_other_event"
    links: list[EventLinkV1] = []
    for label in (x.strip() for x in s.links):
        link = checked.links.get(label) or old_links.get(inp.labels.get(label, ""))
        if link is None:   # it was refused, or never given: the sentence would still claim it
            return None, "rests_on_dropped_link"
        links.append(link)
    if any(k.relation == "meant" and k.basis == "orion_reading" and k.held_by == inp.juniper.ref for k in links):
        return None, "reading_about_juniper"
    why = problem(s.text)
    if why:
        return None, why
    return AccountSentenceV1(text=s.text.strip(), cites=list(dict.fromkeys(cites)),
                             links=list(dict.fromkeys(k.link_id for k in links))), ""
