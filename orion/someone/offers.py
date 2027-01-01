"""When somebody Orion opened is brought to Prime, in one line (design 2026-12-30-someone-else-is-here, section 5).

Pure: rows in, decisions out. The loop is services/orion-durable-runs/app/someone_life.py, inside the loop that offers a held want.

* ``ruling``: Juniper said the camera was wrong, and that sighting is all that a reason rests on. Once for each ruling. Orion decides.
* ``answer``: an exchange with somebody who matters ended while something was open between them. At most one a day for each of them. It waits
  for the end, so "hi, are you there?" does not use up the line and leave out what they said ten minutes later. Code never says that it IS the
  answer: ``dig someone answered`` is Orion's.
* ``review``: the day to look again came. Any act answers it. Nothing said is stored as ``looked``, and only when Prime was really shown it.
* ``exchange``: an exchange with somebody ended, or Juniper brought their own words. Once for each, and never when Orion has cited it already.

A ruling, an answer and a review that Prime was never shown (prime_thought_attention) are brought again after two days: offered is not told.
At most three lines a day are about people, of the six that wants, needs and people share, and what has waited longest goes first.

**No threshold, score or count starts any of these.** How Orion knows of somebody is not looked at here: it is no lower rank.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

from orion.person_model.resolve import People
from orion.someone.sightings import Sighting, all_wrong
from orion.someone.someone import EXCHANGE_GAP, Asked, Exchange, Someone, as_time, cite_words, exchanges
from orion.schemas.orion_someone import LOOK_AGAIN, NO_ROAD, OrionSomeoneEventV1
from orion.schemas.said import SPEAKER_UNKNOWN

FAMILY = "someone.offer"
PRODUCER = "orion-durable-runs.someone"
NOBODY = "unknown"                       # in the ref of an offer about somebody Orion has not opened
OFFER_LIFE = timedelta(hours=24)
SILENCE_IS_AN_ANSWER = timedelta(hours=48)  # after the offer: its own day, and a day for a turn Prime ordered from it
PEOPLE_A_DAY = 3                         # of the six a day that wants, needs and people share (orion/wants/offers.py OFFERS_A_DAY)
EXCHANGE_LINES_A_DAY = 2
EXCHANGE_OLD = timedelta(days=3)         # an exchange that got no line by then gets none
LABEL_CHARS = 200
_REF = re.compile(r"someone:([A-Za-z0-9][A-Za-z0-9_-]{0,55}):(someoneoffer_[0-9a-f]{12})")


@dataclass(frozen=True)
class SomeoneOffer:
    offer_id: str
    person_id: Optional[str]
    speaker: Optional[str]
    reason: str
    cause_ref: str
    label: str
    since: Optional[datetime] = None     # when it was first there to say. Not stored: only for the order

    @property
    def event_ref(self) -> str:
        return offer_ref(self.person_id, self.offer_id)

    def row(self, offered_at: datetime) -> dict[str, Any]:
        return {"offer_id": self.offer_id, "person_id": self.person_id, "speaker": self.speaker, "reason": self.reason, "cause_ref": self.cause_ref,
                "label": self.label, "offered_at": offered_at}


def offer_ref(person_id: Optional[str], offer_id: str) -> str:
    return f"someone:{person_id or NOBODY}:{offer_id}"


def parse_ref(event_ref: Optional[str]) -> Optional[tuple[Optional[str], str]]:
    """(person id, or None for somebody not opened; offer id) of an offer's ref, or None for every other ref."""
    m = _REF.fullmatch(str(event_ref or "").strip())
    return (None if m.group(1) == NOBODY else m.group(1), m.group(2)) if m else None


def _offer(person_id: Optional[str], reason: str, cause: str, label: str, speaker: Optional[str] = None,
           since: Optional[datetime] = None) -> SomeoneOffer:
    short = hashlib.sha256(f"{person_id or speaker}|{reason}|{cause}".encode()).hexdigest()[:12]
    return SomeoneOffer(f"someoneoffer_{short}", person_id, speaker, reason, cause, clip(label, LABEL_CHARS), since)


def _cause(o: Mapping[str, Any]) -> str:
    """Without the mark of a repeat. It is a "~", because the id of a part that Juniper brought has a "#" in it."""
    return str(o["cause_ref"]).split("~")[0]


def _told(offers: Iterable[Mapping[str, Any]], shown: Collection[str], now: datetime) -> list[Mapping[str, Any]]:
    """The offers that count: Prime was shown them, or there is still time for that."""
    return [o for o in offers if o["offer_id"] in shown or now - as_time(o["offered_at"]) < SILENCE_IS_AN_ANSWER]


def _waits_since(first: Optional[datetime], cause: str, offers: Iterable[Mapping[str, Any]]) -> Optional[datetime]:
    """One that was offered and not shown stands behind those that were never offered: else the same three would come back each time."""
    before = [as_time(o["offered_at"]) for o in offers if _cause(o) == cause]
    return max(before) + SILENCE_IS_AN_ANSWER if before else first


def _again(cause: str, offers: Iterable[Mapping[str, Any]]) -> str:
    """A cause that Prime never saw is offered again under an id of its own."""
    before = sum(_cause(o) == cause for o in offers)
    return f"{cause}~{before + 1}" if before else cause


def clip(text: Any, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _named(s: Someone) -> str:
    return clip(s.name or f"somebody with no name ({s.person_id[-6:]})", 40)


# --- ruling ------------------------------------------------------------------------------------------------------------

def ruling(s: Someone, states: Mapping[str, Sighting], offers: Iterable[Mapping[str, Any]], now: datetime, shown: Collection[str] = ()) -> Optional[SomeoneOffer]:
    wrong = all_wrong(s.cites, states) if s.matters else []
    mine = [o for o in offers if o["reason"] == "ruling" and o["person_id"] == s.person_id]
    told = {_cause(o) for o in _told(mine, shown, now)}
    new = next((w for w in wrong if w.ruling not in told), None)
    if new is None:
        return None
    right = f"it was {new.true_name}" if new.true_name else "no other name given"
    return _offer(s.person_id, "ruling", _again(str(new.ruling), mine),
                  f"Juniper said a camera was wrong: not {clip(new.camera_said, 30)}, {clip(right, 40)}. No other cite holds up why {_named(s)} matters. You decide", since=_waits_since(new.ruled_at, str(new.ruling), mine))


# --- answer ------------------------------------------------------------------------------------------------------------

def answer(s: Someone, rows: Iterable[Mapping[str, Any]], offers: Iterable[Mapping[str, Any]], now: datetime,
           shown: Collection[str] = ()) -> Optional[SomeoneOffer]:
    """``rows``: what they said, stored. Words said in a turn in which Orion wrote about them are not news. An exchange that may still go on
    waits, and is then one line with all of it."""
    if not s.matters or not s.open:
        return None
    mine = [o for o in offers if o["reason"] == "answer" and o["person_id"] == s.person_id]
    if any(now - as_time(o["offered_at"]) < OFFER_LIFE for o in mine):
        return None
    first, own_turns = min(a.asked_at for a in s.open), {e.get("turn_corr") for e in s.events} - {"", None}
    said = [x for x in exchanges(r for r in rows if as_time(r["at"]) > first and r.get("corr") not in own_turns) if now - x.ended >= EXCHANGE_GAP]
    caused = {_cause(o) for o in _told(mine, shown, now)}
    had = [i for i, x in enumerate(said) if any(r["ref"] in caused for r in x.rows)]
    new = said[had[-1] + 1:] if had else said
    if not new:
        return None
    x = new[-1]
    open_then = [a for a in s.open if a.asked_at < x.ended]
    if not open_then:
        return None
    longest = max(x.rows, key=lambda r: len(str(r["words"])))  # not their first words: a greeting says nothing. All of it is in dig someone <who>
    words = str(longest["words"])
    more = (" (Juniper brought it)" if longest.get("kind") == "carried" else "") + (f" ({len(x.rows)} messages)" if len(x.rows) > 1 else "")
    return _offer(s.person_id, "answer", _again(x.first_ref, mine), f"{_named(s)} said: \"{clip(words, 70)}\"{more} | {_open_words(open_then)}", since=_waits_since(new[0].ended, x.first_ref, mine))


def _open_words(items: Sequence[Asked]) -> str:
    a = items[-1]
    who = "you asked" if a.owes == "them" and a.kind == "question" else "they asked" if a.owes == "orion" and a.kind == "question" else a.kind
    return f"open between you, {who}: \"{clip(a.words, 50)}\"" + (f" (and {len(items) - 1} more)" if len(items) > 1 else "")


# --- review ------------------------------------------------------------------------------------------------------------

def look_day(s: Someone) -> Optional[datetime]:
    """The next day to look again. An act of any kind on or after the day is the answer, and the next look is 28 days after it."""
    if not s.matters or s.look_on is None:
        return None
    return s.last_said + LOOK_AGAIN if s.last_said is not None and s.last_said >= s.look_on else s.look_on


def _day_ref(s: Someone) -> str:
    return f"orion_someone_event:{s.look_event}@{look_day(s):%Y-%m-%d}"


def review(s: Someone, states: Mapping[str, Sighting], said: Optional[Sequence[Exchange]], offers: Iterable[Mapping[str, Any]], now: datetime,
           shown: Collection[str] = ()) -> Optional[SomeoneOffer]:
    """``said``: None when their exchanges were not read, and then no number is given. ``shown``: the offers Prime was really shown. One of those was answered by silence, and is not asked twice while that is being stored."""
    day = look_day(s)
    if day is None or day > now:
        return None
    base = _day_ref(s)
    mine = [o for o in offers if o["reason"] == "review" and o["person_id"] == s.person_id and _cause(o) == base]
    if any(now - as_time(o["offered_at"]) < SILENCE_IS_AN_ANSWER or o["offer_id"] in shown for o in mine):
        return None
    since = sum(x.ended > s.since for x in said or ())
    met = "" if said is None else f"{since} exchange{'' if since == 1 else 's'}, "
    return _offer(s.person_id, "review", _again(base, mine), f"the day to look again at {_named(s)}. You said: \"{clip(s.because, 60)}\" | cited {clip('; '.join(cite_words(c, states) for c in s.cites), 45)}"
                                               f" | since then {met}{len(s.open)} open", since=_waits_since(day, base, mine))


def looked(s: Someone, offers: Iterable[Mapping[str, Any]], shown: Collection[str], now: datetime) -> Optional[OrionSomeoneEventV1]:
    """The review was shown, its time is over, and Orion said nothing: that is an answer, and code stores it. The same silence has one id."""
    day = look_day(s)
    if day is None or day > now:
        return None
    done = [o for o in offers if o["reason"] == "review" and o["person_id"] == s.person_id and _cause(o) == _day_ref(s)
            and o["offer_id"] in shown and now - as_time(o["offered_at"]) >= SILENCE_IS_AN_ANSWER]
    if not done:
        return None
    return OrionSomeoneEventV1(event_id="someoneev_" + hashlib.sha256(f"looked|{done[0]['offer_id']}".encode()).hexdigest()[:12],
                               person_id=s.person_id, action="looked", at=now, look_on=now + LOOK_AGAIN)


# --- after an exchange -------------------------------------------------------------------------------------------------

def after_exchange(rows: Iterable[Mapping[str, Any]], people: People, known: Mapping[str, Someone], offers: Iterable[Mapping[str, Any]],
                   now: datetime) -> Optional[SomeoneOffer]:
    """The oldest ended exchange that has had no line. Nobody is told who should matter: every speaker but Juniper and Orion counts the same."""
    offers = [o for o in offers if o["reason"] == "exchange"]
    if sum(now - as_time(o["offered_at"]) < OFFER_LIFE for o in offers) >= EXCHANGE_LINES_A_DAY:
        return None
    had = {o["cause_ref"] for o in offers} | {c["ref"] for s in known.values() for e in s.events for c in e.get("cites") or ()}
    by: dict[tuple[Optional[str], str, str], list] = {}
    for r in rows:
        if r["s"] in NO_ROAD and r["s"] != SPEAKER_UNKNOWN:  # "several" is no one somebody, and dig opens nobody from it
            continue
        pid = people.who(r["s"])
        if pid is None or people.role(pid) not in ("interlocutor", "self"):
            # Two parts that Juniper brought without a name may be two people.
            by.setdefault((pid, "" if pid else r["s"], r["ref"] if r["s"] == SPEAKER_UNKNOWN and r.get("kind") == "carried" else ""), []).append(r)
    found = [(x, pid, speaker) for (pid, speaker, _), said in by.items() for x in exchanges(said)
             if EXCHANGE_GAP <= now - x.ended <= EXCHANGE_OLD and not had & {r["ref"] for r in x.rows}
             and not (pid in known and known[pid].matters)]
    if not found:
        return None
    x, pid, speaker = min(found, key=lambda f: (f[0].ended, f[0].first_ref))
    who = clip(people.name(pid) or "somebody with no name", 40) if pid else "somebody unknown" if speaker == "unknown" else clip(speaker, 40)
    can = "you can say what they are to you" if pid else "you can open them"
    what = f"Juniper brought words of {who}" if all(r.get("kind") == "carried" for r in x.rows) else f"an exchange with {who} ended"
    return _offer(pid, "exchange", x.first_ref, f"{what}: \"{clip(x.rows[0]['words'], 60)}\" | {can}, or say nothing. Nothing is a full answer",
                  None if pid else speaker, since=x.ended)


__all__ = ["EXCHANGE_LINES_A_DAY", "FAMILY", "NOBODY", "OFFER_LIFE", "PEOPLE_A_DAY", "PRODUCER", "SILENCE_IS_AN_ANSWER", "SomeoneOffer", "after_exchange", "answer", "look_day",
           "looked", "offer_ref", "parse_ref", "review", "ruling"]
