"""What Orion has said about somebody, and what is between the two of them. Pure: rows in, facts out.

* ``fold``: the events of ``orion_someone_event`` -> one ``Someone`` for each person.
* ``tie``: worked out from stored rows each time it is read. **It is never a score and nothing stores it.** Every line has the ids it rests on.

A section that could not be read says so. It never reads as "nothing".
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any, Optional

from orion.person_model.resolve import People
from orion.someone.sightings import Sighting
from orion.schemas.orion_someone import ENDS, HOLDS, LOOK_AGAIN
from orion.schemas.said import SPEAKER_JUNIPER

EXCHANGE_GAP = timedelta(minutes=30)  # a silence this long ends an exchange
FEW_EXCHANGES = 4                     # with fewer, nobody can say what is usual
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def as_time(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    if not isinstance(value, datetime):
        try:
            value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _key(e: Mapping[str, Any]) -> tuple[datetime, datetime, str]:
    """The order things happened in: Postgres's one clock, then the turn's own."""
    at = as_time(e.get("at")) or _EPOCH
    return (as_time(e.get("stored_at")) or at, at, str(e.get("event_id") or ""))


@dataclass(frozen=True)
class Asked:
    """Something open between them, in the words it was said in."""

    event_id: str
    owes: str          # them | orion
    kind: str          # question | promise | correction
    words: str
    asked_at: datetime
    cites: tuple[dict, ...] = ()
    closed_by: Optional[str] = None      # the answered event
    closed_at: Optional[datetime] = None
    closed_cites: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Someone:
    person_id: str
    name: Optional[str]
    kind: Optional[str]
    known_through: Optional[str]
    opened: Optional[dict]                      # the open event; None for somebody who was on record already
    matters: bool = False
    because: str = ""
    cites: tuple[dict, ...] = ()                # what the reason rests on now
    since: Optional[datetime] = None            # this time
    first_mattered: Optional[datetime] = None   # ever
    look_on: Optional[datetime] = None
    look_event: Optional[str] = None            # the act that set the day
    ended: Optional[dict] = None                # the let_go or did_not_survive that stands
    asked: tuple[Asked, ...] = ()
    last_said: Optional[datetime] = None        # Orion's newest act about them; looked is not one
    events: tuple[dict, ...] = field(default=(), compare=False)

    @property
    def open(self) -> tuple[Asked, ...]:
        return tuple(a for a in self.asked if a.closed_by is None)


def not_theirs(cite: Mapping[str, Any], people: People, person_id: str, left: Collection[str] = ()) -> bool:
    """These were cited as the person's own words, and somebody else said them, as things stand now. ``left``: the roads that were said not to
    be theirs. Words of a speaker nobody knows are Orion's to judge, and Juniper's may settle something."""
    s = str(cite.get("speaker") or "")
    if cite["kind"] not in ("exchange", "carried") or s in ("", SPEAKER_JUNIPER):
        return False
    who = people.who(s)
    return s in left if who is None else who != person_id


def roads_left(events: Iterable[Mapping[str, Any]]) -> set[str]:
    return {str(e["road_ref"]) for e in events if e["action"] == "apart" and e.get("road_ref") and not e.get("refused")}


def _settles(kind: str, cites: Sequence[Mapping[str, Any]], people: People, pid: str, left: Collection[str]) -> bool:
    """Whether an answer still closes what it closed. Not when only another person's words said so."""
    still = [c for c in cites if not not_theirs(c, people, pid, left)]
    if len(still) == len(cites):
        return True
    if kind == "correction":
        return any(c.get("speaker") == SPEAKER_JUNIPER or people.who(c.get("speaker")) == pid for c in still)
    return bool(still)


def fold(events: Iterable[Mapping[str, Any]], people: People) -> dict[str, Someone]:
    """person id -> what stands about them. Events of two ids that are one person are read as one. A refused event counts for nothing."""
    by: dict[str, list[dict]] = {}
    for e in events:
        kept = people.kept(e.get("person_id"))
        if kept is not None and not e.get("refused"):
            by.setdefault(kept, []).append(dict(e))
    return {pid: _fold_one(pid, sorted(evs, key=_key), people) for pid, evs in by.items()}


def _fold_one(pid: str, evs: list[dict], people: People) -> Someone:
    opened = next((e for e in evs if e["action"] == "open"), None)
    now: dict[str, Any] = {"matters": False, "because": "", "cites": (), "since": None, "look_on": None, "look_event": None, "ended": None}
    first = last_said = None
    asked: dict[str, Asked] = {}
    left = roads_left(evs)
    for e in evs:
        a, at, cites = e["action"], _key(e)[0], tuple(dict(c) for c in e.get("cites") or ())
        if a != "looked":
            last_said = at
        if a in HOLDS:
            if a != "matters" and not now["matters"]:
                continue  # nothing to change or to hold on to: dig refuses this, and a raced one counts for nothing
            first = first or at
            if a == "still":  # the reason holds, with whatever was added to it
                now["cites"] = now["cites"] + tuple(c for c in cites if c not in now["cites"])
            else:
                now["because"], now["cites"] = e["because"], cites or now["cites"]
            now.update(matters=True, since=now["since"] or at, ended=None)
        elif a in ENDS and now["matters"]:
            now.update(matters=False, since=None, look_on=None, look_event=None, ended=e)
        if now["matters"] and (a in HOLDS or a == "looked"):
            now.update(look_on=as_time(e.get("look_on")) or at + LOOK_AGAIN, look_event=str(e["event_id"]))
        if a == "asked":
            asked[str(e["event_id"])] = Asked(str(e["event_id"]), e["owes"], e["open_kind"], e["words"], at, cites)
        elif a == "answered" and (was := asked.get(str(e.get("closes_event_id")))) is not None and was.closed_by is None \
                and _settles(was.kind, cites, people, pid, left):
            asked[was.event_id] = Asked(was.event_id, was.owes, was.kind, was.words, was.asked_at, was.cites, str(e["event_id"]), at, cites)
    kinds = [people.rows[i].get("kind") for i in sorted(people.ids(pid), key=lambda i: i != pid)]
    return Someone(person_id=pid, name=people.name(pid), kind=next((k for k in kinds if k), None),
                   known_through=(opened or {}).get("known_through"), opened=opened, first_mattered=first, last_said=last_said,
                   asked=tuple(asked.values()), events=tuple(evs), **now)


# --- exchanges ---------------------------------------------------------------------------------------------------------

# One row for each thing somebody other than Orion said in a stored chat, in the columns carried words have too (carried.own_words_sql).
THEIR_ROWS_SQL = """SELECT * FROM (SELECT 'chat_history_log:' || c.id AS ref, c.id::text AS id, c.correlation_id AS corr, c.speaker AS s,
  c.created_at AT TIME ZONE 'UTC' AS at, c.prompt AS words, 'exchange' AS kind FROM chat_history_log c
  WHERE c.speaker IS NOT NULL AND c.speaker <> 'orion' AND btrim(coalesce(c.prompt, '')) <> '') said WHERE {where}"""


@dataclass(frozen=True)
class Exchange:
    first_ref: str
    began: datetime
    ended: datetime
    rows: tuple[dict, ...]


def exchanges(rows: Iterable[Mapping[str, Any]]) -> list[Exchange]:
    """One person's stored rows, cut where they were silent for EXCHANGE_GAP. Oldest first."""
    out: list[list[dict]] = []
    for r in sorted((dict(r) for r in rows), key=lambda r: (as_time(r["at"]), str(r["ref"]))):
        if out and as_time(r["at"]) - as_time(out[-1][-1]["at"]) < EXCHANGE_GAP:
            out[-1].append(r)
        else:
            out.append([r])
    return [Exchange(str(x[0]["ref"]), as_time(x[0]["at"]), as_time(x[-1]["at"]), tuple(x)) for x in out]


# --- the tie -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TieLine:
    text: str
    refs: tuple[str, ...]


@dataclass(frozen=True)
class TieSection:
    question: str
    lines: tuple[TieLine, ...] = ()
    note: Optional[str] = None  # why it could not be read, or what to know about it


def span(d: timedelta) -> str:
    hours = max(0, int(d.total_seconds() // 3600))
    return f"{hours // 24} day{'' if hours // 24 == 1 else 's'}" if hours >= 48 else f"{hours} hour{'' if hours == 1 else 's'}"


def last_and_usual(got: Optional[Sequence[Exchange]], now: datetime) -> TieSection:
    """A fact to read. Nothing is triggered by it. Cameras are never counted: a missed frame must not become an absence."""
    q = "How long since the last exchange, beside the usual gap?"
    if got is None:
        return TieSection(q, note="the stored exchanges could not be read, so there is no gap to give")
    if not got:
        return TieSection(q, note="no stored exchange with them")
    gaps = [b.began - a.ended for a, b in zip(got, got[1:])]
    usual = (f"the usual gap is {span(timedelta(seconds=median(g.total_seconds() for g in gaps)))}, over {len(got)} exchanges"
             if len(got) >= FEW_EXCHANGES else f"too few to know a usual gap ({len(got)} so far)")
    return TieSection(q, (TieLine(f"{span(now - got[-1].ended)} since the last one; {usual}", (got[-1].first_ref,)),))


def cite_words(cite: Mapping[str, Any], states: Mapping[str, Sighting]) -> str:
    """A cite with what it is. One that rests on a camera or on somebody's description says so."""
    kind, ref = cite["kind"], str(cite["ref"])
    if kind == "sighting":
        s = states.get(ref)
        return f"sighting {ref}: {s.words()}" if s is not None else f"sighting {ref}: whether anyone confirmed it could not be read"
    return {"told_about": f"told about them, not their own words: {ref}", "carried": f"their own words, carried: {ref}"}.get(kind, f"exchange {ref}")


def _asked_lines(items: Iterable[Asked]) -> tuple[TieLine, ...]:
    return tuple(TieLine(f"{a.asked_at:%Y-%m-%d}: \"{a.words}\"" + (f" (settled {a.closed_at:%Y-%m-%d})" if a.closed_at else ""),
                         (f"orion_someone_event:{a.event_id}", *(str(c["ref"]) for c in (*a.cites, *a.closed_cites)))) for a in items)


def tie(s: Someone, *, got: Optional[Sequence[Exchange]], did: Optional[Sequence[TieLine]], promised: Optional[Sequence[TieLine]],
        shared: Optional[Sequence[TieLine]], now: datetime, brought: Optional[Sequence[TieLine]] = (), states: Mapping[str, Sighting] = {}) -> list[TieSection]:
    """The questions of the design, in its order. A list that is None could not be read. ``did``: records of Orion's that rest on them.
    ``promised``: the promises code found in Orion's replies to them. ``shared``: memories of their exchanges.
    ``brought``: words of theirs that Juniper brought."""
    unread = "this could not be read"
    closed = [a for a in s.asked if a.closed_by is not None]
    theirs_done = [a for a in closed if a.owes == "them"]
    marked = [a for a in s.asked if a.owes == "orion" and a.kind == "promise"]
    moved = [e for e in s.events if e["action"] == "changed"]

    def rests_on(e: Mapping[str, Any]) -> str:
        weak = [cite_words(c, states) for c in e.get("cites") or () if c["kind"] in ("sighting", "told_about")]
        return f" (rests on {'; '.join(weak)})" if weak else ""

    did_lines = tuple(TieLine(f"{_key(e)[0]:%Y-%m-%d}: what you hold about them changed: \"{e['because']}\"{rests_on(e)}",
                              (f"orion_someone_event:{e['event_id']}", *(str(c["ref"]) for c in e.get("cites") or ()))) for e in moved)
    out = [
        TieSection("What have they asked that you have not answered?",
                   _asked_lines(a for a in s.open if a.owes == "orion" and a.kind == "question")),
        TieSection("What have you asked that they have not answered?", _asked_lines(a for a in s.open if a.owes == "them")),
        TieSection("What did you do or change because of them?", did_lines + tuple(did or ()), unread if did is None else None),
        TieSection("What did they do because of you, as far as anyone told you?", _asked_lines(theirs_done)),
        TieSection("What have you promised them, and is it kept?", _asked_lines(marked) + tuple(promised or ()),
                   unread + " beyond what you marked yourself" if promised is None else None),
        TieSection("What have you both been there for?", tuple(shared or ()), unread if shared is None else None),
        TieSection("Do you still owe them a correction?",
                   _asked_lines(a for a in s.open if a.owes == "orion" and a.kind == "correction"),
                   "it stays until they or Juniper say it is settled" if any(a.kind == "correction" for a in s.open) else None),
        last_and_usual(got, now),
        TieSection("What was carried to you from them?", tuple(brought or ()), unread if brought is None else None)]
    return out


__all__ = ["Asked", "Exchange", "FEW_EXCHANGES", "Someone", "THEIR_ROWS_SQL", "TieLine", "TieSection", "as_time", "cite_words", "exchanges",
           "fold", "last_and_usual", "not_theirs", "roads_left", "span", "tie"]
