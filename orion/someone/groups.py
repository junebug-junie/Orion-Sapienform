"""Which rows of ``person`` are one person now: worked out again from everything that was said about it, each time something is said.

Pure: what was said in, the groups out. ``person.merged_into`` holds only the result. Two services change it, both through here and behind
the same lock: orion-sql-writer for what Orion said (app/someone_record.py), Hub for what Juniper said on the People page.

* "These two are one" is a tie between the two ids that were named, and never between whole groups. "These are two" takes that tie away, and
  whoever had no other tie stands alone again. So nobody stays joined to somebody without words that say so.
* When the two are still joined through somebody else, every tie on the way between them goes: one of them must be wrong, and nobody but the
  one who said it can tell which. Nothing is guessed, and it can be said again.
* Orion's "these are two" has no end. Juniper's holds until she herself says that they are one.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from orion.person_model.resolve import People

ORION, JUNIPER, ON_RECORD = "orion", "juniper", "on_record"  # on_record: joined before anybody's words about it were kept
LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtext('orion_someone_event'))"
SAYINGS_SQL = """SELECT event_id AS id, person_id AS a, other_person_id AS b, action = 'same' AS same, 'orion' AS said_by, stored_at AS at, because,
  '{}'::text[] AS facts FROM orion_someone_event WHERE refused IS NULL AND action IN ('same', 'apart') AND other_person_id IS NOT NULL
UNION ALL SELECT join_id, person_id, other_person_id, same, said_by, at, '', moved_facts FROM person_join ORDER BY at, id"""

Pair = frozenset


@dataclass
class Standing:
    ties: dict[Pair, Mapping[str, Any]] = field(default_factory=dict)  # the two ids -> what was said that joins them
    # A tie that somebody else's "these are two" took away -> (the tie, what took it).
    lost: dict[Pair, tuple[Mapping[str, Any], Mapping[str, Any]]] = field(default_factory=dict)
    two: dict[Pair, Mapping[str, Any]] = field(default_factory=dict)   # the "these are two" that stand

    def juniper_said_two(self, a: Collection[str], b: Collection[str]) -> bool:
        return any(by["said_by"] != ORION and p & set(a) and p & set(b) for p, by in self.two.items())

    def group(self, person_id: str) -> set[str]:
        near: dict[str, set[str]] = {}
        for x, y in map(tuple, self.ties):
            near.setdefault(x, set()).add(y)
            near.setdefault(y, set()).add(x)
        out, todo = {person_id}, [person_id]
        while todo:
            new = near.get(todo.pop(), set()) - out
            out |= new
            todo += new
        return out

    def way(self, a: str, b: str) -> list[Pair]:
        """The ties on the shortest way from a to b; empty when there is none."""
        came: dict[str, Optional[str]] = {a: None}
        todo = deque([a])
        while todo and b not in came:
            at = todo.popleft()
            for near in sorted(next(iter(p - {at})) for p in self.ties if at in p):
                if near not in came:
                    came[near] = at
                    todo.append(near)
        out: list[Pair] = []
        while b in came and came[b] is not None:
            out.append(Pair((b, came[b])))
            b = came[b]
        return out[::-1]


def said(a: str, b: str, same: bool, said_by: str, *, at: Optional[datetime] = None, id: str = "", because: str = "") -> dict[str, Any]:
    return {"id": id, "a": a, "b": b, "same": same, "said_by": said_by, "at": at, "because": because, "facts": []}


def standing(sayings: Iterable[Mapping[str, Any]]) -> Standing:
    """``sayings``: rows of SAYINGS_SQL, oldest first."""
    out = Standing()
    for s in sayings:
        pair = Pair((s["a"], s["b"]))
        if len(pair) == 1:
            continue
        if s["same"]:
            out.ties[pair] = s
            out.lost.pop(pair, None)
            if s["said_by"] != ORION:  # her newer word is over her older one, and never over Orion's
                out.two = {p: by for p, by in out.two.items() if by["said_by"] == ORION or not out.way(*sorted(p))}
        else:
            if out.two.get(pair, s)["said_by"] != ORION or s["said_by"] == ORION:
                out.two[pair] = s
            if s["said_by"] != ORION:  # she says so too: nothing of hers was undone by this
                out.lost.pop(pair, None)
        for p, by in out.two.items():
            while way := out.way(*sorted(p)):
                for tie in way:
                    was = out.ties.pop(tie)
                    if was["said_by"] != ORION and by["said_by"] == ORION:
                        out.lost[tie] = (was, by)
    return out


def unsaid(people: People, now: Standing) -> list[tuple[str, str]]:
    """Joined on record with no words that say so (from before they were kept): (the one joined, the one kept)."""
    return [(i, str(r["merged_into"])) for i, r in sorted(people.rows.items())
            if r.get("merged_into") and str(r["merged_into"]) in people.rows and str(r["merged_into"]) not in now.group(i)]


def keeper_key(people: People, person_id: str) -> tuple:
    """Somebody on record before Orion opened anyone is kept, else the one opened first."""
    row = people.rows[person_id]
    return row["status"] == "met", str(row.get("created_at") or ""), person_id


def chosen(now: Standing, group: Collection[str]) -> set[str]:
    """The names Juniper joined others to, in this group, and did not join to anybody herself."""
    hers = [t for pair, t in now.ties.items() if t["said_by"] != ORION and pair <= set(group)]
    return {str(t["b"]) for t in hers} - {str(t["a"]) for t in hers}


def regroup(people: People, now: Standing, *, keep: Optional[str] = None) -> dict[str, Optional[str]]:
    """The rows whose ``merged_into`` changes -> its new value. Kept is, in this order: Juniper's own row, always (her role is on it, and what
    only she may have on record); ``keep``; the name she joined the others to; whoever was kept so far; then ``keeper_key``."""
    out: dict[str, Optional[str]] = {}
    done: set[str] = set()
    for i in sorted(people.rows):
        if i in done:
            continue
        group = now.group(i) & set(people.rows)
        done |= group
        picked = chosen(now, group)
        root = min(group, key=lambda x: (people.rows[x].get("role") != "interlocutor", x != keep, x not in picked,
                                         bool(people.rows[x].get("merged_into")), keeper_key(people, x)))
        for x in group:
            want = None if x == root else root
            if (people.rows[x].get("merged_into") or None) != want:
                out[x] = want
    return out


def facts_home(sayings: Iterable[Mapping[str, Any]], before: People, changed: Mapping[str, Optional[str]]) -> list[tuple[str, str, list[str]]]:
    """What Juniper told about somebody goes with them when they are parted from the one kept: (fact id, whose it is now, the ids it may be
    on). Only facts that a join of hers moved are known by whom they were about; the others stay where they are."""
    of: dict[str, str] = {}
    for s in sayings:
        for f in s.get("facts") or ():
            of.setdefault(str(f), str(s["a"]))
    out = []
    for fact, person in of.items():
        if person not in before.rows:
            continue
        now = changed.get(person, before.rows[person].get("merged_into")) or person
        if now != before.kept(person):
            out.append((fact, now, sorted(before.ids(person))))
    return out


__all__ = ["JUNIPER", "LOCK_SQL", "ON_RECORD", "ORION", "SAYINGS_SQL", "Standing", "chosen", "facts_home", "keeper_key", "regroup", "said", "standing", "unsaid"]
