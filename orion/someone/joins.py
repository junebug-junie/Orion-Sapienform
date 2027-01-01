"""May two someones be one, or a road be joined to one? Pure. dig asks before it sends, and orion-sql-writer asks again before it stores.

The dangerous failure is two real people merged into one. So "these are two" always wins over "these are one", and a camera's match is
never the reason for a join: Orion joins a name or a handle by the words that say so, and somebody the cameras know only by the words of
Juniper or of that person.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any, Optional

from orion.person_model.resolve import People
from orion.schemas.said import SPEAKER_JUNIPER, words_are_junipers

THEMSELF, JUNIPER = "themself", "juniper"


def said_by(rows: Iterable[Mapping[str, Any]], people: People, ids: Collection[str]) -> set[str]:
    """Whose words the cited chat rows are: juniper, themself (one of ``ids``), or neither. A row: speaker, speaker_basis, door."""
    out = set()
    for r in rows:
        who = people.who(r.get("speaker"))
        if words_are_junipers(speaker=r.get("speaker") or SPEAKER_JUNIPER, speaker_basis=r.get("speaker_basis"), door=r.get("door")):
            out.add(JUNIPER)
        elif (who is not None and who in ids) or r.get("speaker") in ids:  # their own row from a handle that is not joined yet
            out.add(THEMSELF)
    return out


def standing_apart(events: Iterable[Mapping[str, Any]], a: Collection[str], *, b: Collection[str] = (), road: Optional[str] = None) -> Optional[str]:
    """The event that says these are two, or that this road is not theirs. It has no end: two always wins over one."""
    for e in events:
        if e["action"] != "apart" or e.get("refused"):
            continue
        x, y = e["person_id"], e.get("other_person_id")
        if (road is not None and e.get("road_ref") == road and x in a) or (y is not None and ((x in a and y in b) or (x in b and y in a))):
            return str(e["event_id"])
    return None


def two_people(events: Iterable[Mapping[str, Any]], people: People, a: Collection[str], b: Collection[str]) -> Optional[str]:
    """The event that says these are two: by name, or because one of them has a road that the other was said not to have."""
    events = list(events)
    if (two := standing_apart(events, a, b=b)) is not None:
        return two
    return next((two for r in people.roads for mine, other in ((a, b), (b, a))
                 if r["person_id"] in mine and (two := standing_apart(events, other, road=str(r["source_ref"]))) is not None), None)


def unproven_camera(ids: Collection[str], cameras: Collection[str], spoke: Collection[str]) -> Optional[str]:
    """Why somebody the cameras know can not be joined to anything on these words. ``spoke``: whose words were cited, as seen from them
    (``said_by`` with only their own ids): a stranger who says "I am X" is not X's word."""
    if set(ids) & set(cameras) and not spoke:
        return ("one of them is known from a camera, so only Juniper's words can say it, or that person's own by a road that is theirs already: "
                "cite the row where one of them says so, with --said-by")
    return None


def refuse_same(a: str, b: str, *, people: People, events: Iterable[Mapping[str, Any]], cameras: Collection[str], different: bool,
                spoke_a: Collection[str], spoke_b: Collection[str]) -> Optional[str]:
    """Why these two can not be made one, or None. ``cameras``: the person ids a camera group is linked to. ``different``: Juniper said that
    they are two. ``spoke_a``, ``spoke_b``: whose words were cited, as seen from each of the two."""
    ka, kb = people.kept(a), people.kept(b)
    if ka is None or kb is None:
        return "one of them is not on record"
    if ka == kb:
        return "they are one already"
    if {people.role(ka), people.role(kb)} & {"self", "animal"} or "not_a_person" in (people.rows[ka]["status"], people.rows[kb]["status"]):
        return "one of them is not a person who can be somebody else"
    ids_a, ids_b = people.ids(ka), people.ids(kb)
    if (two := two_people(events, people, ids_a, ids_b)) is not None:
        return f"these are two people, by {two}, and that always wins"
    if different:
        return "Juniper said these are different people, and that always wins"
    return unproven_camera(ids_a, cameras, spoke_a) or unproven_camera(ids_b, cameras, spoke_b)


__all__ = ["JUNIPER", "THEMSELF", "refuse_same", "said_by", "standing_apart", "two_people", "unproven_camera"]
