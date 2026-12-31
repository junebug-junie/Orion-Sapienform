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


def refuse_same(a: str, b: str, *, people: People, events: Iterable[Mapping[str, Any]], cameras: Collection[str], different: bool,
                spoke: Collection[str]) -> Optional[str]:
    """Why these two can not be made one, or None. ``cameras``: the person ids a camera group is linked to. ``different``: Juniper said
    "different people" about their camera groups. ``spoke``: whose words were cited (``said_by``)."""
    ka, kb = people.kept(a), people.kept(b)
    if ka is None or kb is None:
        return "one of them is not on record"
    if ka == kb:
        return "they are one already"
    if {people.role(ka), people.role(kb)} & {"self", "animal"} or "not_a_person" in (people.rows[ka]["status"], people.rows[kb]["status"]):
        return "one of them is not a person who can be somebody else"
    ids_a, ids_b = people.ids(ka), people.ids(kb)
    if (two := standing_apart(events, ids_a, b=ids_b)) is not None:
        return f"these are two people, by {two}, and that always wins"
    if different:
        return "Juniper said these are different people, and that always wins"
    if (ids_a | ids_b) & set(cameras) and not spoke:
        return "one of them is known from a camera, so only that person's words or Juniper's can say it: cite the row where one of them says so"
    return None


def keeper(a: str, b: str, people: People) -> tuple[str, str]:
    """(kept, merged): somebody on record before Orion opened anyone is kept, else the one opened first."""
    ka, kb = people.kept(a), people.kept(b)
    order = sorted((ka, kb), key=lambda i: (people.rows[i]["status"] == "met", str(people.rows[i].get("created_at") or ""), i))
    return order[0], order[1]


__all__ = ["JUNIPER", "THEMSELF", "keeper", "refuse_same", "said_by", "standing_apart"]
