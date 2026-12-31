"""Who a stored speaker is: a person id, a role's own label ("orion"), "unknown", or a handle at a door ("reddit:name") -> one person, or nobody.

Pure: rows in, an id out. The rows are ``person`` (PERSONS_SQL) and the active ``person_link`` rows of ROAD_KINDS (ROADS_SQL).

A handle is never rewritten in a stored row: a chat row keeps the string its door wrote, and a reader resolves it here through the
``handle`` link with the same string. So a link that is taken back, or two people who turn out to be one, change what every row means
at the next read and change no row.

A camera is no road. ``vision_individual`` links are never read here, so a picture match can not decide who said something.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Optional

from orion.schemas.orion_someone import ROAD_KINDS
from orion.schemas.said import SPEAKER_JUNIPER, SPEAKER_ORION, SPEAKER_UNKNOWN

ROLE_OF_SPEAKER = {SPEAKER_JUNIPER: "interlocutor", SPEAKER_ORION: "self"}
PERSONS_SQL = ("SELECT person_id, display_name, role, status, merged_into, kind, opened_by, opened_from, said_name, created_at FROM person")
ROADS_SQL = ("SELECT person_id, source_kind, source_ref, decided_by, evidence_ref FROM person_link WHERE revoked_at IS NULL AND source_kind IN ("
             + ", ".join(f"'{k}'" for k in ROAD_KINDS) + ") ORDER BY created_at, link_id")


class People:
    """The person rows and the roads to them, as one read saw them."""

    def __init__(self, persons: Iterable[Mapping[str, Any]], roads: Iterable[Mapping[str, Any]] = ()) -> None:
        self.rows = {str(p["person_id"]): dict(p) for p in persons}
        self.roads = [dict(r) for r in roads if r["source_kind"] in ROAD_KINDS]
        self._by_road: dict[str, str] = {}
        for r in self.roads:  # one string is one road, whatever its kind: the first claim stands, and the writer refuses a second
            self._by_road.setdefault(str(r["source_ref"]), str(r["person_id"]))

    def kept(self, person_id: Optional[str]) -> Optional[str]:
        """The person this id is kept as ("same person as"), or None when there is no such person. A circle resolves to nobody."""
        seen: set[str] = set()
        at = str(person_id or "")
        while at in self.rows and at not in seen:
            seen.add(at)
            into = self.rows[at].get("merged_into")
            if not into:
                return at
            at = str(into)
        return None

    def with_role(self, role: str) -> Optional[str]:
        found = {self.kept(i) for i, p in self.rows.items() if p.get("role") == role} - {None}
        return next(iter(found)) if len(found) == 1 else None

    def who(self, speaker: Optional[str]) -> Optional[str]:
        """The person a stored speaker is, or None. "unknown", several people and a handle nobody was joined to are nobody."""
        s = str(speaker or "").strip()
        if not s or s == SPEAKER_UNKNOWN:
            return None
        if s in ROLE_OF_SPEAKER:
            return self.with_role(ROLE_OF_SPEAKER[s])
        return self.kept(s) if s in self.rows else self.kept(self._by_road.get(s))

    def named(self, speaker: Optional[str]) -> Optional[str]:
        """The row those words name, also when it is joined to another: a person id, or the one whose road it is. None: only a role, or nobody."""
        s = str(speaker or "").strip()
        return s if s in self.rows else self._by_road.get(s)

    def ids(self, person_id: str) -> set[str]:
        """This person's id and every id that is kept as it."""
        keep = self.kept(person_id)
        return {i for i in self.rows if keep is not None and self.kept(i) == keep}

    def speakers(self, person_id: str) -> list[str]:
        """Every string a chat row may hold for this person: their ids, their handles and logins, and the label of their role."""
        ids = self.ids(person_id)
        out = ids | {ref for ref, pid in self._by_road.items() if pid in ids}
        out |= {s for s, role in ROLE_OF_SPEAKER.items() if self.with_role(role) in ids}
        return sorted(out)

    def name(self, person_id: str) -> Optional[str]:
        """What they are called: what Orion was told, else the name on record. None: Orion has no name for them."""
        rows = [self.rows[i] for i in sorted(self.ids(person_id), key=lambda i: (i != self.kept(person_id), i))]
        return next((str(r[k]).strip() for k in ("display_name", "said_name") for r in rows if str(r.get(k) or "").strip()), None)

    def role(self, person_id: str) -> Optional[str]:
        return (self.rows.get(self.kept(person_id) or "") or {}).get("role")


__all__ = ["PERSONS_SQL", "People", "ROADS_SQL"]
