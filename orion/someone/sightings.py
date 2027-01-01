"""What a camera's word for somebody is worth now: not_confirmed, confirmed or wrong. Pure, apart from the SQL text.

The state belongs to the sighting and not to the someone, because a ruling of Juniper's is about one card. It is looked up at each read and
never copied: when she takes a ruling back and gives no new one, the line reads not_confirmed again. A wrong sighting stays in the record
and holds nothing up.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

NOT_CONFIRMED, CONFIRMED, WRONG = "not_confirmed", "confirmed", "wrong"
TABLES = ("vision_visit_belief", "vision_office_session")


@dataclass(frozen=True)
class Sighting:
    ref: str
    state: str = NOT_CONFIRMED
    camera_said: Optional[str] = None
    true_name: Optional[str] = None       # only when Juniper gave one
    ruling: Optional[str] = None          # vision_name_correction:<id>, for a wrong one
    ruled_at: Any = field(default=None, compare=False)

    def words(self) -> str:
        if self.state == WRONG:
            right = f"it was {self.true_name}" if self.true_name else "she gave no other name"
            return f"wrong: Juniper said it was not {self.camera_said or 'who the camera said'}, {right} [{self.ruling}]"
        said = f"the camera said {self.camera_said}" if self.camera_said else "the camera gave no name"
        return f"{said}, {self.state}"


def as_when(value: Any) -> Any:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value


def beliefs_sql(ids: str, *, views: bool) -> str:
    """Each camera decision about the cited visits, with the rulings that stand. ``ids``: SQL for a text[] of row ids. ``views``: Orion's
    read-only login sees the two views of schema orion_scope; the services read the tables, and those may not tell a name either
    (``shadow``). ``confirmed`` is only read through the views: the loop needs the wrong ones only."""
    if views:
        table, name, told = "orion_scope.vision_visit_belief", "b.person_label", "b.was_told"
        confirmed = ("EXISTS (SELECT 1 FROM orion_scope.vision_belief_check k WHERE k.belief_id = b.belief_id AND k.verdict = 'right')")
    else:
        table, name, told, confirmed = "vision_visit_belief", "b.person_label", "NOT b.shadow", "false"
    return f"""SELECT b.belief_id, b.visit_id, b.visit_kind, CASE WHEN {told} THEN {name} END AS person_label, {confirmed} AS confirmed,
  n.correction_id, n.said_label, n.true_label, n.corrected_at
FROM {table} b LEFT JOIN vision_name_correction n ON {told} AND n.withdrawn_at IS NULL AND n.stream_id = b.stream_id
  AND n.seen_at = b.started_at AND ({name} IS NULL OR n.said_label = {name})
WHERE b.belief_id = ANY ({ids}) OR (b.visit_kind = 'room' AND b.visit_id = ANY ({ids}))
ORDER BY b.decided_at DESC, n.corrected_at DESC NULLS LAST"""


def judge(cites: Iterable[Mapping[str, Any]], beliefs: Iterable[Mapping[str, Any]]) -> dict[str, Sighting]:
    """ref -> what it is worth now, for every cite of kind sighting. A cite no row says anything about is not_confirmed."""
    rows = list(beliefs)
    out: dict[str, Sighting] = {}
    for c in cites:
        if c.get("kind") != "sighting":
            continue
        ref, said = str(c["ref"]), c.get("camera_said") or None
        table, _, row_id = ref.partition(":")
        mine = [b for b in rows if (b["belief_id"] if table == TABLES[0] else b["visit_id"]) == row_id]
        if table == TABLES[1]:  # one visit can hold several people: only the one the cite names
            mine = [b for b in mine if said and said in (b["person_label"], b["said_label"])]
        ruled = [b for b in mine if b["correction_id"]]
        ruled = [b for b in ruled if b["said_label"] == said] or (ruled if len({b["correction_id"] for b in ruled}) == 1 else [])
        if ruled:
            r = ruled[0]
            out[ref] = Sighting(ref, WRONG, r["said_label"], r["true_label"] or None, f"vision_name_correction:{r['correction_id']}", as_when(r.get("corrected_at")))
        else:
            name = said or next((b["person_label"] for b in mine if b["person_label"]), None)
            out[ref] = Sighting(ref, CONFIRMED if any(b["confirmed"] for b in mine) else NOT_CONFIRMED, name)
    return out


def all_wrong(cites: Iterable[Mapping[str, Any]], states: Mapping[str, Sighting]) -> list[Sighting]:
    """The wrong sightings, when they are all that a reason cites. Empty: something still holds it up."""
    cites = list(cites)
    got = [states.get(str(c["ref"])) for c in cites if c.get("kind") == "sighting"]
    return got if cites and len(got) == len(cites) and all(s is not None and s.state == WRONG for s in got) else []


__all__ = ["CONFIRMED", "NOT_CONFIRMED", "Sighting", "WRONG", "all_wrong", "beliefs_sql", "judge"]
