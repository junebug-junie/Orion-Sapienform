"""Which chronicle rows a sentinel's change may not become (issue #5158; sentinels design, "A live guard on the tag").

Hunger wakes Prime on a row that says ``surprise_kind = 'surprisal'`` and, for a finding of the explorers, ``independent = true``. Nothing in
the database checks either word. ``refusal`` is the one rule. The chronicle asks it before it stores a window
(services/orion-durable-runs/app/temporal_self_store.py), and scripts/check_sentinel_guard_live.py asks it of every stored row.

Standard library only, and no import from orion: the check runs on the host's own Python, which has no pydantic.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

FINDING_KIND = "exploration_finding"
# -ln of a stated chance, or the distance between two beliefs. A third unit would be compared with a bar that does not fit it.
SURPRISE_KINDS = ("surprisal", "kl")
# What a finished grading holds (orion-prediction app/scouts/grading.py grading_record). One that failed holds only its forecast and a reason.
GRADING_PARTS = {"graded": dict, "inputs": list, "acts": list, "untraced_acts": list, "acts_checked": int, "acts_found": int,
                 "acts_untraced": int, "reason": str}


def _grading_gap(look: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Why this look does not show that a change was independent. ``look``: its scout_look row."""
    if look is None:
        return "it names no stored look"
    if look.get("independent") is not True:
        return "its look was not graded independent"
    record = look.get("grading_json")
    record = record if isinstance(record, Mapping) else {}
    missing = [k for k, shape in GRADING_PARTS.items() if not isinstance(record.get(k), shape) or isinstance(record.get(k), bool)]
    if missing or not record["inputs"]:
        return f"its look's grading record is not complete: {', '.join(missing) or 'inputs'}"
    if record["acts_untraced"]:
        return "its look has acts nobody could trace"
    if not record["acts_checked"]:          # orion/prime/agenda.py UNCHECKED_MAY_WAKE_PRIME: a test holds the two together
        return "its look had no act to check"
    return None


def refusal(source_kind: str, payload: Mapping[str, Any], look: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Why this row may not stand, or None. A finding marked false or unknown passes: hunger does not count it. Rows of other writers
    answer only for the unit of their surprise."""
    unit = payload.get("surprise_kind")
    if unit is not None and unit not in SURPRISE_KINDS:
        return f"surprise_kind is {unit!r}, not one of {', '.join(SURPRISE_KINDS)}"
    if source_kind != FINDING_KIND or payload.get("independent") in (None, False):
        return None
    if payload["independent"] is not True:
        return f"independent is {payload['independent']!r}, not true, false or null"
    return _grading_gap(look)


__all__ = ["FINDING_KIND", "GRADING_PARTS", "SURPRISE_KINDS", "refusal"]
