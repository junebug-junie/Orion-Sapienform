"""What is left of the experiments that paused world pulse reading (issue #3291). They ran from 2026-12-23 and are retired: nothing
holds a read any more, and no new result is made. Their stored results stay readable, and this says which of them measured something.

An experiment's own check says whether its hold worked (``details.manipulation.verdict``). AI Town's holds (app/town_hold.py)
store the same verdict.
"""
from __future__ import annotations

from typing import Any, Mapping

PASSED = "passed"
RETIRED_ACTION = "run_cap:hub.world_pulse_read"


def hold_failed(row: Mapping[str, Any]) -> bool:
    """A stored result whose own check says the hold was not shown to work (reading or AI Town): it measured nothing.
    False for a row that carries no such check (a camera experiment, an observational estimate)."""
    verdict = ((row.get("details") or {}).get("manipulation") or {}).get("verdict")
    return verdict is not None and verdict != PASSED


def measured_nothing(exp: Mapping[str, Any], store: Any) -> bool:
    """A finished pause of reading with no stored result whose hold was shown to work. False for any other action."""
    if exp["action"] != RETIRED_ACTION:
        return False
    mine = [r for r in store.effects(exp["action"], exp["series_id"]) if str(r.get("experiment_id")) == str(exp["experiment_id"])]
    return not any(((r.get("details") or {}).get("manipulation") or {}).get("verdict") == PASSED for r in mine)
