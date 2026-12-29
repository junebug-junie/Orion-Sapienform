"""What became of the car's house map: its checks, its end, and that Juniper was asked. Each is stored once.

Design: docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 9. Rules and words:
orion/embodiment/roam/house_map_result.py. A check comes from the offline test (house_map_replay.py --store), an end
from orion-body-roam. Both become one experiment_result event on Orion's timeline. claim_kind is
'observational_effect': nothing was randomised.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from orion.embodiment.roam.house_map_result import (GATE_RANGE, HOUSE_MAP_ACTION, HOUSE_MAP_ASKED_ESTIMATOR,
                                                    HOUSE_MAP_ESTIMATOR, NOT_WON, WON, asked_id, check_id, check_summary,
                                                    end_id, end_result, gate_step)
from orion.schemas.prediction import HouseMapAskedV1, HouseMapCheckV1, HouseMapEndV1, HouseMapResultV1

logger = logging.getLogger("orion-prediction.house_map")


class NotEnoughDriving(ValueError):
    """The gate may not be read yet."""


def record(store, body: HouseMapCheckV1 | HouseMapEndV1 | HouseMapAskedV1, now: datetime) -> HouseMapResultV1:
    rows = {str(r["estimate_id"]): r for r in store.effects_of(HOUSE_MAP_ACTION)}
    row: dict[str, Any] = {"action": HOUSE_MAP_ACTION, "series_id": "house_map_next_place", "effect": None, "ci_lo": None,
                           "ci_hi": None, "p_value": None, "n": 0, "claim_kind": "observational_effect", "created_at": now}
    details: dict[str, Any] = {"estimator": HOUSE_MAP_ESTIMATOR, "what": body.what}
    if isinstance(body, HouseMapCheckV1):
        step = gate_step(body.roams, body.minutes)
        if step is None:
            raise NotEnoughDriving(f"{body.roams} roams and {body.minutes:.1f} minutes are not enough to read the gate")
        won, result_id = body.ci_hi < 0, check_id(step)
        row.update(effect=body.effect, ci_lo=body.ci_lo, ci_hi=body.ci_hi, n=body.roams)
        details.update(verdict=WON if won else NOT_WON, step=step, minutes=body.minutes, roams=body.roams, range_pct=GATE_RANGE,
                       summary=check_summary(won=won, step=step, minutes=body.minutes, roams=body.roams))
    elif isinstance(body, HouseMapEndV1):
        checks = [r["details"] for r in rows.values() if r["details"].get("what") == "check"]
        last = max(checks, key=lambda d: d["step"], default=None)
        result_id = end_id(body.first_look_at, body.minutes_allowed, body.days)
        verdict, summary = end_result(why=body.why, minutes_used=body.minutes_used, minutes_allowed=body.minutes_allowed,
                                      days=body.days, last_check=last)
        details.update(body.model_dump(mode="json"), verdict=verdict, summary=summary)
    else:
        if (rows.get(str(body.end_id)) or {"details": {}})["details"].get("what") != "end":
            raise LookupError("no such end")
        result_id = asked_id(str(body.end_id))
        details.update(estimator=HOUSE_MAP_ASKED_ESTIMATOR, end_id=str(body.end_id))
    had = rows.get(result_id)
    if had is None:
        store.insert_effect({**row, "estimate_id": result_id, "details": details})
        logger.info("house_map_result what=%s verdict=%s", body.what, details.get("verdict"))
    else:
        details = had["details"]
    return HouseMapResultV1(result_id=result_id, stored=had is None, verdict=details.get("verdict"),
                            summary=details.get("summary"), asked=asked_id(result_id) in rows)
