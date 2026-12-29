"""What became of the car's house map: its checks and its end. The rules and the words, no I/O.

Design: docs/superpowers/specs/2026-12-29-body-house-map-design.md, "Who decides what" and part 9. orion-prediction stores
each result once, as a prediction_effect_estimate row, and the temporal self reads it as one experiment_result event.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

HOUSE_MAP_ACTION = "body_car.house_map"        # prediction_effect_estimate.action of every row here
HOUSE_MAP_ESTIMATOR = "house_map_result"       # a check or the end: Orion is told
HOUSE_MAP_ASKED_ESTIMATOR = "house_map_asked"  # Juniper was asked about the end: a mark, not an experience
VERSION = "v1"

# The gate, fixed on 2026-12-29 before any new roam. The map wins when its whole 97 percent range is below zero, on 12 or
# more new roams. It is read at most three times: after 25, 90 and 180 minutes of new driving.
GATE_RANGE, GATE_ROAMS, GATE_MINUTES = 97, 12, (25, 90, 180)

WON, NOT_WON = "won", "not_won"
WON_AND_TIME_UP, NO_VERDICT = "won_and_time_up", "no_verdict"


def gate_step(roams: int, minutes: float) -> Optional[int]:
    """Which of the three checks this much new driving allows, or None: not enough to read it."""
    return max((m for m in GATE_MINUTES if minutes >= m), default=None) if roams >= GATE_ROAMS else None


def _id(*parts: Any) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, ":".join(("house_map", VERSION, *map(str, parts)))))


def check_id(step: int) -> str:
    """One id a check, so that the first reading is the one that counts."""
    return _id("check", step)


def end_id(first_look_at: datetime, minutes_allowed: float, days: int) -> str:
    """One id an end. More driving or more days, once Juniper allowed them, end again and are told again."""
    return _id("end", first_look_at.astimezone(timezone.utc).isoformat(), f"{minutes_allowed:g}", days)


def asked_id(end: str) -> str:
    return _id("asked", end)


def check_summary(*, won: bool, step: int, minutes: float, roams: int) -> str:
    how = f"after {minutes:.0f} minutes of driving on {roams} roams"
    if won:
        return f"My car's house map won its check {how}: it guessed the next place better than plain counting did"
    return (f"My car's house map did not win its check {how}: it was not clearly better than plain counting at guessing the "
            "next place. " + ("That was the last check" if step == GATE_MINUTES[-1] else "That decides nothing yet"))


def end_result(*, why: str, minutes_used: float, minutes_allowed: float, days: int,
               last_check: Optional[Mapping[str, Any]]) -> tuple[str, str]:
    """(verdict, summary). last_check: details of the newest stored check, or None."""
    over = (f"its {minutes_allowed:g} minutes of driving are used up" if why == "minutes" else
            f"{days} days are over since its first look, with {minutes_used:.0f} of {minutes_allowed:g} minutes driven")
    if last_check is None and minutes_used < GATE_MINUTES[0]:
        verdict, said = NO_VERDICT, (f"The car drove too little to check it: a check needs {GATE_MINUTES[0]:g} minutes. So there is "
                                     "no verdict, and that says nothing about the map")
    elif last_check is None:
        verdict, said = NO_VERDICT, "Nobody has checked yet if it works, so there is no verdict"
    elif last_check.get("verdict") == WON:
        verdict, said = WON_AND_TIME_UP, "It had won its check: it guesses the next place better than plain counting"
    else:
        verdict, said = NO_VERDICT, "Its last check was not a clear win, so there is no verdict"
    return verdict, f"My car's house map stopped learning: {over}. {said}. What is stored stays"


__all__ = ["GATE_MINUTES", "GATE_RANGE", "GATE_ROAMS", "HOUSE_MAP_ACTION", "HOUSE_MAP_ASKED_ESTIMATOR", "HOUSE_MAP_ESTIMATOR",
           "NOT_WON", "NO_VERDICT", "WON", "WON_AND_TIME_UP", "asked_id", "check_id", "check_summary", "end_id", "end_result",
           "gate_step"]
