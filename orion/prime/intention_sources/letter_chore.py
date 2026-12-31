"""Intention adapter for one fix picked from a written daily letter (``letter_fix:<letter date>``).

Hub reads the one ``orion_day_letter`` row (services/orion-hub/scripts/letter_chore_desk.py ``fetch_letter``), so there is
no SQL here: Prime imports this module and has no right to read the letters table. The turn's task names every part of the letter and the dig that
prints it; the letter itself is not copied into the prompt, only what it carried forward. ``order_horizon`` counts
the 24 h from the order: a run in the open market may wait most of a day for a GPU, and Prime's act must outlast it.
The two-hour budget is ``TIMEOUT_SEC``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

from orion.chores.letter_chore import (
    CARRY_FORWARD_CAP,
    HORIZON_SEC,
    PREFIX,
    ROUTE,
    SOURCE,
    TIMEOUT_SEC,
    carry_instructions,
    letter_day,
)
from orion.dig.day_letter import mark_of_row
from orion.chores.turn import horizon_from, ordered_horizon, repo_name
from orion.schemas.intention import IntentionSourceV1, aware

order_horizon = ordered_horizon


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str,
          now: Optional[datetime] = None) -> Union[IntentionSourceV1, str]:
    day = letter_day(event_ref)
    if day is None:
        return f"not a letter concern: {event_ref!r}"
    if row is None or str(row.get("letter_date")) != day or not str(row.get("note_md") or "").strip():
        return f"no written letter for {day}"
    moment = aware(now or datetime.now(timezone.utc))
    return IntentionSourceV1(
        source=SOURCE,
        horizon_at=moment + timedelta(seconds=HORIZON_SEC),
        prompt=carry_instructions(day, why=why, repo=repo_name(), run_id=str(row.get("run_id") or ""),
                                  note_md=str(row.get("note_md") or ""),
                                  carry_forward_md=str(row.get("carry_forward_md") or ""), mark=mark_of_row(row)),
        route=ROUTE,
        route_target=day,
        quote_ref=f"orion_day_letter:{day}",
        retrieval_query=f"the daily letter of {day}",
        promised_at=moment,
    )


__all__ = ["CARRY_FORWARD_CAP", "HORIZON_SEC", "PREFIX", "ROUTE", "SOURCE", "TIMEOUT_SEC", "adapt", "horizon_from", "order_horizon",
           "ordered_horizon"]
