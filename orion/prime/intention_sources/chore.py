"""Intention adapter for one chore (an open GitHub issue Prime may take on).

There is no ``order_horizon``. Hub refuses an order when now is within two hours
of ``horizon_at`` (``MIN_RUN_ROOM_SEC``). The two-hour budget is ``TIMEOUT_SEC``
on the order. ``horizon_at`` stays about 24 hours ahead, so a yes is not refused
on the spot. A yes in the last two hours of that day-long window is refused.

``fetch`` does not read SQL. The desk still needs a pool before it calls here;
a down pool is retried, not treated as "no such issue". ``take_on_refusal``
stays None: a missing number is refused in ``adapt``.

``record_orion_rank`` is the only writer of Orion's board order. The Hub page
does not call it. A refusal does not call it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

from orion.chores.turn import (
    HORIZON_SEC,
    PREFIX,
    TIMEOUT_SEC,
    carry_instructions,
    horizon_from,
    issue_number,
    ordered_horizon,
    rank_update,
    repo_name,
)
from orion.schemas.intention import IntentionSourceV1, aware

SOURCE = "chore"
ROUTE = "chore_pr"

__all__ = [
    "HORIZON_SEC", "PREFIX", "ROUTE", "SOURCE", "TIMEOUT_SEC", "adapt", "fetch", "horizon_from",
    "ordered_horizon", "record_orion_rank", "take_on_refusal",
]


def take_on_refusal(_concern: Any) -> Optional[str]:
    return None


async def fetch(_conn: Any, event_ref: str) -> Optional[dict[str, Any]]:
    number = issue_number(event_ref)
    if number is None:
        return None
    return {"issue": number}


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str,
          now: Optional[datetime] = None) -> Union[IntentionSourceV1, str]:
    number = issue_number(event_ref)
    if number is None:
        return f"not a chore concern: {event_ref!r}"
    if row is None or int(row.get("issue") or 0) != number:
        return f"no chore issue {number}"
    moment = aware(now or datetime.now(timezone.utc))
    return IntentionSourceV1(
        source=SOURCE,
        # About a day ahead. Not yes+7200: that fails Hub's two-hour room check immediately.
        horizon_at=moment + timedelta(seconds=HORIZON_SEC),
        prompt=carry_instructions(number, why, repo_name()),
        route=ROUTE,
        route_target=str(number),
        quote_ref=f"github:issue:{number}",
        retrieval_query=f"GitHub issue {number}",
        # The order's own time, so a new chore does not outrank an older promise.
        promised_at=moment,
    )


def record_orion_rank(progress: dict[str, Any], orion_order: list[int], *, issue: int, act_id: str,
                      day: str) -> tuple[dict[str, Any], list[int], Optional[dict[str, Any]]]:
    """Replace Orion's stored order with this one issue. The caller writes Redis and the event.

    ``orion_order`` is the list being replaced. A refusal does not call this, so that list stays.
    """
    progress, order, event = rank_update(progress, orion_order, issue=issue, act_id=act_id, day=day)
    return progress, order or [int(n) for n in orion_order], event
