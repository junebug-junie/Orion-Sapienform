"""Intention adapter for the live check of a merged letter fix (``letter_verify:<letter date>:pr<n>:a<k>``).

No ``fetch``: Hub knows the merged pull request and the chat to report to (services/orion-hub/scripts/letter_verify_desk.py
``row``). ``order_horizon`` counts the 24 h from the order, like the fix itself. The turn's hour is ``TIMEOUT_SEC``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

from orion.chores.letter_verify import HORIZON_SEC, PREFIX, ROUTE, SOURCE, TIMEOUT_SEC, carry_instructions, parse_ref
from orion.chores.turn import horizon_from, ordered_horizon
from orion.schemas.intention import IntentionSourceV1, aware

order_horizon = ordered_horizon


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str,
          now: Optional[datetime] = None) -> Union[IntentionSourceV1, str]:
    parts = parse_ref(event_ref)
    if parts is None:
        return f"not a letter check: {event_ref!r}"
    if row is None:
        return "this check is not open: the pull request is not merged, or the check already ended"
    day, pr, attempt = parts
    moment = aware(now or datetime.now(timezone.utc))
    return IntentionSourceV1(
        source=SOURCE,
        horizon_at=moment + timedelta(seconds=HORIZON_SEC),
        prompt=carry_instructions(day, pr, attempt, why=why, pr_url=str(row.get("pr_url") or ""),
                                  title=str(row.get("title") or ""), sha=str(row.get("sha") or ""),
                                  merged_at=row["merged_at"].isoformat(), slip=str(row.get("slip") or "")),
        route=ROUTE,
        route_target=str(row.get("route_target") or "") or None,
        quote_ref=f"pull_request:{pr}",
        retrieval_query=f"PR #{pr}: {row.get('title') or 'a merged fix'}"[:1000],
        promised_at=moment,
    )


__all__ = ["HORIZON_SEC", "PREFIX", "ROUTE", "SOURCE", "TIMEOUT_SEC", "adapt", "horizon_from", "order_horizon",
           "ordered_horizon"]
