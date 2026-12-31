from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("hub.turn_cancel")


async def publish_harness_run_cancel(
    bus: Any,
    *,
    correlation_id: str,
    reason: str = "client_disconnect",
) -> None:
    if bus is None or not correlation_id:
        return
    try:
        from scripts.harness_governor_client import HarnessGovernorClient

        await HarnessGovernorClient(bus).cancel(
            correlation_id=str(correlation_id),
            reason=str(reason or "client_disconnect"),
        )
    except Exception:
        logger.warning(
            "publish_harness_run_cancel failed corr=%s",
            correlation_id,
            exc_info=True,
        )


async def cancel_in_flight_turn(
    *,
    bus: Any,
    correlation_id: str,
    kind: str,
    reason: str = "client_disconnect",
) -> None:
    """Cancel the harness governor run that owns this correlation_id.

    Every Hub chat turn that can be cancelled runs in the governor. The Hub
    never spawns `claude` itself (agent-claude mode was removed 2026-12-03).
    """
    corr = str(correlation_id or "").strip()
    if not corr:
        return
    # Before the governor is told. A move posted after this is not_live. A move that already
    # passed the live-turn check is not recalled: this only hides the entry from lookup.
    # HTTP /api/chat never calls this (stop is keyed by the websocket connection). That
    # turn stays listed until execute_unified_turn returns.
    from orion.hub import live_turns

    live_turns.stop(corr)
    await publish_harness_run_cancel(bus, correlation_id=corr, reason=reason)
