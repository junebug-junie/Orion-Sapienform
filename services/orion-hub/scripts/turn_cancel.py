from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, TypeVar

from fastapi import WebSocketDisconnect
from starlette.websockets import WebSocket, WebSocketState

logger = logging.getLogger("hub.turn_cancel")

T = TypeVar("T")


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


async def run_awaitable_cancel_on_ws_disconnect(
    websocket: WebSocket,
    awaitable: Awaitable[T],
    *,
    bus: Any,
    correlation_id: str,
    kind: str,
    poll_sec: float = 0.5,
) -> T:
    """
    Await a turn while polling websocket.client_state.
    On disconnect (poll or WebSocketDisconnect from send), cancel the in-flight
    FCC/harness motor so it does not orphan.
    """
    cancelled = False

    async def _cancel_once() -> None:
        nonlocal cancelled
        if cancelled:
            return
        cancelled = True
        logger.info(
            "ws_disconnect_cancel corr=%s kind=%s state=%s",
            correlation_id,
            kind,
            getattr(websocket, "client_state", None),
        )
        await cancel_in_flight_turn(
            bus=bus,
            correlation_id=correlation_id,
            kind=kind,
            reason="client_disconnect",
        )

    async def _watch() -> None:
        while True:
            if websocket.client_state != WebSocketState.CONNECTED:
                await _cancel_once()
                return
            await asyncio.sleep(poll_sec)

    watcher = asyncio.create_task(_watch(), name=f"ws-cancel-{correlation_id}")
    try:
        return await awaitable
    except WebSocketDisconnect:
        await _cancel_once()
        raise
    finally:
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass
