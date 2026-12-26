"""Tells orion-durable-runs that a unified turn ended, so a pursuit the turn held gets its end written (POST /pursuits/turns/ended).

The end is told for every turn: Hub does not know which turns hold a pursuit, and durable-runs answers "none" for the rest. What is sent is
what the governor saw, never what Orion said. When nobody saw the outside content (a cut turn, no answer), None is sent, and the trail counts
the turn as marked. When durable-runs cannot be reached at all, its own sweep ends the turn hours later, as marked too.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Optional

import httpx

from orion.hub.live_turns import LiveTurn
from orion.schemas.orion_pursuit import PursuitTurnEndV1

logger = logging.getLogger("orion-hub.pursuit_turn_end")

TIMEOUT_SEC = 10.0
RETRY_AFTER_SEC = (2.0, 15.0, 60.0, 300.0)      # a durable-runs restart takes minutes


def end_of(turn: LiveTurn) -> PursuitTurnEndV1:
    note = "it was stopped" if turn.stopped else None if turn.ran is not None else "Hub got no answer about how it went"
    return PursuitTurnEndV1(turn_id=turn.correlation_id, outside_sources=turn.outside_content, ran=turn.ran, note=note)


async def _post(url: str, body: dict[str, Any]) -> int:
    async with httpx.AsyncClient(timeout=TIMEOUT_SEC) as client:
        return (await client.post(url, json=body)).status_code


class TurnEndReporter:
    """Registered with live_turns.on_ended at Hub startup. Never blocks a turn and never raises into one."""

    def __init__(self, base_url: str, *, post: Callable[[str, dict[str, Any]], Awaitable[int]] = _post,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep) -> None:
        self.url = f"{base_url.strip().rstrip('/')}/pursuits/turns/ended" if base_url.strip() else ""
        self._post, self._sleep = post, sleep
        self._tasks: set[asyncio.Task] = set()
        self.last_error: Optional[str] = None

    def __call__(self, turn: LiveTurn) -> None:
        if not self.url:
            return
        task = asyncio.get_running_loop().create_task(self.tell(end_of(turn)))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def tell(self, end: PursuitTurnEndV1) -> bool:
        body = end.model_dump(mode="json")
        for wait in (*RETRY_AFTER_SEC, None):
            try:
                status = await self._post(self.url, body)
                if status < 300:
                    self.last_error = None
                    return True
                self.last_error = f"http_{status}"
            except httpx.HTTPError as exc:
                self.last_error = type(exc).__name__
            if wait is None or self.last_error in ("http_404", "http_422"):  # an older durable-runs has no such route: asking again changes nothing
                break
            await self._sleep(wait)
        logger.warning("pursuit_turn_end_not_told corr=%s err=%s", end.turn_id, self.last_error)
        return False


__all__ = ["RETRY_AFTER_SEC", "TurnEndReporter", "end_of"]
