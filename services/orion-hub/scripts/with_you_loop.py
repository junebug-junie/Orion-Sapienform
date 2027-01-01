"""Once a minute: move or stale the pin. Push a with_you_ask frame on the chat socket."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("orion-hub.with_you")

KIND = "with_you_ask"
TICK_SEC = 60.0

_connections_provider: Callable[[], Dict[str, Any]] = lambda: {}
_pool_provider: Callable[[], Any] = lambda: None
_enabled: Callable[[], bool] = lambda: True
_task: Optional[asyncio.Task] = None


def configure(*, connections_provider, pool_provider, enabled) -> None:
    global _connections_provider, _pool_provider, _enabled
    _connections_provider = connections_provider
    _pool_provider = pool_provider
    _enabled = enabled


def _push(payload: Dict[str, Any]) -> None:
    for connection_id, entry in list((_connections_provider() or {}).items()):
        queue = entry.get("queue") if isinstance(entry, dict) else None
        if queue is None:
            continue
        try:
            queue.put_nowait(dict(payload))
        except Exception as exc:  # noqa: BLE001
            logger.warning("with_you_push_failed connection=%s err=%s", connection_id, exc)


async def push_ask(ask: dict[str, Any]) -> None:
    _push({"kind": KIND, "ask": ask, "enabled": bool(_enabled())})


async def _tick() -> None:
    pool = _pool_provider()
    if pool is None:
        return
    from scripts.with_you_store import PostgresStore

    try:
        await PostgresStore(pool).tick_clock(enabled=bool(_enabled()))
        waiting = await PostgresStore(pool).waiting_cards()
    except Exception:
        logger.warning("with_you_tick_failed", exc_info=True)
        return
    pinned = next((a for a in waiting if a.get("pin_held")), None)
    _push({"kind": KIND, "ask": pinned, "asks": waiting, "enabled": bool(_enabled())})


async def _run() -> None:
    while True:
        await _tick()
        await asyncio.sleep(TICK_SEC)


async def start() -> None:
    global _task
    if _task is None or _task.done():
        _task = asyncio.create_task(_run())


async def stop() -> None:
    global _task
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except asyncio.CancelledError:
            pass
        _task = None
