from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from orion.core.bus.async_service import OrionBusAsync
    from app.store import CompressionStore

logger = logging.getLogger("orion.graph-compression.stale_listener")
RECONNECT_SLEEP_S = 1.0

# orion:rdf:enqueue subscription and its _GRAPH_TO_SCOPE mapping removed
# 2026-07-28: orion-rdf-writer (the only other consumer of that channel) was
# retired, and live verification of this listener's own consumption found it
# was already dead weight -- the Redis stream key didn't exist (zero messages
# ever), and the one real producer (orion-cortex-exec's self-study induce/
# reflect verbs, retired 2026-10-30) wrote graph names this mapping didn't even recognize, so it
# only ever hit the "mark everything stale" fallback branch, and never
# observably did so (stale_queue was empty). See
# orion/bus/channels.yaml's orion:rdf:enqueue entry for the full writeup.

# OrionBusAsync.subscribe is an async context manager. It takes channel names
# and yields a pubsub. Passing the handler as a second argument made Redis
# treat a function as a channel name, so the listener never attached
# (issue #4623).


async def _enqueue(store: "CompressionStore", envelope: Any) -> None:
    try:
        payload = envelope.payload or {}
        scope = payload.get("scope")
        region_id = payload.get("region_id")
        reason = payload.get("reason", "explicit_stale_mark")
        store.enqueue_stale(scope=scope, region_id=region_id, reason=reason)
    except Exception as exc:
        logger.warning("stale_listener_explicit_handle_error reason=%s", exc)


async def run_stale_listener(
    *,
    bus: "OrionBusAsync",
    store: "CompressionStore",
    channel_stale: str,
) -> None:
    """
    Subscribes to orion:graph:compression:stale — explicit staleness marks
    from other services. A dropped socket resubscribes, the same way the
    other bus listeners do.
    """
    while True:
        try:
            async with bus.subscribe(channel_stale) as pubsub:
                logger.info("stale_listener_started channels=[%s]", channel_stale)
                async for raw in bus.iter_messages(pubsub):
                    try:
                        decoded = bus.codec.decode(raw.get("data"))
                    except Exception as exc:
                        logger.warning("stale_listener_decode_error reason=%s", exc)
                        continue
                    if decoded.ok and decoded.envelope is not None:
                        await _enqueue(store, decoded.envelope)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("stale_listener_reconnecting reason=%s", exc)
            await asyncio.sleep(RECONNECT_SLEEP_S)
