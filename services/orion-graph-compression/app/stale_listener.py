from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from orion.core.bus.resilience import run_subscription
from orion.schemas.graph_compression import CompressionStalenessMarkV1

if TYPE_CHECKING:
    from orion.core.bus.async_service import OrionBusAsync
    from app.store import CompressionStore

logger = logging.getLogger("orion.graph-compression.stale_listener")
LISTENER_NAME = "graph_compression_stale"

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
# (issue #4623). run_subscription is the shared resubscribe loop: backoff from
# 1 s doubling to 60 s, failure counters, and a ping watchdog for a deaf socket.


def handle_stale_message(store: "CompressionStore", codec: Any, msg: dict[str, Any]) -> bool:
    """Decode one pubsub message, check it against the registered schema, enqueue it.

    Returns True when a row was offered to the store. A mark that fails
    CompressionStalenessMarkV1 (for example no reason or no source_service) is
    logged and dropped: nothing is stamped on it that the sender did not send.
    """
    decoded = codec.decode(msg.get("data"))
    if not decoded.ok or decoded.envelope is None:
        logger.warning("stale_mark_rejected reason=decode_failed error=%s", decoded.error)
        return False
    try:
        mark = CompressionStalenessMarkV1.model_validate(decoded.envelope.payload or {})
    except ValidationError as exc:
        logger.warning(
            "stale_mark_rejected reason=schema_invalid errors=%s",
            [".".join(str(p) for p in e["loc"]) for e in exc.errors()],
        )
        return False
    # stale_queue rows are deleted on the next worker tick, so the sender and
    # its timestamp live in this log line, not in a column.
    logger.info(
        "stale_mark_received source_service=%s ts=%s scope=%s region_id=%s reason=%s",
        mark.source_service, mark.ts, mark.scope, mark.region_id, mark.reason,
    )
    store.enqueue_stale(scope=mark.scope, region_id=mark.region_id, reason=mark.reason)
    return True


async def run_stale_listener(
    *,
    bus: "OrionBusAsync",
    store: "CompressionStore",
    channel_stale: str,
) -> None:
    """Listen on orion:graph:compression:stale and enqueue each valid mark."""
    logger.info("stale_listener_started channels=[%s]", channel_stale)
    await run_subscription(
        bus,
        channel_stale,
        lambda msg: handle_stale_message(store, bus.codec, msg),
        stop_event=None,
        name=LISTENER_NAME,
    )
