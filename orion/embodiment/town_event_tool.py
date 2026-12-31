"""Cortex helper: publish a TownSimEventRequestV1 onto the town bus."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.resilience import publish_with_reconnect
from orion.schemas.town_sim import TownSimEventRequestV1

REQUEST_CHANNEL = "orion:town:sim:event:request"
RESULT_CHANNEL = "orion:town:sim:event:result"


async def request_town_event(
    bus: Any,
    candidate: dict[str, Any],
    *,
    producer: str,
    node: str = "unknown",
) -> dict[str, Any]:
    """Validate and publish an Orion/Juniper town event request.

    Caps and Convex inject happen in embodiment. This only puts the request on
    the bus. Returns the validated payload (accepted/refused is async on result).
    """
    if "correlation_id" not in candidate:
        candidate = {**candidate, "correlation_id": str(uuid4())}
    if "requested_by" not in candidate:
        candidate = {**candidate, "requested_by": producer}
    if "source" not in candidate:
        candidate = {**candidate, "source": "orion" if producer == "orion-cortex-exec" else "juniper"}
    request = TownSimEventRequestV1.model_validate(candidate)
    env = BaseEnvelope(
        kind="town.sim.event.request.v1",
        source=ServiceRef(name=producer, node=node),
        correlation_id=request.correlation_id,
        payload=request.model_dump(mode="json"),
    )
    await publish_with_reconnect(bus, REQUEST_CHANNEL, env, log_label="town_event_tool")
    return {"ok": True, "channel": REQUEST_CHANNEL, "correlation_id": request.correlation_id, "result_channel": RESULT_CHANNEL}
