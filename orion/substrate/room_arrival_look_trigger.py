"""Publish one room-arrival look request after attention wins (patch 3)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from orion.schemas.vision import RoomArrivalLookRequestV1
from orion.vision.room_arrival_look import pick_arrival_event_id


def build_room_arrival_look_request(
    *,
    arrival_event_id: str,
    stream_id: str,
    correlation_id: str | None = None,
    requested_at: datetime | None = None,
) -> RoomArrivalLookRequestV1:
    return RoomArrivalLookRequestV1(
        arrival_event_id=arrival_event_id,
        stream_id=stream_id,
        correlation_id=correlation_id or str(uuid.uuid4()),
        requested_at=requested_at or datetime.now(timezone.utc),
    )


async def maybe_publish_room_arrival_look(
    bus: Any,
    *,
    channel: str,
    service_name: str,
    service_version: str,
    held_event_ids: list[str],
    look_requested: set[str],
    stream_id: str,
    mark_look_requested: Any,
) -> str | None:
    """Returns arrival_event_id published, or None."""
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    event_id = pick_arrival_event_id(held_event_ids, already_looked=look_requested)
    if not event_id:
        return None
    if not mark_look_requested(event_id):
        return None
    req = build_room_arrival_look_request(arrival_event_id=event_id, stream_id=stream_id)
    env = BaseEnvelope(
        kind="vision.room.look.request.v1",
        source=ServiceRef(name=service_name, version=service_version),
        payload=req.model_dump(mode="json"),
        correlation_id=req.correlation_id,
    )
    await bus.publish(channel, env)
    return event_id