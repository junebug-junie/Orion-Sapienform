from __future__ import annotations

import uuid

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.vision import VisionFramePointerPayload


def make_frame_pointer_envelope(
    payload: VisionFramePointerPayload,
    *,
    service_name: str,
    service_version: str,
    correlation_id: str | None = None,
) -> BaseEnvelope:
    return BaseEnvelope(
        kind="vision.frame.pointer",
        source=ServiceRef(name=service_name, version=service_version),
        correlation_id=uuid.UUID(correlation_id) if correlation_id else uuid.uuid4(),
        payload=frame_pointer_dict(payload),
    )


# Added for the body car stream (Phase 3). Left out when unset, so every other
# stream's pointer stays byte-identical and consumers pinned to the older
# VisionFramePointerPayload (extra="forbid") keep accepting it.
_OPTIONAL_NEW_FIELDS = ("selection", "action_id")


def frame_pointer_dict(payload: VisionFramePointerPayload) -> dict:
    d = payload.model_dump(mode="json")
    for key in _OPTIONAL_NEW_FIELDS:
        if d.get(key) is None:
            d.pop(key, None)
    return d
