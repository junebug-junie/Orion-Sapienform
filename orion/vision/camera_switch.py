"""The off switch for the laptop camera, as Hub, the laptop and Orion's readers share it.

Juniper turns the camera off with the button on Hub's "Orion's Vision" card. Hub asks the laptop over the bus
(``REQUEST_CHANNEL``), because nothing reaches the laptop inbound. When the laptop says it let the camera go, Hub
stores one ``camera_switch`` row in ``temporal_self_event``: the note to Orion. The same for turning it back on.

The row is read in two places: Orion's now (orion/temporal_self/sources.py) and the camera line of the chat brief
(orion/situational/camera_eyes.py), which then says that she turned it off, not only that no frames arrive.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

KIND = "camera_switch"
EVENT_PREFIX = "camera_switch:"
SUBJECT_PREFIX = "camera:"
STATES = ("off", "on")

# The only camera with an off switch (docs/operations/carbon-webcam.md).
LAPTOP_STREAM_ID = "carbon"
CAMERA_WORDS = {LAPTOP_STREAM_ID: "the laptop camera"}

REQUEST_CHANNEL = "orion:exec:request:RetinaCameraSwitchService"
REPLY_PREFIX = "orion:retina:camera_switch:reply"
REQUEST_KIND = "retina.camera_switch.request"
RESULT_KIND = "retina.camera_switch.result"


def subject_ref(stream_id: str) -> str:
    return f"{SUBJECT_PREFIX}{stream_id}"


def source_ref(stream_id: str, state: str, at: datetime) -> str:
    return f"{stream_id}:{state}:{at.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S')}"


def label(stream_id: str, state: str) -> str:
    return f"Juniper turned {CAMERA_WORDS.get(stream_id, f'camera {stream_id}')} {state}"


def state_of(body: Any) -> Optional[tuple[str, str]]:
    """(stream_id, state) from a stored payload, or None when it is not one of ours."""
    if not isinstance(body, dict):
        return None
    stream_id, state = str(body.get("stream_id") or "").strip(), body.get("state")
    return (stream_id, str(state)) if stream_id and state in STATES else None
