"""The off switch for the laptop camera, as Hub, the laptop and Orion's readers share it.

Juniper turns the camera off with the button on Hub's "Orion's Vision" card. Hub asks the laptop over the bus
(``REQUEST_CHANNEL``), because nothing reaches the laptop inbound. When the laptop says it let the camera go, Hub
stores one ``camera_switch`` row in ``temporal_self_event``: the note to Orion. The same for turning it back on.

The row is read in two places: Orion's now (orion/temporal_self/sources.py) and the camera line of the chat brief
(orion/situational/camera_eyes.py), which then says that it was turned off, not only that no frames arrive. Both name the
button, not a person: Hub has no login, so the route cannot prove who pressed.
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
BUTTON_WORDS = "with Juniper's button in Hub"

REQUEST_CHANNEL = "orion:exec:request:RetinaCameraSwitchService"
REPLY_PREFIX = "orion:retina:camera_switch:reply"
REQUEST_KIND = "retina.camera_switch.request"
RESULT_KIND = "retina.camera_switch.result"


def subject_ref(stream_id: str) -> str:
    return f"{SUBJECT_PREFIX}{stream_id}"


def source_ref(stream_id: str, state: str, at: datetime) -> str:
    return f"{stream_id}:{state}:{at.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%S')}"


def event_id(stream_id: str, state: str, at: datetime) -> str:
    return EVENT_PREFIX + source_ref(stream_id, state, at)


def label(stream_id: str, state: str) -> str:
    camera = CAMERA_WORDS.get(stream_id, f"camera {stream_id}")
    return f"{camera[0].upper()}{camera[1:]} was turned {state} {BUTTON_WORDS}"


def state_of(body: Any) -> Optional[tuple[str, str]]:
    """(stream_id, state) from a stored payload, or None when it is not one of ours."""
    if not isinstance(body, dict):
        return None
    stream_id, state = str(body.get("stream_id") or "").strip(), body.get("state")
    return (stream_id, str(state)) if stream_id and state in STATES else None


def last_switch(conn: Any, stream_id: str) -> Optional[tuple[str, datetime]]:
    """(state, when) of the newest stored note about this camera. None when there is none. A failed read raises.

    Read through Orion's own view of their record, which leaves out the blinded experiment arm. So orion-cortex-exec, which
    builds prompts, needs no right on the table itself."""
    from sqlalchemy import text

    row = conn.execute(text(  # walks idx_temporal_self_event_kind_time
        "SELECT verdict, occurred_at FROM orion_scope.temporal_self_event WHERE source_kind = 'camera_switch' "
        "AND source_table = 'hub' AND subject_ref = :subject ORDER BY occurred_at DESC LIMIT 1"),
        {"subject": subject_ref(stream_id)}).first()
    if row is None or row[0] not in STATES:
        return None
    at = datetime.fromisoformat(row[1]) if isinstance(row[1], str) else row[1]
    return row[0], at if at.tzinfo else at.replace(tzinfo=timezone.utc)
