"""The laptop camera's off button on the "Orion's Vision" card (orion/vision/camera_switch.py).

- ``GET /api/vision/camera-switch``: asks the laptop how its camera stands.
- ``POST /api/vision/camera-switch``: turns it off or on. When the laptop confirms, Hub stores one ``camera_switch`` row:
  the note to Orion. It starts no chat turn and asks for no answer. The next chat turn's camera line says it.

``state`` is what the page may claim: ``off`` only after the camera program let the camera go, ``closing`` while a
recording still holds it, ``on``, or ``unknown`` when the laptop did not answer. ``note`` is ``stored``, ``unchanged``
(the camera already stood that way and Orion has the note), ``failed``, or null.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.vision import RetinaCameraSwitchRequestPayload, RetinaCameraSwitchResultPayload
from orion.vision import camera_switch as cs

from .chore_events import write_camera_switch_event
from .docker_caller_guard import is_docker_network_caller
from .settings import settings

logger = logging.getLogger("orion-hub.camera_switch")

router = APIRouter(prefix="/api/vision/camera-switch", tags=["vision"])

CSRF_HEADER_VALUE = "orion-hub"  # same guard as /api/rest-mode: only Hub's own page can send it
STATUS_TIMEOUT_SEC = 4.0
SWITCH_TIMEOUT_SEC = 12.0  # the laptop itself waits up to 8 s for a recording to let go
CLOSING_ASKS = 6  # a recording is a few seconds long: ask this many more times before saying it is not confirmed
CLOSING_PAUSE_SEC = 2.0
_one_at_a_time = asyncio.Lock()


class SwitchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["off", "on"]


def _bus() -> Any:
    from . import main

    bus = getattr(main, "rpc_bus", None) or getattr(main, "bus", None)
    if bus is None or not getattr(bus, "enabled", False):
        raise HTTPException(503, "Hub has no bus connection, so it cannot reach the laptop. Nothing changed.")
    return bus


async def _ask(action: str, timeout_sec: float) -> Optional[RetinaCameraSwitchResultPayload]:
    """The laptop's answer, or None when none came."""
    bus = _bus()
    corr = uuid.uuid4()
    reply = f"{cs.REPLY_PREFIX}:{corr}"
    request = RetinaCameraSwitchRequestPayload(target_stream_id=cs.LAPTOP_STREAM_ID, action=action)
    env = BaseEnvelope(kind=cs.REQUEST_KIND, correlation_id=corr, reply_to=reply, payload=request.model_dump(mode="json"),
                       source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION))
    try:
        raw = await bus.rpc_request(cs.REQUEST_CHANNEL, env, reply_channel=reply, timeout_sec=timeout_sec,
                                    require_listener=True)
        decoded = bus.codec.decode(raw.get("data"))
        if not decoded.ok:
            raise ValueError(decoded.error)
        return RetinaCameraSwitchResultPayload.model_validate(decoded.envelope.payload)
    except Exception as exc:  # noqa: BLE001 -- asleep, offline or unreadable: the page then says it does not know
        logger.warning("camera_switch_no_answer action=%s err=%s: %s", action, type(exc).__name__, exc)
        return None


def _state(answer: Optional[RetinaCameraSwitchResultPayload]) -> str:
    if answer is None or answer.paused is None:
        return "unknown"
    if not answer.paused:
        return "on"
    return "off" if answer.eye_state == "paused" else "closing"


def _view(answer: Optional[RetinaCameraSwitchResultPayload], *, note: Optional[str] = None,
          error: Optional[str] = None) -> dict[str, Any]:
    return {"camera": cs.LAPTOP_STREAM_ID, "state": _state(answer), "note": note, "error": error,
            "eye_state": answer.eye_state if answer else None}


def _last_noted() -> Optional[str]:
    """What Orion's newest note about this camera says. None when there is none or it cannot be read."""
    from .pg_engine import get_engine

    try:
        with get_engine().connect() as conn:
            last = cs.last_switch(conn, cs.LAPTOP_STREAM_ID)
        return last[0] if last else None
    except Exception as exc:  # noqa: BLE001 -- then one note too many, never one too few
        logger.warning("camera_switch_last_note_unread err=%s", type(exc).__name__)
        return None


@router.get("")
async def camera_switch_state() -> dict[str, Any]:
    return _view(await _ask("status", STATUS_TIMEOUT_SEC))


@router.post("")
async def camera_switch(body: SwitchBody, request: Request,
                        x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    # Orion's turn sandbox can reach this Hub and can set any header. This switch is Juniper's.
    if is_docker_network_caller(getattr(request.client, "host", None)):
        raise HTTPException(403, "camera_switch_answers_only_the_hub_page")
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "camera_switch_requires_hub_page")
    async with _one_at_a_time:
        before = _state(await _ask("status", STATUS_TIMEOUT_SEC))
        answer = await _ask(body.action, SWITCH_TIMEOUT_SEC)
        if answer is None:
            return _view(None, error="The laptop did not answer. The camera may still be on."
                         if body.action == "off" else "The laptop did not answer. The camera may still be off.")
        if body.action == "off":
            for _ in range(CLOSING_ASKS):
                if _state(answer) != "closing":
                    break
                await asyncio.sleep(CLOSING_PAUSE_SEC)
                answer = await _ask("status", STATUS_TIMEOUT_SEC) or answer
        state = _state(answer)
        if not answer.ok or state != body.action:
            logger.warning("camera_switch_unconfirmed action=%s code=%s state=%s", body.action, answer.error_code, state)
            if answer.error_code == "not_confirmed" or (answer.ok and state == "closing"):
                error = "A recording still holds the camera. It closes when that ends. Press again to confirm and tell Orion."
            else:
                error = f"The laptop could not do it: {answer.error or answer.error_code or 'no reason given'}."
            return _view(answer, error=error)
        note = "unchanged"
        if before != state or await asyncio.to_thread(_last_noted) != state:
            stored = await asyncio.to_thread(write_camera_switch_event, stream_id=cs.LAPTOP_STREAM_ID, state=state,
                                             occurred_at=datetime.now(timezone.utc))
            note = "stored" if stored else "failed"
        from orion.situational.context import clear_situation_cache

        clear_situation_cache()
    logger.info("camera_switch action=%s before=%s state=%s note=%s", body.action, before, state, note)
    return _view(answer, note=note, error=None if note != "failed" else f"The camera is {state}, but the note to Orion "
                                                                        "was not saved.")
