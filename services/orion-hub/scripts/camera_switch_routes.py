"""The laptop camera's off button on the "Orion's Vision" card (orion/vision/camera_switch.py).

- ``GET /api/vision/camera-switch``: asks the laptop how its camera stands.
- ``POST /api/vision/camera-switch``: turns it off or on. When the laptop confirms, Hub stores one ``camera_switch`` row:
  the note to Orion. It starts no chat turn and asks for no answer. The next chat turn's camera line says it.

``state`` is what the page may claim: ``off`` only after the camera program let the camera go, ``closing`` while a
recording still holds it, ``on``, or ``unknown`` when the laptop did not answer. ``note`` is ``stored``, ``unchanged``
(the camera already stood that way and Orion has the note), ``failed``, or null.

A press whose result or note is still open (no answer came, a recording held the camera, the note did not save) is kept in
``_open_press``. The page asks for the state once a minute, and that read finishes the note when the laptop confirms.
A Hub restart forgets it.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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


@dataclass(frozen=True)
class OpenPress:
    action: str
    at: datetime


_open_press: Optional[OpenPress] = None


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
    request = RetinaCameraSwitchRequestPayload(target_stream_id=cs.LAPTOP_STREAM_ID, action=action,
                                               expires_at=datetime.now(timezone.utc) + timedelta(seconds=timeout_sec))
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
    return "off" if answer.ok and answer.eye_state == "paused" else "closing"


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


async def _store_note(press: OpenPress) -> str:
    """Store the note for a confirmed press. On failure the press stays open, and the next state read tries again."""
    global _open_press
    stored = await asyncio.to_thread(write_camera_switch_event, stream_id=cs.LAPTOP_STREAM_ID, state=press.action,
                                     occurred_at=press.at)
    _open_press = None if stored else press
    if stored:
        from orion.situational.context import clear_situation_cache

        clear_situation_cache()
    return "stored" if stored else "failed"


def _note_error(state: str, note: Optional[str]) -> Optional[str]:
    return (f"The camera is {state}, but the note to Orion was not saved. Hub tries again every minute while this page "
            "is open.") if note == "failed" else None


@router.get("")
async def camera_switch_state() -> dict[str, Any]:
    global _open_press
    answer = await _ask("status", STATUS_TIMEOUT_SEC)
    state, note = _state(answer), None
    if _open_press and not _one_at_a_time.locked():
        async with _one_at_a_time:
            press = _open_press
            if press and state == press.action:
                note = await _store_note(press)
            elif press and state in cs.STATES and datetime.now(timezone.utc) - press.at > timedelta(seconds=2 * SWITCH_TIMEOUT_SEC):
                _open_press = None  # the laptop never took it, and by now it would refuse it
    return _view(answer, note=note, error=_note_error(state, note))


@router.post("")
async def camera_switch(body: SwitchBody, request: Request,
                        x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    global _open_press
    # Orion's turn sandbox can reach this Hub and can set any header. This switch is Juniper's.
    if is_docker_network_caller(getattr(request.client, "host", None)):
        raise HTTPException(403, "camera_switch_answers_only_the_hub_page")
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "camera_switch_requires_hub_page")
    async with _one_at_a_time:
        press = OpenPress(body.action, datetime.now(timezone.utc))
        answer = await _ask(body.action, SWITCH_TIMEOUT_SEC)
        if answer is None:
            _open_press = press
            return _view(None, error=f"The laptop did not answer. The camera may still be {'on' if body.action == 'off' else 'off'}.")
        changed = answer.was_paused is None or answer.was_paused != (body.action == "off")
        if answer.error_code == "not_confirmed":
            for _ in range(CLOSING_ASKS):
                await asyncio.sleep(CLOSING_PAUSE_SEC)
                answer = await _ask("status", STATUS_TIMEOUT_SEC) or answer
                if _state(answer) != "closing":
                    break
        state = _state(answer)
        if state != body.action:
            logger.warning("camera_switch_unconfirmed action=%s code=%s state=%s", body.action, answer.error_code, state)
            if state == "closing":
                _open_press = press
                return _view(answer, error="A recording still holds the camera. It closes when that ends, and Orion gets "
                                           "the note then.")
            _open_press = None
            return _view(answer, error=f"The laptop did not do it: {answer.error or answer.error_code or 'no reason given'}.")
        _open_press = None
        note = "unchanged"
        if changed or await asyncio.to_thread(_last_noted) != state:
            note = await _store_note(press)
    logger.info("camera_switch action=%s changed=%s state=%s note=%s", body.action, changed, state, note)
    return _view(answer, note=note, error=_note_error(state, note))
