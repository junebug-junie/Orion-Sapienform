"""The laptop camera's off button on the "Orion's Vision" card (orion/vision/camera_switch.py).

- ``GET /api/vision/camera-switch``: asks the laptop how its camera stands.
- ``POST /api/vision/camera-switch``: turns it off or on. When the laptop confirms, Hub stores one ``camera_switch`` row:
  the note to Orion. It starts no chat turn and asks for no answer. The next chat turn's camera line says it.

``state`` is what the page may claim: ``off`` only after the camera program let the camera go, ``closing`` while a
recording still holds it, ``on``, or ``unknown`` when the laptop did not answer. ``note`` is ``stored``, ``unchanged``
(the camera already stood that way and Orion has the note), ``failed``, or null.

Each press is preceded by a status question, so a laptop that is away is never sent one. A press whose result or note is
still open (its answer was lost, a recording held the camera, the note did not save) is kept in ``_open``. The page asks for
the state once a minute, and that read finishes the note. Every answer lists the presses the laptop carried out
(``taken``), so Hub never guesses from the camera's state which press caused it. A Hub restart forgets open presses.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, replace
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
    id: str  # the request's correlation id: the laptop lists it under ``taken``
    action: str
    at: datetime
    closing: bool = False  # a recording still held the camera
    due: bool = False  # confirmed: only its note is still missing


OPEN_KEPT = 8
_open: list[OpenPress] = []


class SwitchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["off", "on"]


def _bus() -> Any:
    from . import main

    bus = getattr(main, "rpc_bus", None) or getattr(main, "bus", None)
    if bus is None or not getattr(bus, "enabled", False):
        raise HTTPException(503, "Hub has no bus connection, so it cannot reach the laptop. Nothing changed.")
    return bus


async def _ask(action: str, timeout_sec: float, *, press_id: Optional[uuid.UUID] = None,
               clock_ahead: timedelta = timedelta(0)) -> Optional[RetinaCameraSwitchResultPayload]:
    """The laptop's answer, or None when none came. ``clock_ahead``: how far the laptop's clock is ahead of Hub's."""
    bus = _bus()
    corr = press_id or uuid.uuid4()
    reply = f"{cs.REPLY_PREFIX}:{corr}"
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=timeout_sec) + clock_ahead
    request = RetinaCameraSwitchRequestPayload(target_stream_id=cs.LAPTOP_STREAM_ID, action=action, expires_at=expires_at)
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
    # "paused" is proof on its own: the laptop leaves it before its camera can open. A refused press changes nothing.
    return "off" if answer.eye_state == "paused" and answer.error_code != "not_confirmed" else "closing"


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


async def _store_note(press: OpenPress) -> bool:
    stored = await asyncio.to_thread(write_camera_switch_event, stream_id=cs.LAPTOP_STREAM_ID, state=press.action,
                                     occurred_at=press.at)
    if stored:
        from orion.situational.context import clear_situation_cache

        clear_situation_cache()
    return bool(stored)


async def _settle(answer: Optional[RetinaCameraSwitchResultPayload]) -> dict[str, str]:
    """Finish what this answer can finish, oldest press first. Returns press id -> note. Call it under the lock."""
    state, notes, still_open = _state(answer), {}, []
    for press in _open:
        if not press.due:
            if answer is None:
                still_open.append(press)
                continue
            changed = answer.taken.get(press.id)
            if changed is None:
                # Not carried out. It still can be until it expires; after that the laptop refuses it.
                if datetime.now(timezone.utc) - press.at <= timedelta(seconds=2 * SWITCH_TIMEOUT_SEC):
                    still_open.append(press)
                continue
            if state == "closing" and press.action == "off":
                still_open.append(replace(press, closing=True))
                continue
            if press.closing and state != press.action:
                continue  # turned on again before the camera ever closed
            if not changed and (state != press.action or await asyncio.to_thread(_last_noted) == press.action):
                notes[press.id] = "unchanged"
                continue
        if await _store_note(press):
            notes[press.id] = "stored"
        else:
            notes[press.id] = "failed"
            still_open.append(replace(press, due=True))
    _open[:] = still_open[-OPEN_KEPT:]
    return notes


def _summary(notes: dict[str, str]) -> Optional[str]:
    return next((word for word in ("failed", "stored", "unchanged") if word in notes.values()), None)


def _note_error(state: str, note: Optional[str]) -> Optional[str]:
    if note != "failed":
        return None
    camera = f"The camera is {state}, but a" if state in cs.STATES else "A"
    return f"{camera} note to Orion was not saved. Hub tries again every minute while this page is open."


@router.get("")
async def camera_switch_state() -> dict[str, Any]:
    answer = await _ask("status", STATUS_TIMEOUT_SEC)
    note = None
    if _open and not _one_at_a_time.locked():
        async with _one_at_a_time:
            note = _summary(await _settle(answer))
    return _view(answer, note=note, error=_note_error(_state(answer), note))


@router.post("")
async def camera_switch(body: SwitchBody, request: Request,
                        x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    # Orion's turn sandbox can reach this Hub and can set any header. This switch is Juniper's.
    if is_docker_network_caller(getattr(request.client, "host", None)):
        raise HTTPException(403, "camera_switch_answers_only_the_hub_page")
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "camera_switch_requires_hub_page")
    no_answer = f"The laptop did not answer. The camera may still be {'on' if body.action == 'off' else 'off'}."
    async with _one_at_a_time:
        awake = await _ask("status", STATUS_TIMEOUT_SEC)
        if awake is None:
            return _view(None, error=no_answer)  # nothing was sent, so nothing can happen later
        press_id, now = uuid.uuid4(), datetime.now(timezone.utc)
        press = OpenPress(str(press_id), body.action, now)
        _open.append(press)
        answer = await _ask(body.action, SWITCH_TIMEOUT_SEC, press_id=press_id, clock_ahead=awake.laptop_time - now)
        if answer is None:
            return _view(None, error=no_answer)
        if press.id not in answer.taken:
            _open.remove(press)
            logger.warning("camera_switch_refused action=%s code=%s", body.action, answer.error_code)
            return _view(answer, error=f"The laptop did not do it: {answer.error or answer.error_code or 'no reason given'}.")
        for _ in range(CLOSING_ASKS if answer.error_code == "not_confirmed" else 0):
            await asyncio.sleep(CLOSING_PAUSE_SEC)
            answer = await _ask("status", STATUS_TIMEOUT_SEC) or answer
            if _state(answer) != "closing":
                break
        state, notes = _state(answer), await _settle(answer)
        note = "failed" if "failed" in notes.values() else notes.get(press.id)
        logger.info("camera_switch action=%s state=%s note=%s", body.action, state, note)
        if state == "closing":
            return _view(answer, note=note, error="A recording still holds the camera. It closes when that ends, and "
                                                  "Orion gets the note then.")
        if state != body.action:
            return _view(answer, note=note, error=f"The laptop took it, but the camera is {state} again.")
    return _view(answer, note=note, error=_note_error(state, note))
