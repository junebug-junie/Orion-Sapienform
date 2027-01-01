"""`dig belief change` and `dig belief why` (orion/dig/belief.py) talk to Hub here. Only from a turn of Orion's that runs now.

Hub never writes to Orion's graph and never judges the new words: it reads the old ones before Orion writes, and keeps the change after.
With WAY_ROUND_CHANGES_ENABLED off there is no desk, and each call says so.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from scripts.mind_changes import ByCommand, MindChangeDesk
from scripts.wonder_routes import _require_live_orion_turn

logger = logging.getLogger("orion-hub.mind_changes")

router = APIRouter(prefix="/api/mind-change", tags=["mind-change"])
OFF = "keeping changes of mind is switched off"


class _Asked(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn_id: str
    target: str = Field(min_length=1, max_length=500)
    reason: Optional[str] = Field(default=None, max_length=4000)


def _desk(request: Request, turn_id: str) -> MindChangeDesk:
    desk = getattr(request.app.state, "mind_change_desk", None)
    if desk is None:
        raise HTTPException(409, OFF)
    _require_live_orion_turn(request, turn_id)
    return desk


def _unready(exc: Exception) -> HTTPException:
    logger.warning("mind_change_command_failed err=%s: %s", type(exc).__name__, str(exc)[:200])
    return HTTPException(503, "Hub could not read the graph or its own tables just now")


@router.post("/begin")
async def begin(asked: _Asked, request: Request) -> dict[str, Any]:
    desk = _desk(request, asked.turn_id)
    try:
        node = await desk.begin(asked.target)
    except Exception as exc:  # noqa: BLE001
        raise _unready(exc) from exc
    if node is None:
        raise HTTPException(404, f"nothing in your graph has the id {asked.target}")
    return {"ok": True, **node, "run_id": desk.turns.run_of(asked.turn_id)}


@router.post("/done")
async def done(asked: _Asked, request: Request) -> dict[str, Any]:
    desk = _desk(request, asked.turn_id)
    try:
        change = await desk.done(ByCommand(asked.target, asked.turn_id, (asked.reason or "").strip() or None))
    except Exception as exc:  # noqa: BLE001
        raise _unready(exc) from exc
    return {"ok": True, "change_id": change["change_id"] if change else None}


@router.post("/why")
async def why(asked: _Asked, request: Request) -> dict[str, Any]:
    desk = _desk(request, asked.turn_id)
    if not (asked.reason or "").strip():
        raise HTTPException(422, "a reason has to say something")
    try:
        change_id = await desk.add_reason(asked.target, asked.reason.strip(), asked.turn_id)
    except Exception as exc:  # noqa: BLE001
        raise _unready(exc) from exc
    if change_id is None:
        raise HTTPException(404, f"no change of mind is kept for {asked.target}")
    return {"ok": True, "change_id": change_id}
