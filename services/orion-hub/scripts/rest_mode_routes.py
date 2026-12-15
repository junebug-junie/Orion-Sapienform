"""Rest mode switch (Operator Tools, docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md).

- ``GET /api/rest-mode/state``: each host's status and the last changes.
- ``POST /api/rest-mode/mark``: mark a host as resting, or as waking.

Patch 1 writes the record only. It powers nothing off or on, and the reply says so (``power_control: false``).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from orion.rest_mode.state import RESTABLE_HOSTS, request_wake, resting_hosts, set_status
from orion.rest_mode.store import RestReader, parse, update
from orion.schemas.rest_mode import REST_MODE_REDIS_KEY, RestableHost, RestModeStateV1

logger = logging.getLogger("orion-hub.rest_mode")

router = APIRouter(prefix="/api/rest-mode", tags=["rest-mode"])

CSRF_HEADER_VALUE = "orion-hub"  # same guard as /api/gpu-pool/control: only Hub's own page can send it


_rest = RestReader()


async def hosts_at_rest() -> frozenset[str]:
    """Hosts whose silence is planned, for Hub's other panels. Empty when the record cannot be read."""
    return await _rest.refresh(_redis)


class MarkBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: RestableHost
    action: Literal["rest", "wake"]


def _redis() -> Any:
    from . import main

    bus = getattr(main, "rpc_bus", None) or getattr(main, "bus", None)
    if bus is None or not getattr(bus, "enabled", False):
        raise HTTPException(503, "bus_unavailable")
    return bus.redis


def _view(state: RestModeStateV1) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    excused = resting_hosts(state, now)
    hosts = []
    for name in RESTABLE_HOSTS:
        entry = state.hosts.get(name)
        hosts.append({
            "host": name, "status": entry.status if entry else "awake", "alarms_held": name in excused,
            "since": entry.since.isoformat() if entry else None, "by": entry.by if entry else None,
            "reason": entry.reason if entry else "", "heartbeats_stopped": bool(entry and entry.quiet_at),
        })
    changes = [t.model_dump(mode="json") for t in reversed(state.transitions[-10:])]
    return {"hosts": hosts, "changes": changes, "power_control": False}


@router.get("/state")
async def rest_mode_state() -> dict[str, Any]:
    try:
        return _view(parse(await _redis().get(REST_MODE_REDIS_KEY)))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"rest_mode_unreadable:{type(exc).__name__}") from exc


@router.post("/mark")
async def rest_mode_mark(body: MarkBody, request: Request,
                         x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "rest_mode_requires_hub_page")
    now = datetime.now(timezone.utc)

    def change(state: RestModeStateV1) -> RestModeStateV1:
        if body.action == "rest":
            return set_status(state, body.host, "resting", now=now, by="juniper")
        return request_wake(state, body.host, now=now, by="juniper")

    try:
        state = await update(_redis(), change)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"rest_mode_not_written:{type(exc).__name__}") from exc
    logger.info("rest_mode_mark host=%s action=%s", body.host, body.action)
    return _view(state)
