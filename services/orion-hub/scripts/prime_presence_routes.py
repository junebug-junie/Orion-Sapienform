"""Prime's OFF switch, which Juniper holds (issue #5156, docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md section 1).

- ``GET /api/prime-presence/state``: is Prime present, how active, and what the switch says.
- ``POST /api/prime-presence/switch``: turn Prime off or on. Hub writes only the switch; Prime reads it within a tick (15 s).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.schemas.presence import (PRIME_PRESENCE_KEY, PRIME_PRESENCE_SWITCH_KEY, PrimePresenceSwitchV1, parse_presence,
                                    presence_now, switched_off)
from scripts.dev_universe_routes import client_allowed
from scripts.rest_mode_routes import CSRF_HEADER_VALUE, _redis

logger = logging.getLogger("orion-hub.prime_presence")

router = APIRouter(prefix="/api/prime-presence", tags=["prime-presence"])


class SwitchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    off: bool
    why: str | None = Field(default=None, max_length=300)  # optional; Orion reads it in prime_presence_event


def _client(request: Request) -> str:
    """A container or the LAN can reach Hub's port: only the tailnet and this host may read or write the switch."""
    client = request.client.host if request.client else None
    if not client_allowed(client):
        raise HTTPException(403, "prime_presence_tailnet_only")
    return str(client)


async def _view(redis: Any) -> dict[str, Any]:
    state = parse_presence(await redis.get(PRIME_PRESENCE_KEY))
    raw = await redis.get(PRIME_PRESENCE_SWITCH_KEY)
    switch = PrimePresenceSwitchV1.model_validate_json(raw) if raw else None
    presence, activation, why = presence_now(state, datetime.now(timezone.utc))
    return {"presence": presence, "activation": activation, "reason": why,
            "since": state.since.isoformat() if state else None, "as_of": state.as_of.isoformat() if state else None,
            "switched_off": switched_off(switch, state), "switched_at": switch.at.isoformat() if switch else None,
            "switched_by": switch.by if switch else None, "switched_why": switch.why if switch else None}


@router.get("/state")
async def prime_presence_state(request: Request) -> dict[str, Any]:
    _client(request)  # it shows the typed reason
    try:
        return await _view(_redis())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"prime_presence_unreadable:{type(exc).__name__}") from exc


@router.post("/switch")
async def prime_presence_switch(body: SwitchBody, request: Request,
                                x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "prime_presence_requires_hub_page")
    client = _client(request)
    try:
        redis = _redis()
        await redis.set(PRIME_PRESENCE_SWITCH_KEY,
                        PrimePresenceSwitchV1(off=body.off, at=datetime.now(timezone.utc), by=f"hub_page {client}"[:40],
                                              why=(body.why or "").strip() or None).model_dump_json())
    except HTTPException:
        raise
    except Exception as exc:  # a timeout can come after the write, so this does not say "not saved"
        raise HTTPException(503, f"prime_presence_write_unconfirmed:{type(exc).__name__}") from exc
    logger.info("prime_presence_switch off=%s client=%s", body.off, client)
    try:
        return await _view(redis)
    except Exception as exc:
        raise HTTPException(503, f"prime_presence_saved_but_not_read_back:{type(exc).__name__}") from exc
