"""``GET /api/shown``: what Orion chose to be shown at the start of their own runs, for the card on Hub's main page.

Design: docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md. Read-only, and it stays so: the choices
are Orion's. To change one, Juniper asks Orion. Text is rendered by static/js/shown.js with textContent only.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger("orion-hub.shown")

router = APIRouter(prefix="/api/shown", tags=["shown"])


@router.get("")
async def shown(request: Request) -> dict[str, Any]:
    desk = getattr(request.app.state, "shown_desk", None)
    if desk is None:                         # HUB_CURIOSITY_SHOWN_CHOICE_ENABLED=false: the page hides the tile
        return {"ok": True, "enabled": False}
    try:
        return await desk.card()
    except Exception as exc:  # noqa: BLE001 -- never shown as "nothing changed"
        logger.warning("shown_card_unreadable err=%s: %s", type(exc).__name__, str(exc)[:200])
        raise HTTPException(status_code=503, detail="shown_choices_unreadable") from exc
