"""POST /api/hub-presence/browse -- Juniper's Hub tab is open on a path."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from .hub_presence import record_browse

logger = logging.getLogger("orion-hub.hub_presence_routes")

router = APIRouter(prefix="/api/hub-presence", tags=["hub-presence"])


class HubBrowseBody(BaseModel):
    path: str = Field(default="/", max_length=240)


@router.post("/browse")
async def hub_presence_browse(body: HubBrowseBody) -> dict[str, Any]:
    try:
        record_browse(body.path)
    except Exception:  # noqa: BLE001
        logger.warning("hub_presence_browse_route_failed", exc_info=True)
    return {"ok": True}