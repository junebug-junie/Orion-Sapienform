"""Hub switch for automatic Claude keep-up on session code reviews.

``GET  /api/review-keepup``  ``{enabled: bool}``. No row means on. Keep-up cron reads this.
``POST /api/review-keepup``  ``{enabled: bool}``. Only Hub's own page. Turns keep-up off or back on.

Keep-up itself: ``scripts/orion_review_keepup.py``. Off stops new runs. A run already going finishes.
The env kill switch ``ORION_REVIEW_KEEPUP=0`` still wins.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from .docker_caller_guard import is_docker_network_caller

logger = logging.getLogger("orion-hub.review_keepup")

router = APIRouter(prefix="/api/review-keepup", tags=["review-keepup"])

CSRF_HEADER_VALUE = "orion-hub"  # same guard as /api/rest-mode: only Hub's own page can send it

READ_SQL = "SELECT enabled FROM orion_review_keepup_switch WHERE singleton = true"
WRITE_SQL = (
    "INSERT INTO orion_review_keepup_switch (singleton, enabled, updated_at) "
    "VALUES (true, $1, now()) "
    "ON CONFLICT (singleton) DO UPDATE SET enabled = EXCLUDED.enabled, updated_at = now()"
)


class SwitchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


def _pool(request: Request) -> Any:
    pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="postgres_pool_unavailable")
    return pool


def _only_her_page(request: Request, x_requested_with: str | None) -> None:
    if is_docker_network_caller(getattr(request.client, "host", None)):
        raise HTTPException(403, "review_keepup_answers_only_the_hub_page")
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "review_keepup_requires_hub_page")


async def read_enabled(pool: Any) -> bool:
    """True when keep-up may start runs. No row means on."""
    row = await pool.fetchrow(READ_SQL)
    if row is None:
        return True
    return bool(row["enabled"])


async def write_enabled(pool: Any, enabled: bool) -> bool:
    await pool.execute(WRITE_SQL, enabled)
    return enabled


@router.get("")
async def get_keepup(request: Request) -> dict[str, bool]:
    try:
        enabled = await read_enabled(_pool(request))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 -- a missing table or a down pool is "cannot say"
        logger.warning("review_keepup_unread err=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="review_keepup_unreadable") from exc
    return {"enabled": enabled}


@router.post("")
async def post_keepup(request: Request, body: SwitchBody,
                      x_requested_with: str | None = Header(default=None)) -> dict[str, bool]:
    _only_her_page(request, x_requested_with)
    try:
        enabled = await write_enabled(_pool(request), body.enabled)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("review_keepup_unwritten err=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="review_keepup_unwritable") from exc
    return {"enabled": enabled}
