"""Read-only body voyage for the Inner Sky Body tab.

``GET /api/inner-sky/body-voyage`` proxies durable-runs ``GET /body-voyage``.
Hub never rebuilds the atlas and never names a ledger file. A failed live read
is UNREAD, never an empty body painted as none.
"""
from __future__ import annotations

from typing import Any

import httpx
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from .settings import settings

router = APIRouter(prefix="/api/inner-sky", tags=["inner-sky"])

_NO_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"}
UPSTREAM_PATH = "/body-voyage"
# A cold live atlas rebuild is about 75-120 s, and durable-runs kills it at 200 s.
UPSTREAM_TIMEOUT_SEC = 210.0


def _unread(detail: str) -> dict[str, Any]:
    return {
        "schema_version": "body_voyage.v1",
        "source": "unread",
        "atlas_as_of": None,
        "unread": [{"source": "live_atlas", "detail": detail, "status": "unread"}],
        "frames": [],
    }


@router.get("/body-voyage")
async def body_voyage() -> JSONResponse:
    base = str(getattr(settings, "HUB_CURIOSITY_DURABLE_RUNS_URL", "") or "").strip().rstrip("/")
    if not base:
        return JSONResponse(content=_unread("durable_runs_url_not_configured"), headers=_NO_CACHE)
    try:
        async with httpx.AsyncClient(base_url=base, timeout=UPSTREAM_TIMEOUT_SEC) as client:
            resp = await client.get(UPSTREAM_PATH)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        return JSONResponse(
            content=_unread(f"durable_runs_unavailable: {type(exc).__name__}"),
            headers=_NO_CACHE,
        )
    if resp.status_code >= 400:
        detail = ""
        try:
            body = resp.json()
            detail = str(body.get("detail") or body.get("unread") or "")[:300]
        except (ValueError, AttributeError):
            detail = (resp.text or "")[:300]
        return JSONResponse(
            content=_unread(detail or f"durable_runs_{resp.status_code}"),
            headers=_NO_CACHE,
        )
    try:
        body = resp.json()
    except ValueError:
        return JSONResponse(content=_unread("durable_runs_bad_json"), headers=_NO_CACHE)
    if not isinstance(body, dict):
        return JSONResponse(content=_unread("durable_runs_bad_shape"), headers=_NO_CACHE)
    return JSONResponse(content=body, headers=_NO_CACHE)
