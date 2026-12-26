"""Read-only Hub routes for the daily work-in-play page.

GET /api/arcs returns the newest orion_dev_arc_roundup row.
GET /api/arcs/{day} returns that Denver day.

Worktrees and session titles are private, so these routes use the same
loopback/Tailscale check as GET /api/dev-universe/sessions.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.settings import settings
from orion.dev_arcs.group import denver_today
from orion.dev_arcs.store import DAY_SQL, NEWEST_SQL
from scripts.dev_universe_routes import client_allowed

logger = logging.getLogger("orion-hub.arcs")

router = APIRouter(tags=["arcs"])

DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FORBIDDEN = {"error": "work in play is shown to loopback and tailnet clients only"}
UNAVAILABLE = "orion_dev_arc_roundup_unavailable"
NO_PAGE = "no_page_yet"

try:
    from asyncpg.exceptions import UndefinedTableError as _UndefinedTableError
except ImportError:  # pragma: no cover
    _UndefinedTableError = None  # type: ignore[misc, assignment]


def _day_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    text = str(value).strip()
    return text[:10] if text else None


def _iso(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()
    return str(value)


def _jsonish(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _write_enabled() -> bool:
    return bool(settings.HUB_ARCS_ROUNDUP_ENABLED)


def _empty(*, notes: list[str], day: Optional[str] = None) -> dict[str, Any]:
    return {
        "ok": True,
        "day": day,
        "written_at": None,
        "stale": False,
        "payload": None,
        "sources": None,
        "notes": notes,
        "write_enabled": _write_enabled(),
    }


def _is_missing_table(exc: BaseException) -> bool:
    if _UndefinedTableError is not None and isinstance(exc, _UndefinedTableError):
        return True
    text = str(exc).lower()
    return "undefined table" in text or (
        "orion_dev_arc_roundup" in text and "does not exist" in text
    )


def _deny(request: Request) -> Optional[JSONResponse]:
    host = request.client.host if request.client else None
    if not client_allowed(host):
        return JSONResponse(FORBIDDEN, status_code=403)
    return None


def _row_body(row: Any) -> dict[str, Any]:
    day = _day_str(row["day_id"])
    return {
        "ok": True,
        "day": day,
        "written_at": _iso(row["written_at"]),
        "stale": day != denver_today(),
        "payload": _jsonish(row["payload"]),
        "sources": _jsonish(row["sources"]),
        "notes": [],
        "write_enabled": _write_enabled(),
    }


async def _load(request: Request, day: Optional[str]) -> dict[str, Any] | JSONResponse:
    pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        return _empty(notes=[UNAVAILABLE], day=day)
    try:
        async with pool.acquire() as conn:
            if day is None:
                row = await conn.fetchrow(NEWEST_SQL)
            else:
                row = await conn.fetchrow(DAY_SQL, date.fromisoformat(day))
    except Exception as exc:  # noqa: BLE001
        if _is_missing_table(exc):
            logger.warning("arcs_table_missing error=%s", exc)
            return _empty(notes=[UNAVAILABLE], day=day)
        logger.warning("arcs_read_failed error=%s", exc)
        return JSONResponse({"error": "arcs_unavailable"}, status_code=503)
    if not row:
        return _empty(notes=[NO_PAGE], day=day)
    return _row_body(row)


@router.get("/api/arcs")
async def get_arcs(request: Request):
    denied = _deny(request)
    if denied is not None:
        return denied
    return await _load(request, day=None)


@router.get("/api/arcs/{day}")
async def get_arcs_day(request: Request, day: str):
    denied = _deny(request)
    if denied is not None:
        return denied
    if not DAY_RE.match(day):
        return JSONResponse({"error": "day must be YYYY-MM-DD"}, status_code=400)
    try:
        date.fromisoformat(day)
    except ValueError:
        return JSONResponse({"error": "day must be YYYY-MM-DD"}, status_code=400)
    return await _load(request, day=day)
