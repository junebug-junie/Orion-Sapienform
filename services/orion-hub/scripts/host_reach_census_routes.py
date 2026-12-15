"""Host-reach census panel (safe-sandbox D3).

- ``GET /host-reach``: standalone page (also embedded as a Hub tab).
- ``GET /api/host-reach/census``: latest census from Postgres + panel status.

Panel turns red when:
  - the last good run is older than two hours (stale; a missing run is never calm),
  - the newest run is ``census_failed``,
  - any row in the latest good run has ``drift`` (live host reach without a decided
    registry entry — including a hand-started ``--privileged`` container).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

logger = logging.getLogger("orion-hub.host_reach")

router = APIRouter(prefix="/api/host-reach", tags=["host-reach"])
page_router = APIRouter(tags=["host-reach"])

_NO_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"}
STALE_AFTER = timedelta(hours=2)
_ENGINE = None
_TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "host_reach.html"


def _engine():
    """Read-only SQLAlchemy engine (same pattern as sentience_program_routes)."""
    global _ENGINE
    if _ENGINE is None:
        from sqlalchemy import create_engine

        uri = (
            os.getenv("POSTGRES_URI")
            or os.getenv("DATABASE_URL")
            or os.getenv("HUB_POSTGRES_URI")
        )
        if not uri:
            return None
        _ENGINE = create_engine(
            uri,
            pool_pre_ping=True,
            isolation_level="AUTOCOMMIT",
            connect_args={"options": "-c default_transaction_read_only=on"},
        )
    return _ENGINE


def _parse_ts(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def build_panel(
    rows: list[dict[str, Any]],
    *,
    now: Optional[datetime] = None,
    stale_after: timedelta = STALE_AFTER,
    db_error: str = "",
) -> dict[str, Any]:
    """Pure panel verdict from census rows (testable with a fake privileged container)."""
    now = now or datetime.now(timezone.utc)
    if db_error:
        return {
            "panel": "red",
            "stale": True,
            "reason": "db_unavailable",
            "db_error": db_error,
            "last_good_run_at": None,
            "last_run_at": None,
            "last_run_status": None,
            "age_sec": None,
            "error": db_error,
            "rows": [],
            "drift_count": 0,
            "missing_count": 0,
            "unreviewed_count": 0,
            "decided_count": 0,
            "reaching_count": 0,
        }
    if not rows:
        return {
            "panel": "red",
            "stale": True,
            "reason": "no_census",
            "db_error": "",
            "last_good_run_at": None,
            "last_run_at": None,
            "last_run_status": None,
            "age_sec": None,
            "error": "no census rows yet",
            "rows": [],
            "drift_count": 0,
            "missing_count": 0,
            "unreviewed_count": 0,
            "decided_count": 0,
            "reaching_count": 0,
        }

    by_run: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rid = str(row.get("run_id") or "")
        by_run.setdefault(rid, []).append(row)

    def run_at_of(group: list[dict[str, Any]]) -> datetime:
        stamps = [_parse_ts(r.get("run_at")) for r in group]
        stamps = [s for s in stamps if s is not None]
        return max(stamps) if stamps else datetime.fromtimestamp(0, tz=timezone.utc)

    ordered = sorted(by_run.items(), key=lambda kv: run_at_of(kv[1]), reverse=True)
    latest_id, latest_rows = ordered[0]
    latest_status = str(latest_rows[0].get("status") or "")
    latest_at = run_at_of(latest_rows)
    latest_error = ""
    for r in latest_rows:
        if r.get("status") == "census_failed":
            latest_status = "census_failed"
            latest_error = str(r.get("error") or "census_failed")
            break

    good_rows: list[dict[str, Any]] = []
    good_at: Optional[datetime] = None
    for _rid, group in ordered:
        if any(str(r.get("status")) == "census_failed" for r in group):
            continue
        if any(str(r.get("status")) == "ok" for r in group):
            good_rows = group
            good_at = run_at_of(group)
            break

    reaching = [
        {
            "container": str(r.get("container") or ""),
            "service": str(r.get("service") or ""),
            "compose_key": str(r.get("compose_key") or ""),
            "reason": str(r.get("reason") or ""),
            "registry_status": str(r.get("registry_status") or ""),
            "matched_registry_reason": str(r.get("matched_registry_reason") or ""),
            "drift": bool(r.get("drift")),
        }
        for r in (good_rows or latest_rows)
        if str(r.get("container") or "") and str(r.get("status") or "") == "ok"
    ]
    # missing first (new / hand-started), then unreviewed backlog, then decided.
    _status_rank = {"missing": 0, "unreviewed": 1, "decided": 2}
    reaching.sort(
        key=lambda r: (
            _status_rank.get(str(r.get("registry_status") or ""), 0),
            str(r.get("container") or ""),
        )
    )
    drift_count = sum(1 for r in reaching if r["drift"])
    missing_count = sum(1 for r in reaching if r["registry_status"] == "missing")
    unreviewed_count = sum(1 for r in reaching if r["registry_status"] == "unreviewed")
    decided_count = sum(1 for r in reaching if r["registry_status"] == "decided")
    age_sec = None
    stale = True
    if good_at is not None:
        age_sec = max(0, int((now - good_at).total_seconds()))
        stale = (now - good_at) > stale_after

    panel = "ok"
    reason = "all_clear"
    if latest_status == "census_failed":
        panel = "red"
        reason = "census_failed"
    elif stale:
        panel = "red"
        reason = "stale"
    elif missing_count:
        # New holes / hand-started privileged: highest-signal red reason.
        panel = "red"
        reason = "missing"
    elif drift_count:
        # Spec: without a decided entry is drift — unreviewed backlog stays red
        # until Juniper decides or compose is fixed; counts split so it is readable.
        panel = "red"
        reason = "unreviewed" if unreviewed_count and not missing_count else "drift"

    return {
        "panel": panel,
        "stale": stale,
        "reason": reason,
        "db_error": "",
        "last_good_run_at": good_at.isoformat() if good_at else None,
        "last_run_at": latest_at.isoformat(),
        "last_run_status": latest_status,
        "last_run_id": latest_id,
        "age_sec": age_sec,
        "error": latest_error,
        "rows": reaching,
        "drift_count": drift_count,
        "missing_count": missing_count,
        "unreviewed_count": unreviewed_count,
        "decided_count": decided_count,
        "reaching_count": len(reaching),
    }


def _fetch_recent_rows(limit_rows: int = 500) -> tuple[list[dict[str, Any]], str]:
    engine = _engine()
    if engine is None:
        return [], "no POSTGRES_URI/DATABASE_URL configured"
    try:
        from sqlalchemy import text

        with engine.connect() as conn:
            result = conn.execute(text(
                """
                SELECT row_id, run_id, run_at, status, error, container, service,
                       compose_key, reason, registry_status, matched_registry_reason, drift
                FROM orion_host_reach_census
                WHERE run_at >= (
                    SELECT COALESCE(max(run_at) - interval '12 hours', '-infinity'::timestamptz)
                    FROM orion_host_reach_census
                )
                ORDER BY run_at DESC, container
                LIMIT :n
                """
            ), {"n": limit_rows})
            cols = list(result.keys())
            return [dict(zip(cols, row)) for row in result.fetchall()], ""
    except Exception as exc:  # noqa: BLE001 -- panel must degrade loudly
        logger.warning("host_reach_census_db_unavailable err=%s", exc)
        return [], f"{type(exc).__name__}: {exc}"


@router.get("/census")
def host_reach_census() -> JSONResponse:
    rows, db_error = _fetch_recent_rows()
    payload = build_panel(rows, db_error=db_error)
    return JSONResponse(payload, headers=_NO_CACHE)


@page_router.get("/host-reach", response_class=HTMLResponse)
def host_reach_page() -> HTMLResponse:
    if not _TEMPLATE.is_file():
        raise HTTPException(500, "host_reach.html missing")
    return HTMLResponse(_TEMPLATE.read_text(encoding="utf-8"), headers=_NO_CACHE)
