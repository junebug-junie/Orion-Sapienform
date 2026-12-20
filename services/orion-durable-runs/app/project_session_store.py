"""Postgres store for ``orion_project_session`` and thermal readings in ``orion-durable-runs``.

Uses the shared psycopg3 async connection pool (``_checkpointer_cm``). Never raises on optional
thermal reads: missing or unreadable sensors return ``None`` (which the strict thermal gate
refuses on start and stops new steps on while running).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from orion.autonomy.cabinet_heat import hysteretic_thermal_state
from orion.autonomy.thermal_gate import ThermalState
from orion.hardware_watch.rules import TempPoint
from orion.schemas.orion_project_session import OrionProjectSessionV1

logger = logging.getLogger("orion-durable-runs.project_session_store")

_COLS = (
    "session_id, project_id, concern_id, correlation_id, state, "
    "asked_at, woke_at, woke_source, ready_at, end_by, closing_at, shutdown_at, ended_at, "
    "woken_by, steps_run, active_run_id, active_lease_ids, leases_seen, heat_verdict, "
    "heat_stale_since, peak_cabinet_temp_c, closet_temp_start_c, closet_temp_peak_c, "
    "end_reason, notified_juniper_at, updated_at"
)

INSERT_SQL = f"""
INSERT INTO orion_project_session ({_COLS})
VALUES (
    %(session_id)s, %(project_id)s, %(concern_id)s, %(correlation_id)s, %(state)s,
    %(asked_at)s, %(woke_at)s, %(woke_source)s, %(ready_at)s, %(end_by)s, %(closing_at)s,
    %(shutdown_at)s, %(ended_at)s, %(woken_by)s, %(steps_run)s, %(active_run_id)s,
    %(active_lease_ids)s, %(leases_seen)s::jsonb, %(heat_verdict)s::jsonb,
    %(heat_stale_since)s, %(peak_cabinet_temp_c)s, %(closet_temp_start_c)s,
    %(closet_temp_peak_c)s, %(end_reason)s, %(notified_juniper_at)s, %(updated_at)s
)
"""

UPDATE_SQL = """
UPDATE orion_project_session SET
    state = %(state)s,
    woke_at = %(woke_at)s,
    woke_source = %(woke_source)s,
    ready_at = %(ready_at)s,
    end_by = %(end_by)s,
    closing_at = %(closing_at)s,
    shutdown_at = %(shutdown_at)s,
    ended_at = %(ended_at)s,
    woken_by = %(woken_by)s,
    steps_run = %(steps_run)s,
    active_run_id = %(active_run_id)s,
    active_lease_ids = %(active_lease_ids)s,
    leases_seen = %(leases_seen)s::jsonb,
    heat_verdict = %(heat_verdict)s::jsonb,
    heat_stale_since = %(heat_stale_since)s,
    peak_cabinet_temp_c = %(peak_cabinet_temp_c)s,
    closet_temp_start_c = %(closet_temp_start_c)s,
    closet_temp_peak_c = %(closet_temp_peak_c)s,
    end_reason = %(end_reason)s,
    notified_juniper_at = %(notified_juniper_at)s,
    updated_at = %(updated_at)s
WHERE session_id = %(session_id)s
"""

SELECT_ACTIVE_SQL = f"""
SELECT {_COLS} FROM orion_project_session
WHERE state <> 'ended'
ORDER BY asked_at ASC
"""

SELECT_RECENT_SQL = f"""
SELECT {_COLS} FROM orion_project_session
WHERE COALESCE(woke_at, asked_at) >= %(since)s
ORDER BY asked_at DESC
"""

SELECT_BY_ID_SQL = f"SELECT {_COLS} FROM orion_project_session WHERE session_id = %(session_id)s"

SELECT_ACTIVE_FOR_PROJECT_SQL = f"""
SELECT {_COLS} FROM orion_project_session
WHERE project_id = %(project_id)s AND state <> 'ended'
ORDER BY asked_at DESC LIMIT 1
"""

# orion_biometrics_summary.timestamp is TEXT stored with a space ("2026-12-20 06:24:43+00").
CABINET_POINTS_SQL = """
SELECT timestamp::timestamptz AS ts, (measurements->>'cabinet_temp_c')::float AS temp_c
FROM orion_biometrics_summary
WHERE node = 'athena'
  AND timestamp >= %(since_text)s
  AND measurements ? 'cabinet_temp_c'
ORDER BY timestamp ASC
"""

CLOSET_LATEST_SQL = """
SELECT ts, closet_temp_c
FROM closet_env_sample
WHERE stale = false AND closet_temp_c IS NOT NULL AND ts >= %(since)s
ORDER BY ts DESC LIMIT 1
"""

PROJECT_INFO_SQL = "SELECT project_id, status, workdir FROM orion_project WHERE project_id = %(project_id)s"


def _row_to_session(row: Any) -> OrionProjectSessionV1:
    if isinstance(row, Mapping):
        data = dict(row)
    else:
        names = [c.strip() for c in _COLS.split(",")]
        data = dict(zip(names, row))
    for k in ("leases_seen", "heat_verdict"):
        if isinstance(data.get(k), str):
            data[k] = json.loads(data[k])
    data["active_lease_ids"] = list(data.get("active_lease_ids") or [])
    return OrionProjectSessionV1.model_validate(data)


def _col(row: Any, key: str, idx: int) -> Any:
    return row.get(key) if isinstance(row, Mapping) else row[idx]


def _session_params(s: OrionProjectSessionV1) -> dict[str, Any]:
    return {
        "session_id": s.session_id,
        "project_id": s.project_id,
        "concern_id": s.concern_id,
        "correlation_id": s.correlation_id,
        "state": s.state,
        "asked_at": s.asked_at,
        "woke_at": s.woke_at,
        "woke_source": s.woke_source,
        "ready_at": s.ready_at,
        "end_by": s.end_by,
        "closing_at": s.closing_at,
        "shutdown_at": s.shutdown_at,
        "ended_at": s.ended_at,
        "woken_by": s.woken_by,
        "steps_run": s.steps_run,
        "active_run_id": s.active_run_id,
        "active_lease_ids": list(s.active_lease_ids),
        "leases_seen": json.dumps(s.leases_seen) if s.leases_seen is not None else None,
        "heat_verdict": json.dumps(s.heat_verdict) if s.heat_verdict is not None else None,
        "heat_stale_since": s.heat_stale_since,
        "peak_cabinet_temp_c": s.peak_cabinet_temp_c,
        "closet_temp_start_c": s.closet_temp_start_c,
        "closet_temp_peak_c": s.closet_temp_peak_c,
        "end_reason": s.end_reason,
        "notified_juniper_at": s.notified_juniper_at,
        "updated_at": s.updated_at,
    }


class ProjectSessionStore:
    def __init__(self, pool_of: Callable[[], Any]) -> None:
        self._pool_of = pool_of

    def _pool(self) -> Any:
        pool = self._pool_of()
        if pool is None:
            raise RuntimeError("postgres_pool_unavailable")
        return pool

    async def insert(self, session: OrionProjectSessionV1) -> None:
        async with self._pool().connection() as conn:
            await conn.execute(INSERT_SQL, _session_params(session))

    async def save(self, session: OrionProjectSessionV1) -> None:
        async with self._pool().connection() as conn:
            await conn.execute(UPDATE_SQL, _session_params(session))

    async def get(self, session_id: str) -> Optional[OrionProjectSessionV1]:
        async with self._pool().connection() as conn:
            cur = await conn.execute(SELECT_BY_ID_SQL, {"session_id": session_id})
            row = await cur.fetchone()
        return _row_to_session(row) if row is not None else None

    async def active_for_project(self, project_id: str) -> Optional[OrionProjectSessionV1]:
        async with self._pool().connection() as conn:
            cur = await conn.execute(SELECT_ACTIVE_FOR_PROJECT_SQL, {"project_id": project_id})
            row = await cur.fetchone()
        return _row_to_session(row) if row is not None else None

    async def list_active(self) -> list[OrionProjectSessionV1]:
        async with self._pool().connection() as conn:
            cur = await conn.execute(SELECT_ACTIVE_SQL)
            rows = await cur.fetchall()
        return [_row_to_session(r) for r in rows]

    async def list_recent(self, *, since: datetime) -> list[OrionProjectSessionV1]:
        async with self._pool().connection() as conn:
            cur = await conn.execute(SELECT_RECENT_SQL, {"since": since})
            rows = await cur.fetchall()
        return [_row_to_session(r) for r in rows]

    async def read_cabinet_heat(
        self, *, now: datetime, lookback_min: int = 120, max_age_sec: float = 300.0
    ) -> tuple[ThermalState, Optional[float], Optional[float]]:
        """Return (hysteretic_state, newest_temp_c, newest_age_sec). Missing/failed -> ('unknown', None, None)."""
        since = (now - timedelta(minutes=lookback_min)).astimezone(timezone.utc)
        since_text = since.strftime("%Y-%m-%d %H:%M:%S")
        try:
            async with self._pool().connection() as conn:
                cur = await conn.execute(CABINET_POINTS_SQL, {"since_text": since_text})
                rows = await cur.fetchall()
        except Exception as exc:  # noqa: BLE001 -- strict gate treats unread as unknown (refused)
            logger.warning("project_session_cabinet_read_failed err=%s", type(exc).__name__)
            return "unknown", None, None
        points = []
        for r in rows:
            ts = _col(r, "ts", 0)
            val = _col(r, "temp_c", 1)
            if ts is not None and val is not None:
                points.append(TempPoint(ts=ts, value=float(val)))
        return hysteretic_thermal_state(points, now, max_age_sec=max_age_sec)

    async def read_closet_temp(self, *, now: datetime, max_age_sec: float = 300.0) -> Optional[float]:
        """Newest fresh closet_temp_c, or None when absent/stale/unreadable (never 0)."""
        since = (now - timedelta(seconds=max_age_sec)).astimezone(timezone.utc)
        try:
            async with self._pool().connection() as conn:
                cur = await conn.execute(CLOSET_LATEST_SQL, {"since": since})
                row = await cur.fetchone()
        except Exception as exc:  # noqa: BLE001 -- observational in Part 3
            logger.warning("project_session_closet_read_failed err=%s", type(exc).__name__)
            return None
        if row is None:
            return None
        val = _col(row, "closet_temp_c", 1)
        return float(val) if val is not None else None

    async def read_project_info(self, project_id: str) -> tuple[str, Optional[str]]:
        """Return (status, workdir) for ``project_id``."""
        try:
            async with self._pool().connection() as conn:
                cur = await conn.execute(PROJECT_INFO_SQL, {"project_id": project_id})
                row = await cur.fetchone()
        except Exception as exc:  # noqa: BLE001
            logger.warning("project_session_project_read_failed project=%s err=%s", project_id, type(exc).__name__)
            return "active", None
        if row is None:
            return "closed", None
        status = _col(row, "status", 1)
        workdir = _col(row, "workdir", 2)
        return str(status or "closed"), (str(workdir) if workdir else None)
