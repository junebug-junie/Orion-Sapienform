"""Read and write ``rhythm_clock_measure``.

The daily reducer inserts one row per clock per window. Readers ask for the
latest row of each clock, or the recent windows of one clock. The connection
uses dict rows, the same ``row_factory`` as the durable-runs pool. Inserts
assume autocommit, which that pool sets.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Mapping, Sequence

from orion.rhythm.measure import coverage_share, is_partial_coverage
from orion.schemas.rhythm import RhythmClockMeasureV1

logger = logging.getLogger(__name__)

# Land with manual_migration_rhythm_clock_measure_v2.sql. A database that has
# not run it yet still accepts the v1 insert: these names are left out.
_OPTIONAL_COLUMNS = (
    "source_first_tick_at",
    "source_coverage_sec",
    "phase_carried_from",
)

_COLUMNS = (
    "clock_id",
    "window_start",
    "window_end",
    "window_length_sec",
    "tick_count",
    "rate_period_sec",
    "median_tick_gap_sec",
    "spread",
    "active_day_share",
    "hourly_tick_shares",
    "last_event_phase",
    "load_holds_ge_10m",
    "burst",
    "skip_reason",
    *_OPTIONAL_COLUMNS,
)

_BASE_COLUMNS = tuple(name for name in _COLUMNS if name not in _OPTIONAL_COLUMNS)

def _undefined_column(exc: BaseException) -> bool:
    return type(exc).__name__ == "UndefinedColumn" or getattr(exc, "sqlstate", None) == "42703"


def _select_sql(columns: Sequence[str], *, distinct: bool, where: str, tail: str) -> str:
    picked = ", ".join(columns)
    distinct_sql = "DISTINCT ON (clock_id)\n    " if distinct else ""
    return (
        f"SELECT {distinct_sql}{picked}\n"
        "FROM rhythm_clock_measure\n"
        f"WHERE {where}\n"
        f"{tail}"
    )


def _upsert_sql(columns: Sequence[str]) -> str:
    names = ", ".join(columns)
    values = ", ".join(f"%({name})s" for name in columns)
    updates = ",\n    ".join(
        f"{name} = EXCLUDED.{name}"
        for name in columns
        if name not in ("clock_id", "window_end")
    )
    return (
        "INSERT INTO rhythm_clock_measure (\n"
        f"    {names}\n"
        ") VALUES (\n"
        f"    {values}\n"
        ")\n"
        "ON CONFLICT (clock_id, window_end) DO UPDATE SET\n"
        f"    {updates}\n"
    )


_LATEST_SQL = _select_sql(
    _COLUMNS,
    distinct=True,
    where="clock_id = ANY(%(clock_ids)s)",
    tail="ORDER BY clock_id, window_end DESC",
)
_LATEST_BASE_SQL = _select_sql(
    _BASE_COLUMNS,
    distinct=True,
    where="clock_id = ANY(%(clock_ids)s)",
    tail="ORDER BY clock_id, window_end DESC",
)
_RECENT_SQL = _select_sql(
    _COLUMNS,
    distinct=False,
    where="clock_id = %(clock_id)s",
    tail="ORDER BY window_end DESC\nLIMIT %(limit)s",
)
_RECENT_BASE_SQL = _select_sql(
    _BASE_COLUMNS,
    distinct=False,
    where="clock_id = %(clock_id)s",
    tail="ORDER BY window_end DESC\nLIMIT %(limit)s",
)
_UPSERT_SQL = _upsert_sql(_COLUMNS)
_UPSERT_BASE_SQL = _upsert_sql(_BASE_COLUMNS)


def measure_params(measure: RhythmClockMeasureV1) -> dict[str, Any]:
    """Column values for one insert. ``hourly_tick_shares`` is a Postgres array."""
    return {
        "clock_id": measure.clock_id,
        "window_start": measure.window_start,
        "window_end": measure.window_end,
        "window_length_sec": measure.window_length_sec,
        "tick_count": measure.tick_count,
        "rate_period_sec": measure.rate_period_sec,
        "median_tick_gap_sec": measure.median_tick_gap_sec,
        "spread": measure.spread,
        "active_day_share": measure.active_day_share,
        "hourly_tick_shares": list(measure.hourly_tick_shares),
        "last_event_phase": measure.last_event_phase,
        "load_holds_ge_10m": measure.load_holds_ge_10m,
        "burst": measure.burst,
        "skip_reason": measure.skip_reason,
        "source_first_tick_at": measure.source_first_tick_at,
        "source_coverage_sec": measure.source_coverage_sec,
        "phase_carried_from": measure.phase_carried_from,
    }


def measure_from_row(row: Mapping[str, Any]) -> RhythmClockMeasureV1:
    optional = {"skip_reason", *_OPTIONAL_COLUMNS}
    data: dict[str, Any] = {
        column: row[column] for column in _COLUMNS if column not in optional
    }
    data["window_length_sec"] = float(data["window_length_sec"])
    data["tick_count"] = int(data["tick_count"])
    data["active_day_share"] = float(data["active_day_share"])
    data["hourly_tick_shares"] = [float(share) for share in data["hourly_tick_shares"]]
    for key in ("rate_period_sec", "median_tick_gap_sec", "spread", "last_event_phase"):
        if data[key] is not None:
            data[key] = float(data[key])
    data["source_first_tick_at"] = row.get("source_first_tick_at")
    coverage = row.get("source_coverage_sec")
    data["source_coverage_sec"] = None if coverage is None else float(coverage)
    data["phase_carried_from"] = row.get("phase_carried_from")
    if data["load_holds_ge_10m"] is not None:
        data["load_holds_ge_10m"] = int(data["load_holds_ge_10m"])
    data["burst"] = bool(data["burst"])
    data["skip_reason"] = row.get("skip_reason")
    data["coverage_share"] = coverage_share(
        data["source_coverage_sec"], data["window_length_sec"]
    )
    data["partial_coverage"] = is_partial_coverage(
        data["source_coverage_sec"],
        data["window_length_sec"],
        burst=data["burst"],
        skip_reason=data["skip_reason"],
    )
    return RhythmClockMeasureV1.model_validate(data)


async def read_latest(conn: Any, clock_ids: Sequence[str]) -> dict[str, dict[str, Any] | None]:
    """Latest stored measure for each clock id. A clock with no row is null."""
    ids = list(dict.fromkeys(clock_ids))
    found: dict[str, dict[str, Any] | None] = {clock_id: None for clock_id in ids}
    if not ids:
        return found
    cursor = await _execute_tolerant(conn, _LATEST_SQL, _LATEST_BASE_SQL, {"clock_ids": ids})
    for row in await cursor.fetchall():
        measure = measure_from_row(row)
        if measure.clock_id in found:
            found[measure.clock_id] = measure.model_dump(mode="json")
    return found


async def read_recent(conn: Any, clock_id: str, *, limit: int = 14) -> list[dict[str, Any]]:
    """Newest windows first, at most ``limit`` rows."""
    cursor = await _execute_tolerant(
        conn, _RECENT_SQL, _RECENT_BASE_SQL, {"clock_id": clock_id, "limit": int(limit)}
    )
    rows = await cursor.fetchall()
    return [measure_from_row(row).model_dump(mode="json") for row in rows]


async def _execute_tolerant(conn: Any, full_sql: str, base_sql: str, params: Mapping[str, Any]) -> Any:
    """Run ``full_sql``. If a v2 column is missing, run ``base_sql`` instead."""
    try:
        return await conn.execute(full_sql, params)
    except Exception as exc:
        if not _undefined_column(exc):
            raise
        logger.warning("rhythm_store_optional_columns_absent")
        return await conn.execute(base_sql, params)


async def upsert_measure(
    conn: Any,
    measure: RhythmClockMeasureV1,
    *,
    omit_optional: set[str] | None = None,
) -> None:
    """Insert one window. The same clock and window end replaces the stored row.

    ``omit_optional`` is shared across one pass. The first undefined-column
    error drops the v2 columns for this insert and for the rest of the pass.
    """
    params = measure_params(measure)
    if omit_optional:
        await conn.execute(_UPSERT_BASE_SQL, params)
        return
    try:
        await conn.execute(_UPSERT_SQL, params)
    except Exception as exc:
        if not _undefined_column(exc):
            raise
        logger.warning(
            "rhythm_measure_upsert_omit_optional reason=undefined_column clock_id=%s",
            measure.clock_id,
        )
        if omit_optional is not None:
            omit_optional.update(_OPTIONAL_COLUMNS)
        await conn.execute(_UPSERT_BASE_SQL, params)


# Same horizon as gpu_pool_events (30 days). The measure pass calls this.
# 0 retention skips the delete. Documented on the table migration.
_PRUNE_SQL = """
DELETE FROM rhythm_clock_measure
WHERE window_end < %(cutoff)s
"""


async def prune_measures(conn: Any, cutoff: datetime) -> None:
    """Drop windows that ended before ``cutoff``. The caller chooses the age."""
    await conn.execute(_PRUNE_SQL, {"cutoff": cutoff})


class PgRhythmStore:
    """The route store: one pooled connection per read."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def latest_measures(self, clock_ids: Sequence[str]) -> dict[str, dict[str, Any] | None]:
        async with self._pool.connection() as conn:
            return await read_latest(conn, clock_ids)

    async def recent_measures(self, clock_id: str, limit: int = 14) -> list[dict[str, Any]]:
        async with self._pool.connection() as conn:
            return await read_recent(conn, clock_id, limit=limit)
