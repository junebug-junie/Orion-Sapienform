"""Read and write ``rhythm_clock_measure``.

The daily reducer inserts one row per clock per window. Readers ask for the
latest row of each clock, or the recent windows of one clock. The connection
uses dict rows, the same ``row_factory`` as the durable-runs pool. Inserts
assume autocommit, which that pool sets.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Sequence

from orion.schemas.rhythm import RhythmClockMeasureV1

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
    "source_first_tick_at",
    "source_coverage_sec",
)

_LATEST_SQL = """
SELECT DISTINCT ON (clock_id)
    clock_id, window_start, window_end, window_length_sec, tick_count,
    rate_period_sec, median_tick_gap_sec, spread, active_day_share,
    hourly_tick_shares, last_event_phase, load_holds_ge_10m, burst, skip_reason,
    source_first_tick_at, source_coverage_sec
FROM rhythm_clock_measure
WHERE clock_id = ANY(%(clock_ids)s)
ORDER BY clock_id, window_end DESC
"""

_RECENT_SQL = """
SELECT
    clock_id, window_start, window_end, window_length_sec, tick_count,
    rate_period_sec, median_tick_gap_sec, spread, active_day_share,
    hourly_tick_shares, last_event_phase, load_holds_ge_10m, burst, skip_reason,
    source_first_tick_at, source_coverage_sec
FROM rhythm_clock_measure
WHERE clock_id = %(clock_id)s
ORDER BY window_end DESC
LIMIT %(limit)s
"""

_UPSERT_SQL = """
INSERT INTO rhythm_clock_measure (
    clock_id, window_start, window_end, window_length_sec, tick_count,
    rate_period_sec, median_tick_gap_sec, spread, active_day_share,
    hourly_tick_shares, last_event_phase, load_holds_ge_10m, burst, skip_reason,
    source_first_tick_at, source_coverage_sec
) VALUES (
    %(clock_id)s, %(window_start)s, %(window_end)s, %(window_length_sec)s, %(tick_count)s,
    %(rate_period_sec)s, %(median_tick_gap_sec)s, %(spread)s, %(active_day_share)s,
    %(hourly_tick_shares)s, %(last_event_phase)s, %(load_holds_ge_10m)s, %(burst)s,
    %(skip_reason)s, %(source_first_tick_at)s, %(source_coverage_sec)s
)
ON CONFLICT (clock_id, window_end) DO UPDATE SET
    window_start = EXCLUDED.window_start,
    window_length_sec = EXCLUDED.window_length_sec,
    tick_count = EXCLUDED.tick_count,
    rate_period_sec = EXCLUDED.rate_period_sec,
    median_tick_gap_sec = EXCLUDED.median_tick_gap_sec,
    spread = EXCLUDED.spread,
    active_day_share = EXCLUDED.active_day_share,
    hourly_tick_shares = EXCLUDED.hourly_tick_shares,
    last_event_phase = EXCLUDED.last_event_phase,
    load_holds_ge_10m = EXCLUDED.load_holds_ge_10m,
    burst = EXCLUDED.burst,
    skip_reason = EXCLUDED.skip_reason,
    source_first_tick_at = EXCLUDED.source_first_tick_at,
    source_coverage_sec = EXCLUDED.source_coverage_sec
"""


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
    }


def measure_from_row(row: Mapping[str, Any]) -> RhythmClockMeasureV1:
    optional = {"skip_reason", "source_first_tick_at", "source_coverage_sec"}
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
    if data["load_holds_ge_10m"] is not None:
        data["load_holds_ge_10m"] = int(data["load_holds_ge_10m"])
    data["burst"] = bool(data["burst"])
    data["skip_reason"] = row.get("skip_reason")
    return RhythmClockMeasureV1.model_validate(data)


async def read_latest(conn: Any, clock_ids: Sequence[str]) -> dict[str, dict[str, Any] | None]:
    """Latest stored measure for each clock id. A clock with no row is null."""
    ids = list(dict.fromkeys(clock_ids))
    found: dict[str, dict[str, Any] | None] = {clock_id: None for clock_id in ids}
    if not ids:
        return found
    cursor = await conn.execute(_LATEST_SQL, {"clock_ids": ids})
    for row in await cursor.fetchall():
        measure = measure_from_row(row)
        if measure.clock_id in found:
            found[measure.clock_id] = measure.model_dump(mode="json")
    return found


async def read_recent(conn: Any, clock_id: str, *, limit: int = 14) -> list[dict[str, Any]]:
    """Newest windows first, at most ``limit`` rows."""
    cursor = await conn.execute(_RECENT_SQL, {"clock_id": clock_id, "limit": int(limit)})
    rows = await cursor.fetchall()
    return [measure_from_row(row).model_dump(mode="json") for row in rows]


async def upsert_measure(conn: Any, measure: RhythmClockMeasureV1) -> None:
    """Insert one window. The same clock and window end replaces the stored row."""
    await conn.execute(_UPSERT_SQL, measure_params(measure))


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
