"""Daily reducer for ``rhythm_clock_measure`` (R24).

orion-durable-runs starts ``RhythmMeasureLoop`` from its lifespan, on the
checkpointer pool, once the service is enabled. The loop calls
``run_rhythm_measure_once`` at boot and then every ``MEASURE_INTERVAL_SEC``
(24 hours). There is no env key: the period is the design's one-day recompute.

``run_rhythm_measure_once(conn, registry=None, *, now=None)`` is one pass. The
window ends at 00:00:00 UTC on the day of ``now`` (or of the call, when
``now`` is omitted). A later restart the same UTC day writes the same
``window_end``, so ``ON CONFLICT (clock_id, window_end)`` replaces that
day's row. The connection uses dict rows, as the pool does. A missing
``gpu_pool_events`` table stores ``load_holds_ge_10m`` null and still writes
the clock rows. A clock whose source table is ``UNVERIFIED``, or whose table
is not in this database, is skipped: a zero-tick row would claim the loop
did not run. A clock that raises (bad timestamps, a query error, a failed
insert) is logged and skipped. Later clocks in the same pass still run. The
checkpointer pool is autocommit, so one failed statement does not poison
the connection.

Load is the R33 stored-load count: agent-card holds whose wait was 10 minutes
or more and whose terminal event fell inside the window. The class list is
every class in ``config/gpu_pool.yaml`` whose roles include ``agent`` or
``agent-gpu2``.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml
from psycopg.errors import UndefinedTable

from orion.rhythm.measure import collapse_to_ticks, measure_ticks
from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource, load_clock_registry
from orion.rhythm.store import upsert_measure
from orion.schemas.rhythm import RhythmClockMeasureV1

logger = logging.getLogger("orion-durable-runs.rhythm_measure")

WINDOW_DAYS = 14
MEASURE_INTERVAL_SEC = 86400.0
LOAD_WAIT_SEC = 600
# Census ceilings from the 2026-12-02 rhythm design. Band 4 is the day (24 h).
# Those bands were read from median gaps. A non-burst median tick gap above
# its ceiling is a log line only. The stored row stays.
BAND_MAX_SEC = {
    0: 15.0,
    1: 5 * 60.0,
    2: 60 * 60.0,
    3: 12 * 60 * 60.0,
    4: 24 * 60 * 60.0,
    5: 30 * 24 * 60 * 60.0,
}
AGENT_CARD_ROLES = ("agent", "agent-gpu2")
STATEMENT_TIMEOUT = "120s"

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_UNSAFE_FILTER = re.compile(r"[;]|--|/\*|\*/")

_LOAD_SQL = """
WITH adm AS (
    SELECT lease_id, min(created_at) AS t0
    FROM gpu_pool_events
    WHERE event = 'admitted'
    GROUP BY lease_id
),
first_end AS (
    SELECT DISTINCT ON (lease_id) lease_id, event, work_class, role, created_at AS t1
    FROM gpu_pool_events
    WHERE event IN ('granted', 'cancelled', 'unavailable')
    ORDER BY lease_id, created_at
)
SELECT count(*) AS n
FROM first_end f
JOIN adm USING (lease_id)
WHERE f.t1 >= %(window_start)s
  AND f.t1 < %(window_end)s
  AND extract(epoch FROM (f.t1 - adm.t0)) >= %(wait_sec)s
  AND (
        (f.event = 'granted' AND f.role = ANY(%(roles)s))
        OR (f.event <> 'granted' AND f.work_class = ANY(%(classes)s))
      )
"""


@dataclass(frozen=True)
class MeasurePass:
    window_start: datetime
    window_end: datetime
    written: int
    skipped: tuple[str, ...]
    load_holds_ge_10m: int | None


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "gpu_pool.yaml").is_file():
            return parent
    raise FileNotFoundError("config/gpu_pool.yaml")


def agent_card_work_classes(root: Path | None = None) -> list[str]:
    """Classes whose roles include an agent card. That is the R33 non-grant lane."""
    root = root or _repo_root()
    raw = yaml.safe_load((root / "config" / "gpu_pool.yaml").read_text(encoding="utf-8")) or {}
    classes = raw.get("classes") or {}
    wanted = set(AGENT_CARD_ROLES)
    names: list[str] = []
    for name, body in classes.items():
        roles = set((body or {}).get("roles") or [])
        if roles & wanted:
            names.append(str(name))
    return names


def _ident(name: str) -> str:
    if not _IDENT.fullmatch(name):
        raise ValueError(f"unsafe sql identifier: {name!r}")
    return name


def _measurable(source: MeasureSource) -> bool:
    return source.table != "UNVERIFIED" and source.time_column != "UNVERIFIED"


def _source_sql(source: MeasureSource) -> str:
    table = _ident(source.table)
    time_col = _ident(source.time_column)
    if source.tick_key:
        cols = f"{time_col}, {_ident(source.tick_key)}"
    else:
        cols = time_col
    where = f"{time_col} >= %(window_start)s AND {time_col} < %(window_end)s"
    if source.filter_sql:
        if _UNSAFE_FILTER.search(source.filter_sql):
            raise ValueError(f"unsafe filter_sql on {source.table}")
        where += f" AND ({source.filter_sql})"
    return f"SELECT {cols} FROM {table} WHERE {where}"


def _missing_table(exc: BaseException) -> bool:
    return isinstance(exc, UndefinedTable) or getattr(exc, "sqlstate", None) == "42P01"


def _count_cell(row: Any) -> int:
    if isinstance(row, Mapping):
        return int(row["n"])
    return int(row[0])


def _ticks(rows: list[Any], source: MeasureSource) -> list[datetime]:
    times: list[datetime] = []
    keys: list[str | None] = []
    for row in rows:
        if isinstance(row, Mapping):
            stamp = row[source.time_column]
            key = row.get(source.tick_key) if source.tick_key else None
        else:
            stamp = row[0]
            key = row[1] if source.tick_key else None
        times.append(stamp)
        keys.append(None if key is None else str(key))
    if source.tick_key:
        return collapse_to_ticks(times, keys)
    return collapse_to_ticks(times)


async def _load_holds(conn: Any, start: datetime, end: datetime) -> int | None:
    params = {
        "window_start": start,
        "window_end": end,
        "wait_sec": LOAD_WAIT_SEC,
        "roles": list(AGENT_CARD_ROLES),
        "classes": agent_card_work_classes(),
    }
    try:
        cursor = await conn.execute(_LOAD_SQL, params)
        rows = await cursor.fetchall()
    except Exception as exc:
        if _missing_table(exc):
            logger.info("rhythm_measure_load_unavailable table=gpu_pool_events")
            return None
        raise
    if not rows:
        return 0
    return _count_cell(rows[0])


async def _measure_clock(
    conn: Any,
    entry: ClockEntry,
    start: datetime,
    end: datetime,
    load: int | None,
) -> RhythmClockMeasureV1:
    cursor = await conn.execute(
        _source_sql(entry.source),
        {"window_start": start, "window_end": end},
    )
    rows = await cursor.fetchall()
    measured = measure_ticks(_ticks(rows, entry.source), start, end)
    return RhythmClockMeasureV1(
        clock_id=entry.id,
        window_start=measured.window_start,
        window_end=measured.window_end,
        window_length_sec=measured.window_length_sec,
        tick_count=measured.tick_count,
        rate_period_sec=measured.rate_period_sec,
        median_tick_gap_sec=measured.median_tick_gap_sec,
        spread=measured.spread,
        active_day_share=measured.active_day_share,
        hourly_tick_shares=list(measured.hourly_tick_shares),
        last_event_phase=measured.last_event_phase,
        load_holds_ge_10m=load,
        burst=measured.burst,
    )


def _band_alarm(entry: ClockEntry, measure: RhythmClockMeasureV1) -> None:
    if measure.burst or measure.median_tick_gap_sec is None:
        return
    ceiling = BAND_MAX_SEC.get(entry.band)
    if ceiling is None or measure.median_tick_gap_sec <= ceiling:
        return
    logger.warning(
        "rhythm_band_alarm clock_id=%s band=%s median_tick_gap_sec=%s band_max_sec=%s",
        entry.id,
        entry.band,
        measure.median_tick_gap_sec,
        ceiling,
    )


async def run_rhythm_measure_once(
    conn: Any,
    registry: ClockRegistry | None = None,
    *,
    now: datetime | None = None,
) -> MeasurePass:
    """Measure every registry clock over the 14 days ending at UTC midnight.

    ``window_end`` is 00:00:00 UTC on the day that contains ``now``. Two passes
    on that UTC day share the instant, so a restart updates the same row.
    """
    registry = registry if registry is not None else load_clock_registry()
    instant = now if now is not None else datetime.now(timezone.utc)
    if instant.tzinfo is None or instant.tzinfo.utcoffset(instant) is None:
        raise ValueError("now must be timezone-aware")
    end = instant.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=WINDOW_DAYS)
    load = await _load_holds(conn, start, end)
    written = 0
    skipped: list[str] = []
    for entry in registry.clocks.values():
        if not _measurable(entry.source):
            skipped.append(entry.id)
            logger.info("rhythm_measure_skip clock=%s reason=unverified_source", entry.id)
            continue
        try:
            measure = await _measure_clock(conn, entry, start, end, load)
            await upsert_measure(conn, measure)
            _band_alarm(entry, measure)
        except Exception as exc:
            skipped.append(entry.id)
            if _missing_table(exc):
                logger.info(
                    "rhythm_measure_skip clock=%s reason=missing_table table=%s",
                    entry.id,
                    entry.source.table,
                )
            else:
                logger.exception(
                    "rhythm_measure_skip clock_id=%s reason=measure_failed",
                    entry.id,
                )
            continue
        written += 1
    logger.info(
        "rhythm_measure_pass written=%s skipped=%s load_holds_ge_10m=%s",
        written,
        len(skipped),
        load,
    )
    return MeasurePass(
        window_start=start,
        window_end=end,
        written=written,
        skipped=tuple(skipped),
        load_holds_ge_10m=load,
    )


class RhythmMeasureLoop:
    """One pass at startup, then every 24 hours, on the checkpointer pool."""

    def __init__(self, pool: Any, *, interval_sec: float = MEASURE_INTERVAL_SEC,
                 now: Any = None) -> None:
        self.pool = pool
        self.interval_sec = interval_sec
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.passes = 0
        self.last: dict[str, Any] | None = None
        self.last_error: str | None = None

    async def tick(self) -> MeasurePass | None:
        try:
            async with self.pool.connection() as conn:
                await conn.execute(f"SET statement_timeout = '{STATEMENT_TIMEOUT}'")
                try:
                    result = await run_rhythm_measure_once(conn, now=self.now())
                finally:
                    await conn.execute("RESET statement_timeout")
        except Exception as exc:  # noqa: BLE001 - a failed day is logged, the service stays up
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("rhythm_measure_failed")
            return None
        self.passes += 1
        self.last_error = None
        self.last = {
            "window_end": result.window_end.isoformat(),
            "written": result.written,
            "skipped": list(result.skipped),
            "load_holds_ge_10m": result.load_holds_ge_10m,
        }
        return result

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
            except TimeoutError:
                continue
            return

    def health(self) -> dict[str, Any]:
        return {
            "interval_sec": self.interval_sec,
            "passes": self.passes,
            "last": self.last,
            "last_error": self.last_error,
        }
