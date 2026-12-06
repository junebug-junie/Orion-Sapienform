"""Daily reducer for ``rhythm_clock_measure`` (R24).

orion-durable-runs starts ``RhythmMeasureLoop`` from its lifespan, on the
checkpointer pool, when ``RHYTHM_MEASURE_ENABLED`` is true. The loop calls
``run_rhythm_measure_once`` at boot and then every ``MEASURE_INTERVAL_SEC``
(24 hours). The period is the design's one-day recompute. The flag defaults
false so the first merge does not write measures until it is turned on.
``GET /rhythm/clocks`` does not read the flag.

``run_rhythm_measure_once(conn, registry=None, *, now=None)`` is one pass. The
window ends at America/Denver midnight on the day of ``now`` (or of the call,
when ``now`` is omitted), stored as that instant in UTC. A later restart the
same Denver day writes the same ``window_end``, so ``ON CONFLICT (clock_id,
window_end)`` replaces that day's row. The connection uses dict rows, as the
pool does. A missing ``gpu_pool_events`` table stores ``load_holds_ge_10m``
null and still writes the clock rows. A clock whose source table is
``UNVERIFIED``, or whose table is not in this database, is skipped. The pass
still upserts that window: tick_count 0, burst, null periods, and
``skip_reason`` set to ``unverified_source``, ``missing_table``,
``measure_failed``, or ``upsert_failed``. A later pass that measures the
clock writes ``skip_reason`` null on the same window. A clock that raises
(bad timestamps, a query error, a failed insert) is logged and skipped.
Later clocks in the same pass still run. The checkpointer pool is
autocommit, so one failed statement does not poison the connection. Each
skip records a reason on the pass so a dead clock is not a quiet one. The
pass also records ``band_alarms`` and ``source_mismatches``: the clock ids
that logged those warnings. ``RhythmMeasureLoop.health`` copies both onto
``last``.

Load prefers stored ``waited_ms`` on granted agent-role rows (10 minutes is
600000 ms). ``waited_ms`` is written on grant, so cancelled and unavailable
leases are not in that count. If the column is missing, the pass falls back
to the admit-to-terminal join (granted, cancelled, unavailable) and logs
``load_derivation=admit_join``. A waited_ms count logs
``load_derivation=waited_ms``. The class list for the fallback is every class
in ``config/gpu_pool.yaml`` whose roles include ``agent`` or ``agent-gpu2``.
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

from orion.rhythm.bands import BAND_MAX_SEC, BAND_MIN_SEC
from orion.rhythm.measure import DENVER, collapse_to_ticks, measure_ticks
from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource, load_clock_registry
from orion.rhythm.store import upsert_measure
from orion.schemas.rhythm import RhythmClockMeasureV1

logger = logging.getLogger("orion-durable-runs.rhythm_measure")

WINDOW_DAYS = 14
MEASURE_INTERVAL_SEC = 86400.0
LOAD_WAIT_SEC = 600
# A median more than ten times the configured poll is not this loop's ticks.
SOURCE_MISMATCH_FACTOR = 10
AGENT_CARD_ROLES = ("agent", "agent-gpu2")
STATEMENT_TIMEOUT = "120s"

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_UNSAFE_FILTER = re.compile(r"[;]|--|/\*|\*/")

# Primary load count: the grant row already stores the wait. Agent roles only.
_LOAD_WAITED_MS_SQL = """
SELECT count(*) AS n
FROM gpu_pool_events
WHERE event = 'granted'
  AND role = ANY(%(roles)s)
  AND waited_ms >= %(wait_ms)s
  AND created_at >= %(window_start)s
  AND created_at < %(window_end)s
"""

# Fallback when waited_ms is not a column. Terminal events are granted,
# cancelled, and unavailable. The wait is the gap from admit to that event.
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
    skipped_reasons: dict[str, str]
    load_holds_ge_10m: int | None
    load_derivation: str | None
    band_alarms: tuple[str, ...]
    source_mismatches: tuple[str, ...]


def config_root_from(start: Path) -> Path:
    """Repo root that holds ``gpu_pool.yaml`` and ``config/rhythm`` side by side.

    The image copies both under ``/app/config``. A root that has the pool file
    and not the clock registry is the missing-COPY failure, so this refuses it.
    """
    for parent in (start, *start.parents):
        pool = parent / "config" / "gpu_pool.yaml"
        if not pool.is_file():
            continue
        rhythm = parent / "config" / "rhythm" / "clocks.yaml"
        if not rhythm.is_file():
            raise FileNotFoundError(
                f"config/rhythm/clocks.yaml is missing next to {pool}"
            )
        return parent
    raise FileNotFoundError("config/gpu_pool.yaml")


def _repo_root() -> Path:
    return config_root_from(Path(__file__).resolve())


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


def _missing_column(exc: BaseException) -> bool:
    return type(exc).__name__ == "UndefinedColumn" or getattr(exc, "sqlstate", None) == "42703"


def denver_window_end(instant: datetime) -> datetime:
    """America/Denver midnight of the day that contains ``instant``, as UTC."""
    local = instant.astimezone(DENVER)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.astimezone(timezone.utc)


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


async def _count_load(conn: Any, sql: str, params: dict[str, Any]) -> int:
    cursor = await conn.execute(sql, params)
    rows = await cursor.fetchall()
    if not rows:
        return 0
    return _count_cell(rows[0])


async def _load_holds(conn: Any, start: datetime, end: datetime) -> tuple[int | None, str | None]:
    """Agent-card holds of 10 minutes or more inside the window.

    Returns ``(count, derivation)``. ``derivation`` is ``waited_ms`` when the
    grant column is present, ``admit_join`` when that column is missing, and
    null when ``gpu_pool_events`` itself is missing (the count is then null).
    """
    window = {"window_start": start, "window_end": end}
    waited_params = {
        **window,
        "wait_ms": LOAD_WAIT_SEC * 1000,
        "roles": list(AGENT_CARD_ROLES),
    }
    try:
        count = await _count_load(conn, _LOAD_WAITED_MS_SQL, waited_params)
    except Exception as exc:
        if _missing_table(exc):
            logger.info("rhythm_measure_load_unavailable table=gpu_pool_events")
            return None, None
        if not _missing_column(exc):
            raise
        logger.info("rhythm_measure_load_fallback reason=no_waited_ms")
        join_params = {
            **window,
            "wait_sec": LOAD_WAIT_SEC,
            "roles": list(AGENT_CARD_ROLES),
            "classes": agent_card_work_classes(),
        }
        try:
            count = await _count_load(conn, _LOAD_SQL, join_params)
        except Exception as join_exc:
            if _missing_table(join_exc):
                logger.info("rhythm_measure_load_unavailable table=gpu_pool_events")
                return None, None
            raise
        logger.info("rhythm_measure_load load_derivation=admit_join n=%s", count)
        return count, "admit_join"
    logger.info("rhythm_measure_load load_derivation=waited_ms n=%s", count)
    return count, "waited_ms"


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


def _skip_row(
    entry: ClockEntry,
    start: datetime,
    end: datetime,
    load: int | None,
    reason: str,
) -> RhythmClockMeasureV1:
    """A window the pass did not measure. Periods stay null. The reason is stored."""
    length = (end - start).total_seconds()
    return RhythmClockMeasureV1(
        clock_id=entry.id,
        window_start=start,
        window_end=end,
        window_length_sec=length,
        tick_count=0,
        rate_period_sec=None,
        median_tick_gap_sec=None,
        spread=None,
        active_day_share=0.0,
        hourly_tick_shares=[0.0] * 24,
        last_event_phase=None,
        load_holds_ge_10m=load,
        burst=True,
        skip_reason=reason,
    )


async def _write_skip(
    conn: Any,
    entry: ClockEntry,
    start: datetime,
    end: datetime,
    load: int | None,
    reason: str,
) -> None:
    try:
        await upsert_measure(conn, _skip_row(entry, start, end, load, reason))
    except Exception:
        logger.exception(
            "rhythm_measure_skip_persist_failed clock_id=%s reason=%s",
            entry.id,
            reason,
        )


def _band_alarm(entry: ClockEntry, measure: RhythmClockMeasureV1) -> str | None:
    """Log when the median gap leaves the band. Event-driven clocks are quiet.

    A gap more than ten times ``configured_sec`` is ``rhythm_source_mismatch``:
    the rows are not this loop's ticks. That log replaces the band alarm.
    Returns ``band_alarm`` or ``source_mismatch`` when it logs, else None.
    """
    if entry.configured_sec is None:
        return None
    if measure.burst or measure.median_tick_gap_sec is None:
        return None
    gap = measure.median_tick_gap_sec
    if gap > SOURCE_MISMATCH_FACTOR * entry.configured_sec:
        logger.warning(
            "rhythm_source_mismatch clock_id=%s band=%s median_tick_gap_sec=%s configured_sec=%s",
            entry.id,
            entry.band,
            gap,
            entry.configured_sec,
        )
        return "source_mismatch"
    floor = BAND_MIN_SEC.get(entry.band)
    ceiling = BAND_MAX_SEC.get(entry.band)
    if floor is None or ceiling is None or floor <= gap <= ceiling:
        return None
    logger.warning(
        "rhythm_band_alarm clock_id=%s band=%s median_tick_gap_sec=%s band_min_sec=%s band_max_sec=%s",
        entry.id,
        entry.band,
        gap,
        floor,
        ceiling,
    )
    return "band_alarm"


async def run_rhythm_measure_once(
    conn: Any,
    registry: ClockRegistry | None = None,
    *,
    now: datetime | None = None,
) -> MeasurePass:
    """Measure every registry clock over the 14 days ending at Denver midnight.

    ``window_end`` is 00:00:00 America/Denver on the day that contains ``now``,
    stored in UTC. Two passes on that Denver day share the instant, so a
    restart updates the same row.
    """
    registry = registry if registry is not None else load_clock_registry()
    instant = now if now is not None else datetime.now(timezone.utc)
    if instant.tzinfo is None or instant.tzinfo.utcoffset(instant) is None:
        raise ValueError("now must be timezone-aware")
    end = denver_window_end(instant)
    start = end - timedelta(days=WINDOW_DAYS)
    load, derivation = await _load_holds(conn, start, end)
    written = 0
    skipped: list[str] = []
    reasons: dict[str, str] = {}
    band_alarms: list[str] = []
    source_mismatches: list[str] = []
    for entry in registry.clocks.values():
        if not _measurable(entry.source):
            skipped.append(entry.id)
            reasons[entry.id] = "unverified_source"
            logger.info("rhythm_measure_skip clock=%s reason=unverified_source", entry.id)
            await _write_skip(conn, entry, start, end, load, "unverified_source")
            continue
        try:
            measure = await _measure_clock(conn, entry, start, end, load)
        except Exception as exc:
            skipped.append(entry.id)
            if _missing_table(exc):
                reasons[entry.id] = "missing_table"
                logger.info(
                    "rhythm_measure_skip clock=%s reason=missing_table table=%s",
                    entry.id,
                    entry.source.table,
                )
            else:
                reasons[entry.id] = "measure_failed"
                logger.exception(
                    "rhythm_measure_skip clock_id=%s reason=measure_failed",
                    entry.id,
                )
            await _write_skip(conn, entry, start, end, load, reasons[entry.id])
            continue
        try:
            await upsert_measure(conn, measure)
        except Exception:
            skipped.append(entry.id)
            reasons[entry.id] = "upsert_failed"
            logger.exception(
                "rhythm_measure_skip clock_id=%s reason=upsert_failed",
                entry.id,
            )
            await _write_skip(conn, entry, start, end, load, "upsert_failed")
            continue
        kind = _band_alarm(entry, measure)
        if kind == "band_alarm":
            band_alarms.append(entry.id)
        elif kind == "source_mismatch":
            source_mismatches.append(entry.id)
        written += 1
    logger.info(
        "rhythm_measure_pass written=%s skipped=%s load_holds_ge_10m=%s load_derivation=%s "
        "band_alarms=%s source_mismatches=%s",
        written,
        len(skipped),
        load,
        derivation,
        len(band_alarms),
        len(source_mismatches),
    )
    return MeasurePass(
        window_start=start,
        window_end=end,
        written=written,
        skipped=tuple(skipped),
        skipped_reasons=reasons,
        load_holds_ge_10m=load,
        load_derivation=derivation,
        band_alarms=tuple(band_alarms),
        source_mismatches=tuple(source_mismatches),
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
            "skipped_reasons": dict(result.skipped_reasons),
            "load_holds_ge_10m": result.load_holds_ge_10m,
            "load_derivation": result.load_derivation,
            "band_alarms": list(result.band_alarms),
            "source_mismatches": list(result.source_mismatches),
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
