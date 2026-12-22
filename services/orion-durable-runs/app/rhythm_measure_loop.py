"""Daily reducer for ``rhythm_clock_measure`` (R24).

orion-durable-runs starts ``RhythmMeasureLoop`` from its lifespan, on the
checkpointer pool, when ``RHYTHM_MEASURE_ENABLED`` is true. The loop calls
``run_rhythm_measure_once`` at boot and then every ``MEASURE_INTERVAL_SEC``
(24 hours). The period is the design's one-day recompute. The flag defaults
false so the first merge does not write measures until it is turned on.
``GET /rhythm/clocks`` does not read the flag.

Each clock is one checkout of that pool. The statement timeout is set on that
checkout and reset before the connection goes back, so one slow source cannot
poison the next clock or leave a short timeout on a checkpoint connection
(#4499). Collapse runs in SQL (``GROUP BY`` tick key and time). Python receives
one aggregate row. The pass logs wall time and the biggest raw row count.
Rows older than ``RHYTHM_MEASURE_RETENTION_DAYS`` (default 180, same horizon as
``temporal_self_event``) are deleted after the pass writes. 0 keeps every row.
A 14-day window overlaps the next day
by 13 days, so a day-over-day delta is weak. ``source_first_tick_at`` and
``source_coverage_sec`` record the span the source actually filled. A longer
drift history needs a longer retention, and that is a follow-up.

The 19 ``temporal_self_event`` clocks filter on ``source_kind`` only. None
read ``payload_json->>'arm'``. ``orion_readonly`` audits those rows through
``orion_scope.temporal_self_event``, where the arm is stripped.
``has_table_privilege`` on ``public.temporal_self_event`` is false for that
role. This pass still measures ``public.temporal_self_event``. It runs as the
postgres writer, not as ``orion_readonly``.

``run_rhythm_measure_once(conn, registry=None, *, now=None)`` is one pass. The
window ends at America/Denver midnight on the day of ``now`` (or of the call,
when ``now`` is omitted), stored as that instant in UTC. A later restart the
same Denver day writes the same ``window_end``, so ``ON CONFLICT (clock_id,
window_end)`` replaces that day's row. The connection uses dict rows, as the
pool does. A missing ``gpu_pool_events`` table stores ``load_holds_ge_10m``
null and still writes the clock rows. A clock whose source table is
``UNVERIFIED``, or whose table is not in this database, is skipped. The pass
still upserts that window: tick_count 0, burst, null periods, and
``skip_reason`` set to ``unverified_source``, ``missing_table``, ``no_rows``,
``statement_timeout``, ``measure_failed``, or ``upsert_failed``. A real table
whose query returns zero rows in the window stores ``skip_reason=no_rows`` so
a stopped writer does not read as a measured silence (#4998). A later pass that
measures the clock writes ``skip_reason`` null on the same window. A clock that
raises (bad timestamps, a query error, a failed insert) is logged and skipped.
Later clocks in the same pass still run. The checkpointer pool is
autocommit, so one failed statement does not poison the connection. Each
skip records a reason on the pass so a dead clock is not a quiet one. The
pass also records ``band_alarms``, ``source_mismatches``, and
``partial_coverage``: the clock ids that logged those warnings.
``RhythmMeasureLoop.health`` copies all three onto ``last``.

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
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml
from psycopg.errors import QueryCanceled, UndefinedTable

from orion.rhythm.bands import BAND_MAX_SEC, BAND_MIN_SEC, SOURCE_MISMATCH_FACTOR, band_verdict
from orion.rhythm.measure import (
    DENVER,
    PHASE_CARRY_MAX_DAYS,
    carry_origin_allowed,
    measure_from_aggregate,
    phase_was_carried,
)
from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource, load_clock_registry
from orion.rhythm.store import prune_measures, upsert_measure
from orion.schemas.rhythm import RhythmClockMeasureV1

logger = logging.getLogger("orion-durable-runs.rhythm_measure")

WINDOW_DAYS = 14
MEASURE_INTERVAL_SEC = 86400.0
LOAD_WAIT_SEC = 600
# A median more than ten times the configured poll is not this loop's ticks.
AGENT_CARD_ROLES = ("agent", "agent-gpu2")
# Per checkout, not for the whole pass. Reset before the connection returns
# to the checkpointer pool. One cancelled scan cannot burn the clocks after it.
CLOCK_STATEMENT_TIMEOUT = "120s"
DEFAULT_RETENTION_DAYS = 30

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
    partial_coverage: tuple[str, ...] = ()
    elapsed_sec: float = 0.0
    peak_rows: int = 0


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


def _percent_for_psycopg(sql: str) -> str:
    """Double every literal ``%`` so psycopg's placeholder parser leaves it alone.

    The measure pass runs its query through psycopg3's Postgres-style composer,
    which accepts only ``%(name)s`` and rejects any other ``%x`` (#5048). A clock
    filter is stored as plain SQL, so a LIKE pattern with a trailing wildcard --
    ``run_id LIKE 'reminiscence-%'`` -- reads as a bad placeholder before the
    statement reaches Postgres. Doubling is the composer's own escape: it turns
    back into one percent in the statement Postgres runs, so the filter means
    what the registry says it means.
    """

    return sql.replace("%", "%%")


def _source_sql(source: MeasureSource) -> str:
    """One aggregate row. Ticks are collapsed in SQL. Python never sees source rows.

    A shared tick key is one tick (its earliest time). Rows with no key collapse
    by time. Two keys that share only a non-minimal timestamp stay two ticks.
    ``collapse_to_ticks`` still does that rarer join. This SQL does not.
    There is no ``union_find`` import here. Gap stats match ``aggregate_fields``:
    median, population stdev, mean.
    """

    table = _ident(source.table)
    time_col = _ident(source.time_column)
    where = f"{time_col} >= %(window_start)s AND {time_col} < %(window_end)s"
    if source.filter_sql:
        if _UNSAFE_FILTER.search(source.filter_sql):
            raise ValueError(f"unsafe filter_sql on {source.table}")
        # The whole WHERE goes through psycopg's placeholder parser, which reads
        # every ``%x`` as a placeholder. A filter written as plain SQL -- a LIKE
        # pattern such as ``run_id LIKE 'reminiscence-%'`` (#5048) -- carries a
        # literal percent that is not a placeholder. psycopg wants it doubled.
        # The registry keeps the SQL a person reads; this is where it becomes a
        # query. An escaped filter composes to exactly what was written.
        where += f" AND ({_percent_for_psycopg(source.filter_sql)})"
    if source.tick_key:
        key_expr = f"NULLIF(btrim({_ident(source.tick_key)}::text), '')"
    else:
        key_expr = "NULL::text"
    hours = ",\n".join(
        f"    count(*) FILTER (WHERE hr = {hour})::int AS h{hour}" for hour in range(24)
    )
    return f"""
WITH keyed AS (
    SELECT {time_col} AS t, {key_expr} AS k
    FROM {table} WHERE {where}
),
ticks AS (
    SELECT min(t) AS tick_at
    FROM keyed
    GROUP BY COALESCE(k, t::text)
),
uniq AS (
    SELECT tick_at FROM ticks GROUP BY tick_at
),
ord AS (
    SELECT tick_at,
           extract(epoch FROM (tick_at - lag(tick_at) OVER (ORDER BY tick_at))) AS gap,
           extract(hour FROM tick_at AT TIME ZONE 'America/Denver')::int AS hr
    FROM uniq
)
SELECT
    (SELECT count(*)::int FROM keyed) AS raw_rows,
    count(*)::int AS tick_count,
    min(tick_at) AS first_tick,
    max(tick_at) AS last_tick,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY gap) AS median_gap,
    stddev_pop(gap) AS gap_sd,
    avg(gap) AS gap_mean,
{hours}
FROM ord
"""


def _missing_table(exc: BaseException) -> bool:
    return isinstance(exc, UndefinedTable) or getattr(exc, "sqlstate", None) == "42P01"


def _statement_timeout(exc: BaseException) -> bool:
    """True when Postgres cancelled the statement for ``statement_timeout``.

    The census stores ``skip_reason=statement_timeout``, not ``measure_failed``
    and not ``unverified_source``. A cold ``vision_scene_inventory`` scan that
    burns the 120s budget stays visible that way (Orion r2 on PR #4528).
    The dedicated ``observed_at`` index is the fix for that scan. This label
    remains so a later timeout is not folded into a generic failure.
    """
    return isinstance(exc, QueryCanceled) or getattr(exc, "sqlstate", None) == "57014"


def _missing_column(exc: BaseException) -> bool:
    return type(exc).__name__ == "UndefinedColumn" or getattr(exc, "sqlstate", None) == "42703"


def denver_window_end(instant: datetime) -> datetime:
    """America/Denver midnight of the day that contains ``instant``, as UTC."""
    local = instant.astimezone(DENVER)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.astimezone(timezone.utc)


def previous_denver_window_end(window_end: datetime) -> datetime:
    """The prior Denver midnight. Daylight-saving days are 23 or 25 hours."""
    local = window_end.astimezone(DENVER) - timedelta(days=1)
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.astimezone(timezone.utc)


_PREVIOUS_PHASE_SQL = """
SELECT last_event_phase, phase_carried_from
FROM rhythm_clock_measure
WHERE clock_id = %(clock_id)s AND window_end = %(window_end)s
"""


def _count_cell(row: Any) -> int:
    if isinstance(row, Mapping):
        return int(row["n"])
    return int(row[0])


def _empty_aggregate() -> dict[str, Any]:
    row: dict[str, Any] = {
        "raw_rows": 0,
        "tick_count": 0,
        "first_tick": None,
        "last_tick": None,
        "median_gap": None,
        "gap_sd": None,
        "gap_mean": None,
    }
    for hour in range(24):
        row[f"h{hour}"] = 0
    return row


def _aggregate_row(rows: list[Any]) -> tuple[Mapping[str, Any], int]:
    """The SQL returns one row. A driver that returns nothing is an empty census."""
    if not rows:
        return _empty_aggregate(), 0
    row = rows[0]
    if not isinstance(row, Mapping):
        raise TypeError("rhythm measure aggregate row must be a mapping")
    raw = int(row["raw_rows"]) if row.get("raw_rows") is not None else 0
    return row, raw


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


async def _previous_phase(
    conn: Any, clock_id: str, window_end: datetime
) -> tuple[float | None, datetime | None]:
    """Yesterday's phase and the window it was copied from, or ``(None, None)``.

    The lookup is the prior Denver midnight only. ``phase_carried_from`` on that
    row is the origin. A fresh yesterday uses that row's own ``window_end``.
    An origin more than ``PHASE_CARRY_MAX_DAYS`` Denver days before this window
    is not copied. A missing ``phase_carried_from`` column is not copied either:
    the pass would otherwise keep a phase it cannot age.
    """
    prev_end = previous_denver_window_end(window_end)
    try:
        cursor = await conn.execute(
            _PREVIOUS_PHASE_SQL,
            {"clock_id": clock_id, "window_end": prev_end},
        )
        rows = await cursor.fetchall()
    except Exception as exc:
        if _missing_column(exc):
            logger.info(
                "rhythm_measure_phase_carry_skipped clock_id=%s reason=phase_carried_from_absent",
                clock_id,
            )
            return None, None
        logger.info("rhythm_measure_previous_phase_unavailable clock_id=%s", clock_id)
        return None, None
    if not rows:
        return None, None
    row = rows[0]
    if isinstance(row, Mapping):
        value = row.get("last_event_phase")
        origin = row.get("phase_carried_from") or prev_end
    else:
        value = row[0]
        origin = row[1] if len(row) > 1 and row[1] is not None else prev_end
    if value is None:
        return None, None
    if not isinstance(origin, datetime):
        origin = prev_end
    if not carry_origin_allowed(origin, window_end):
        logger.info(
            "rhythm_measure_phase_carry_skipped clock_id=%s reason=older_than_%s_denver_days",
            clock_id,
            PHASE_CARRY_MAX_DAYS,
        )
        return None, None
    return float(value), origin


async def _measure_clock(
    conn: Any,
    entry: ClockEntry,
    start: datetime,
    end: datetime,
    load: int | None,
) -> tuple[int, RhythmClockMeasureV1]:
    cursor = await conn.execute(
        _source_sql(entry.source),
        {"window_start": start, "window_end": end},
    )
    rows = await cursor.fetchall()
    aggregate, raw_rows = _aggregate_row(rows)
    if int(aggregate.get("tick_count") or 0) > 0:
        previous, origin = await _previous_phase(conn, entry.id, end)
    else:
        previous, origin = None, None
    measured = measure_from_aggregate(aggregate, start, end, previous_phase=previous)
    carried_from = (
        origin
        if phase_was_carried(measured.spread, measured.last_event_phase, previous)
        else None
    )
    return raw_rows, RhythmClockMeasureV1(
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
        source_first_tick_at=measured.source_first_tick_at,
        source_coverage_sec=measured.source_coverage_sec,
        coverage_share=measured.coverage_share,
        partial_coverage=measured.partial_coverage,
        phase_carried_from=carried_from,
        burst=measured.burst,
        skip_reason=measured.skip_reason,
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
    *,
    omit_optional: set[str] | None = None,
) -> None:
    try:
        await upsert_measure(
            conn,
            _skip_row(entry, start, end, load, reason),
            omit_optional=omit_optional,
        )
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
    verdict = band_verdict(entry.band, entry.configured_sec, measure.median_tick_gap_sec, bool(measure.burst))
    if verdict is None:
        return None
    gap = measure.median_tick_gap_sec
    if verdict == "source_mismatch":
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
    logger.warning(
        "rhythm_band_alarm clock_id=%s band=%s median_tick_gap_sec=%s band_min_sec=%s band_max_sec=%s",
        entry.id,
        entry.band,
        gap,
        floor,
        ceiling,
    )
    return "band_alarm"


class _Hold:
    """Use one connection for every statement. Tests pass a fake this way."""

    def __init__(self, conn: Any) -> None:
        self.conn = conn

    async def __aenter__(self) -> Any:
        return self.conn

    async def __aexit__(self, *_args: object) -> bool:
        return False


class _BoundConn:
    """One checkout per statement. The timeout cannot outlive that statement."""

    def __init__(self, checkout: Any) -> None:
        self._checkout = checkout

    async def execute(self, sql: str, params: Any = None) -> Any:
        async with self._checkout() as conn:
            await conn.execute(f"SET statement_timeout = '{CLOCK_STATEMENT_TIMEOUT}'")
            try:
                return await conn.execute(sql, params)
            finally:
                await conn.execute("RESET statement_timeout")


async def run_rhythm_measure_once(
    conn: Any | None = None,
    registry: ClockRegistry | None = None,
    *,
    now: datetime | None = None,
    checkout: Any = None,
    retention_days: int = DEFAULT_RETENTION_DAYS,
) -> MeasurePass:
    """Measure every registry clock over the 14 days ending at Denver midnight.

    ``window_end`` is 00:00:00 America/Denver on the day that contains ``now``,
    stored in UTC. Two passes on that Denver day share the instant, so a
    restart updates the same row. ``checkout`` is a zero-arg async context
    manager factory (the pool's ``connection``). A bare ``conn`` is held open
    for each statement in turn, which is what the tests use.
    """
    if checkout is None:
        if conn is None:
            raise ValueError("rhythm measure needs a connection or a checkout")
        checkout = lambda: _Hold(conn)  # noqa: E731 - one-shot adapter for tests
    db = _BoundConn(checkout)
    started = time.perf_counter()
    registry = registry if registry is not None else load_clock_registry()
    instant = now if now is not None else datetime.now(timezone.utc)
    if instant.tzinfo is None or instant.tzinfo.utcoffset(instant) is None:
        raise ValueError("now must be timezone-aware")
    end = denver_window_end(instant)
    start = end - timedelta(days=WINDOW_DAYS)
    load, derivation = await _load_holds(db, start, end)
    written = 0
    skipped: list[str] = []
    reasons: dict[str, str] = {}
    band_alarms: list[str] = []
    source_mismatches: list[str] = []
    partial_coverage: list[str] = []
    peak_rows = 0
    omit_optional: set[str] = set()
    for entry in registry.clocks.values():
        if not _measurable(entry.source):
            skipped.append(entry.id)
            reasons[entry.id] = "unverified_source"
            logger.info("rhythm_measure_skip clock=%s reason=unverified_source", entry.id)
            await _write_skip(
                db, entry, start, end, load, "unverified_source", omit_optional=omit_optional
            )
            continue
        try:
            raw_rows, measure = await _measure_clock(db, entry, start, end, load)
            if raw_rows > peak_rows:
                peak_rows = raw_rows
        except Exception as exc:
            skipped.append(entry.id)
            if _missing_table(exc):
                reasons[entry.id] = "missing_table"
                logger.info(
                    "rhythm_measure_skip clock=%s reason=missing_table table=%s",
                    entry.id,
                    entry.source.table,
                )
            elif _statement_timeout(exc):
                reasons[entry.id] = "statement_timeout"
                logger.warning(
                    "rhythm_measure_skip clock=%s reason=statement_timeout table=%s timeout=%s",
                    entry.id,
                    entry.source.table,
                    CLOCK_STATEMENT_TIMEOUT,
                )
            else:
                reasons[entry.id] = "measure_failed"
                logger.exception(
                    "rhythm_measure_skip clock_id=%s reason=measure_failed",
                    entry.id,
                )
            await _write_skip(
                db, entry, start, end, load, reasons[entry.id], omit_optional=omit_optional
            )
            continue
        try:
            await upsert_measure(db, measure, omit_optional=omit_optional)
        except Exception:
            skipped.append(entry.id)
            reasons[entry.id] = "upsert_failed"
            logger.exception(
                "rhythm_measure_skip clock_id=%s reason=upsert_failed",
                entry.id,
            )
            await _write_skip(
                db, entry, start, end, load, "upsert_failed", omit_optional=omit_optional
            )
            continue
        if measure.skip_reason is not None:
            skipped.append(entry.id)
            reasons[entry.id] = measure.skip_reason
            logger.info(
                "rhythm_measure_skip clock=%s reason=%s table=%s",
                entry.id,
                measure.skip_reason,
                entry.source.table,
            )
            continue
        if measure.partial_coverage:
            partial_coverage.append(entry.id)
            logger.warning(
                "rhythm_partial_coverage clock_id=%s source_coverage_sec=%s "
                "window_length_sec=%s coverage_share=%.4f",
                entry.id,
                measure.source_coverage_sec,
                measure.window_length_sec,
                0.0 if measure.coverage_share is None else measure.coverage_share,
            )
        kind = _band_alarm(entry, measure)
        if kind == "band_alarm":
            band_alarms.append(entry.id)
        elif kind == "source_mismatch":
            source_mismatches.append(entry.id)
        written += 1
    if retention_days > 0:
        cutoff = instant - timedelta(days=retention_days)
        await prune_measures(db, cutoff)
        logger.info(
            "rhythm_measure_prune retention_days=%s cutoff=%s",
            retention_days,
            cutoff.isoformat(),
        )
    elapsed = time.perf_counter() - started
    logger.info(
        "rhythm_measure_pass written=%s skipped=%s load_holds_ge_10m=%s load_derivation=%s "
        "band_alarms=%s source_mismatches=%s partial_coverage=%s elapsed_sec=%.3f peak_rows=%s",
        written,
        len(skipped),
        load,
        derivation,
        len(band_alarms),
        len(source_mismatches),
        len(partial_coverage),
        elapsed,
        peak_rows,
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
        partial_coverage=tuple(partial_coverage),
        elapsed_sec=elapsed,
        peak_rows=peak_rows,
    )


class RhythmMeasureLoop:
    """One pass at startup, then every 24 hours, on the checkpointer pool.

    The pool is checked out per statement. A cancelled scan returns its
    connection before the next clock runs.
    """

    def __init__(self, pool: Any, *, interval_sec: float = MEASURE_INTERVAL_SEC,
                 now: Any = None, retention_days: int = DEFAULT_RETENTION_DAYS) -> None:
        self.pool = pool
        self.interval_sec = interval_sec
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.retention_days = retention_days
        self.passes = 0
        self.last: dict[str, Any] | None = None
        self.last_error: str | None = None

    async def tick(self) -> MeasurePass | None:
        try:
            result = await run_rhythm_measure_once(
                checkout=self.pool.connection,
                now=self.now(),
                retention_days=self.retention_days,
            )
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
            "partial_coverage": list(result.partial_coverage),
            "elapsed_sec": result.elapsed_sec,
            "peak_rows": result.peak_rows,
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
