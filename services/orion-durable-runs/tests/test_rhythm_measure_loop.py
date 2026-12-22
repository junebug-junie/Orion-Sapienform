"""Daily measure pass: one trailing 14-day window, one row per clock, null load when the wait table is absent."""

from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

UTC = timezone.utc
NOW = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)


def _aggregate_source(text: str, rows: list, params: dict) -> dict:
    """The one row Postgres would return. The fake never hands raw rows to the loop."""
    from orion.rhythm.measure import aggregate_fields, collapse_to_ticks

    time_match = re.search(r"SELECT (\w+) AS t,", text)
    key_match = re.search(r"NULLIF\(btrim\((\w+)::text\), ''\)", text)
    time_col = time_match.group(1) if time_match else None
    tick_key = key_match.group(1) if key_match else None
    times = []
    keys: list[str | None] = []
    for row in rows:
        if isinstance(row, dict):
            if time_col and time_col in row:
                stamp = row[time_col]
            else:
                stamp = next(value for key, value in row.items() if key != tick_key)
            key = row.get(tick_key) if tick_key else None
        else:
            stamp = row[0]
            key = row[1] if tick_key and len(row) > 1 else None
        times.append(stamp)
        keys.append(None if key is None else str(key))
    ticks = collapse_to_ticks(times, keys if tick_key else None)
    start = params.get("window_start")
    end = params.get("window_end")
    if start is not None and end is not None:
        ticks = [tick for tick in ticks if start <= tick < end]
    fields = aggregate_fields(ticks)
    fields["raw_rows"] = len(rows)
    return fields


def _registry():
    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource

    measured = ClockEntry(
        id="orion-mind.prime_tick",
        organ="prime",
        band=3,
        configured_sec=90.0,
        configured_from="const:test",
        source=MeasureSource(
            table="temporal_self_event",
            time_column="occurred_at",
            tick_key="source_ref",
            temporal_source_kind="prime_thought",
            filter_sql="source_kind = 'prime_thought'",
        ),
    )
    unverified = ClockEntry(
        id="orion-heartbeat.tick",
        organ="body",
        band=0,
        configured_sec=10.0,
        configured_from="HEARTBEAT_INTERVAL_SEC",
        source=MeasureSource(table="UNVERIFIED", time_column="UNVERIFIED"),
        notes="UNVERIFIED table",
    )
    return ClockRegistry(
        clocks={"orion-mind.prime_tick": measured, "orion-heartbeat.tick": unverified},
        exemptions={},
    )


class _Cursor:
    def __init__(self, rows):
        self._rows = rows

    async def fetchall(self):
        return self._rows

    async def fetchone(self):
        return self._rows[0] if self._rows else None


class _UndefinedColumn(Exception):
    sqlstate = "42703"


class FakeConn:
    def __init__(
        self,
        *,
        gpu_rows=None,
        gpu_error=None,
        by_table=None,
        fail_insert_clocks=None,
        missing_optional_columns=False,
        previous_row=None,
    ):
        self.gpu_rows = gpu_rows
        self.gpu_error = gpu_error
        self.by_table = by_table
        self.fail_insert_clocks = set(fail_insert_clocks or ())
        self.missing_optional_columns = missing_optional_columns
        self.previous_row = previous_row
        self._insert_failed: set[str] = set()
        self.calls: list[tuple[str, object]] = []
        self.inserts: list[dict] = []

    async def execute(self, sql, params=None):
        text = str(sql)
        self.calls.append((text, params))
        stripped = text.lstrip()
        if stripped.startswith("SET ") or stripped.startswith("RESET "):
            return _Cursor([])
        if "DELETE FROM rhythm_clock_measure" in text:
            return _Cursor([])
        if "gpu_pool_events" in text:
            if self.gpu_error is not None:
                raise self.gpu_error
            return _Cursor(self.gpu_rows or [{"n": 0}])
        if "INSERT INTO rhythm_clock_measure" in text:
            if self.missing_optional_columns and "source_first_tick_at" in text:
                raise _UndefinedColumn('column "source_first_tick_at" of relation does not exist')
            clock_id = (params or {}).get("clock_id")
            if clock_id in self.fail_insert_clocks and clock_id not in self._insert_failed:
                self._insert_failed.add(clock_id)
                raise RuntimeError(f"insert failed for {clock_id}")
            self.inserts.append(dict(params))
            return _Cursor([])
        if "phase_carried_from" in text and "last_event_phase" in text:
            if self.missing_optional_columns:
                raise _UndefinedColumn('column "phase_carried_from" of relation does not exist')
            return _Cursor([self.previous_row] if self.previous_row else [])
        if "percentile_cont" in text:
            return _Cursor([_aggregate_source(text, self._source_rows(text), params or {})])
        if self.by_table is not None:
            return _Cursor([])
        return _Cursor([])

    def _source_rows(self, text: str):
        if self.by_table is not None:
            for table, rows in self.by_table.items():
                if f"FROM {table} " in text or text.rstrip().endswith(f"FROM {table}"):
                    return rows
            return []
        return [
            {"occurred_at": NOW - timedelta(days=2), "source_ref": "a"},
            {"occurred_at": NOW - timedelta(days=1), "source_ref": "b"},
            {"occurred_at": NOW - timedelta(days=1), "source_ref": "b"},
        ]


def test_missing_gpu_table_stores_null_load_and_skips_unverified():
    import asyncio

    from psycopg.errors import UndefinedTable

    from app.rhythm_measure_loop import WINDOW_DAYS, denver_window_end, run_rhythm_measure_once

    conn = FakeConn(gpu_error=UndefinedTable("relation gpu_pool_events does not exist"))
    result = asyncio.run(run_rhythm_measure_once(conn, _registry(), now=NOW))

    assert result.load_holds_ge_10m is None
    assert result.load_derivation is None
    assert result.written == 1
    assert "orion-heartbeat.tick" in result.skipped
    assert result.skipped_reasons["orion-heartbeat.tick"] == "unverified_source"
    assert len(conn.inserts) == 2
    row = next(item for item in conn.inserts if item["clock_id"] == "orion-mind.prime_tick")
    skip = next(item for item in conn.inserts if item["clock_id"] == "orion-heartbeat.tick")
    assert row["load_holds_ge_10m"] is None
    assert row["burst"] is False
    assert row["tick_count"] == 2
    assert row["skip_reason"] is None
    assert skip["skip_reason"] == "unverified_source"
    assert skip["tick_count"] == 0
    assert skip["burst"] is True
    assert skip["rate_period_sec"] is None
    assert skip["median_tick_gap_sec"] is None
    assert skip["spread"] is None
    assert skip["last_event_phase"] is None
    assert skip["load_holds_ge_10m"] is None
    assert skip["window_end"] == row["window_end"]
    insert_sql = next(sql for sql, _params in conn.calls if "INSERT INTO rhythm_clock_measure" in sql)
    assert "skip_reason" in insert_sql
    day = denver_window_end(NOW)
    assert row["window_start"] == day - timedelta(days=WINDOW_DAYS)
    assert row["window_end"] == day
    assert row["rate_period_sec"] == pytest.approx(WINDOW_DAYS * 86400 / 2)
    source_sql, source_params = next(call for call in conn.calls if "temporal_self_event" in call[0])
    assert "source_kind = 'prime_thought'" in source_sql
    assert "source_ref" in source_sql
    assert source_params["window_start"] == day - timedelta(days=WINDOW_DAYS)
    assert source_params["window_end"] == day
    assert all("UNVERIFIED" not in sql for sql, _params in conn.calls)


def test_bad_timestamps_on_one_clock_do_not_block_later_clocks(caplog):
    import asyncio
    import logging

    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource

    from app.rhythm_measure_loop import run_rhythm_measure_once

    caplog.set_level(logging.ERROR)
    bad = ClockEntry(
        id="orion-equilibrium-service.metacog_tick",
        organ="metacognition",
        band=0,
        configured_sec=30.0,
        configured_from="const:test",
        source=MeasureSource(table="orion_metacog", time_column="timestamp"),
    )
    good = ClockEntry(
        id="orion-mind.prime_tick",
        organ="prime",
        band=3,
        configured_sec=90.0,
        configured_from="const:test",
        source=MeasureSource(
            table="temporal_self_event",
            time_column="occurred_at",
            tick_key="source_ref",
        ),
    )
    registry = ClockRegistry(clocks={bad.id: bad, good.id: good}, exemptions={})
    conn = FakeConn(
        by_table={
            "orion_metacog": [
                {"timestamp": "2026-12-01T00:00:00Z"},
                {"timestamp": "not-a-timestamp"},
            ],
            "temporal_self_event": [
                {"occurred_at": NOW - timedelta(days=2), "source_ref": "a"},
                {"occurred_at": NOW - timedelta(days=1), "source_ref": "b"},
            ],
        }
    )
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    assert result.written == 1
    assert result.skipped == ("orion-equilibrium-service.metacog_tick",)
    assert result.skipped_reasons == {"orion-equilibrium-service.metacog_tick": "measure_failed"}
    assert [row["clock_id"] for row in conn.inserts] == [
        "orion-equilibrium-service.metacog_tick",
        "orion-mind.prime_tick",
    ]
    assert conn.inserts[0]["skip_reason"] == "measure_failed"
    assert conn.inserts[0]["tick_count"] == 0
    assert conn.inserts[0]["burst"] is True
    assert conn.inserts[1]["tick_count"] == 2
    assert conn.inserts[1]["skip_reason"] is None
    assert "clock_id=orion-equilibrium-service.metacog_tick" in caplog.text
    assert "measure_failed" in caplog.text


def test_statement_timeout_skip_is_distinct(caplog):
    """A cancelled statement is statement_timeout, not unverified or measure_failed."""
    import asyncio
    import logging

    from psycopg.errors import QueryCanceled

    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource

    from app.rhythm_measure_loop import run_rhythm_measure_once

    timed_out = ClockEntry(
        id="orion-vision-window.scene_inventory",
        organ="vision",
        band=0,
        configured_sec=4.0,
        configured_from="const:test",
        source=MeasureSource(table="vision_scene_inventory", time_column="observed_at"),
    )
    good = ClockEntry(
        id="orion-mind.prime_tick",
        organ="prime",
        band=3,
        configured_sec=90.0,
        configured_from="const:test",
        source=MeasureSource(
            table="temporal_self_event",
            time_column="occurred_at",
            tick_key="source_ref",
        ),
    )
    registry = ClockRegistry(clocks={timed_out.id: timed_out, good.id: good}, exemptions={})

    class Conn(FakeConn):
        async def execute(self, sql, params=None):
            if "vision_scene_inventory" in str(sql) and "INSERT" not in str(sql):
                raise QueryCanceled("canceling statement due to statement timeout")
            return await FakeConn.execute(self, sql, params)

    caplog.set_level(logging.WARNING)
    conn = Conn(
        by_table={
            "temporal_self_event": [
                {"occurred_at": NOW - timedelta(days=2), "source_ref": "a"},
                {"occurred_at": NOW - timedelta(days=1), "source_ref": "b"},
            ],
        }
    )
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))
    assert result.written == 1
    assert result.skipped_reasons[timed_out.id] == "statement_timeout"
    assert timed_out.id in result.skipped
    assert conn.inserts[0]["skip_reason"] == "statement_timeout"
    assert "statement_timeout" in caplog.text
    assert "unverified_source" not in result.skipped_reasons.get(timed_out.id, "")
    assert result.skipped_reasons.get(good.id) is None


def _band_clock(clock_id: str, band: int, *, configured_sec: float | None = 90.0):
    from orion.rhythm.registry import ClockEntry, MeasureSource

    return ClockEntry(
        id=clock_id,
        organ="prime",
        band=band,
        configured_sec=configured_sec,
        configured_from="const:test",
        source=MeasureSource(table="temporal_self_event", time_column="occurred_at"),
    )


def test_failed_upsert_on_one_clock_does_not_stop_later_clocks(caplog):
    import asyncio
    import logging

    from orion.rhythm.registry import ClockRegistry

    from app.rhythm_measure_loop import run_rhythm_measure_once

    caplog.set_level(logging.ERROR)
    first = _band_clock("orion-mind.prime_tick", 3)
    second = _band_clock("orion-mind.day_letter", 4)
    registry = ClockRegistry(clocks={first.id: first, second.id: second}, exemptions={})
    conn = FakeConn(fail_insert_clocks={first.id})
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    assert result.written == 1
    assert result.skipped == (first.id,)
    assert result.skipped_reasons == {first.id: "upsert_failed"}
    assert [row["clock_id"] for row in conn.inserts] == [first.id, second.id]
    assert conn.inserts[0]["skip_reason"] == "upsert_failed"
    assert conn.inserts[0]["tick_count"] == 0
    assert conn.inserts[0]["burst"] is True
    assert conn.inserts[1]["skip_reason"] is None
    assert f"clock_id={first.id}" in caplog.text
    assert "upsert_failed" in caplog.text
    assert "measure_failed" not in caplog.text


def test_same_denver_day_shares_one_window_end():
    import asyncio
    from zoneinfo import ZoneInfo

    from app.rhythm_measure_loop import WINDOW_DAYS, denver_window_end, run_rhythm_measure_once

    denver = ZoneInfo("America/Denver")
    morning = datetime(2026, 12, 5, 8, 0, tzinfo=denver)
    evening = datetime(2026, 12, 5, 22, 0, tzinfo=denver)
    # 06:30 UTC on the next calendar date is still the evening of the Denver day.
    before_utc_date_rolls_the_denver_day = datetime(2026, 12, 6, 6, 30, tzinfo=UTC)
    early = asyncio.run(run_rhythm_measure_once(FakeConn(), _registry(), now=morning))
    late = asyncio.run(run_rhythm_measure_once(FakeConn(), _registry(), now=evening))
    still = asyncio.run(
        run_rhythm_measure_once(FakeConn(), _registry(), now=before_utc_date_rolls_the_denver_day)
    )
    nxt = asyncio.run(
        run_rhythm_measure_once(
            FakeConn(),
            _registry(),
            now=datetime(2026, 12, 6, 0, 30, tzinfo=denver),
        )
    )

    end = denver_window_end(morning)
    assert early.window_end == late.window_end == still.window_end == end
    assert early.window_start == late.window_start == end - timedelta(days=WINDOW_DAYS)
    assert nxt.window_end == denver_window_end(datetime(2026, 12, 6, 0, 30, tzinfo=denver))
    assert nxt.window_end != end


def test_median_gap_above_band_ceiling_logs_alarm_when_rate_does_not(caplog):
    import asyncio
    import logging

    from orion.rhythm.registry import ClockRegistry

    from app.rhythm_measure_loop import BAND_MAX_SEC, WINDOW_DAYS, denver_window_end, run_rhythm_measure_once

    caplog.set_level(logging.WARNING)
    end = denver_window_end(NOW)
    start = end - timedelta(days=WINDOW_DAYS)
    step = ((end - timedelta(seconds=1)) - start) / 27
    ticks = [{"occurred_at": start + step * i} for i in range(28)]
    # Median sits just above the band ceiling and under 10x this poll, so the
    # alarm is the band, not a source mismatch.
    clock = _band_clock("orion-mind.prime_tick", 3, configured_sec=10000.0)
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})
    conn = FakeConn(by_table={"temporal_self_event": ticks})
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    row = conn.inserts[0]
    ceiling = BAND_MAX_SEC[3]
    assert result.written == 1
    assert row["rate_period_sec"] <= ceiling
    assert row["median_tick_gap_sec"] > ceiling
    assert result.band_alarms == ("orion-mind.prime_tick",)
    assert result.source_mismatches == ()
    assert "rhythm_band_alarm clock_id=orion-mind.prime_tick" in caplog.text
    assert "band=3" in caplog.text
    assert "median_tick_gap_sec=" in caplog.text
    assert "band_min_sec=" in caplog.text
    assert "rate_period_sec=" not in caplog.text
    assert "rhythm_source_mismatch" not in caplog.text


def test_median_gap_inside_band_does_not_alarm(caplog):
    import asyncio
    import logging

    from orion.rhythm.registry import ClockRegistry

    from app.rhythm_measure_loop import BAND_MAX_SEC, BAND_MIN_SEC, denver_window_end, run_rhythm_measure_once

    caplog.set_level(logging.WARNING)
    end = denver_window_end(NOW)
    ticks = [
        {"occurred_at": end - timedelta(hours=6)},
        {"occurred_at": end - timedelta(hours=3)},
    ]
    clock = _band_clock("orion-mind.prime_tick", 3, configured_sec=2000.0)
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})
    conn = FakeConn(by_table={"temporal_self_event": ticks})
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    row = conn.inserts[0]
    assert result.written == 1
    assert result.skipped == ()
    assert result.band_alarms == ()
    assert result.source_mismatches == ()
    assert row["rate_period_sec"] > BAND_MAX_SEC[3]
    assert BAND_MIN_SEC[3] <= row["median_tick_gap_sec"] <= BAND_MAX_SEC[3]
    assert "rhythm_band_alarm" not in caplog.text
    assert "rhythm_source_mismatch" not in caplog.text


def test_load_count_is_copied_onto_the_measure_row():
    import asyncio

    from app.rhythm_measure_loop import run_rhythm_measure_once

    conn = FakeConn(gpu_rows=[{"n": 4}])
    result = asyncio.run(run_rhythm_measure_once(conn, _registry(), now=NOW))

    assert result.load_holds_ge_10m == 4
    assert result.load_derivation == "waited_ms"
    assert conn.inserts[0]["load_holds_ge_10m"] == 4
    load_sql = next(sql for sql, _params in conn.calls if "gpu_pool_events" in sql)
    assert "waited_ms" in load_sql
    assert ">= %(wait_ms)s" in load_sql


def test_read_latest_returns_null_for_a_clock_with_no_row():
    import asyncio

    from orion.rhythm.store import read_latest
    from orion.schemas.rhythm import RhythmClockMeasureV1

    start = NOW - timedelta(days=14)
    shares = [0.0] * 24
    shares[10] = 1.0
    measure = RhythmClockMeasureV1(
        clock_id="orion-mind.prime_tick",
        window_start=start,
        window_end=NOW,
        window_length_sec=(NOW - start).total_seconds(),
        tick_count=2,
        rate_period_sec=100.0,
        median_tick_gap_sec=80.0,
        spread=0.2,
        active_day_share=1 / 24,
        hourly_tick_shares=shares,
        last_event_phase=0.5,
        load_holds_ge_10m=None,
        burst=False,
    )
    row = {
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
        "load_holds_ge_10m": None,
        "burst": False,
        "skip_reason": None,
    }

    class Conn:
        async def execute(self, sql, params=None):
            assert "DISTINCT ON (clock_id)" in str(sql)
            assert "skip_reason" in str(sql)
            assert params["clock_ids"] == ["orion-mind.prime_tick", "orion-heartbeat.tick"]
            return _Cursor([row])

    found = asyncio.run(read_latest(Conn(), ["orion-mind.prime_tick", "orion-heartbeat.tick"]))
    assert found["orion-heartbeat.tick"] is None
    assert found["orion-mind.prime_tick"]["rate_period_sec"] == 100.0
    assert found["orion-mind.prime_tick"]["load_holds_ge_10m"] is None
    assert found["orion-mind.prime_tick"]["skip_reason"] is None


def test_real_registry_sources_are_safe_to_query():
    from app.rhythm_measure_loop import _measurable, _source_sql
    from orion.rhythm.registry import load_clock_registry

    registry = load_clock_registry()
    measurable = 0
    for entry in registry.clocks.values():
        if not _measurable(entry.source):
            continue
        sql = _source_sql(entry.source)
        assert entry.source.table in sql
        assert entry.source.time_column in sql
        assert "GROUP BY COALESCE" in sql
        assert "percentile_cont" in sql
        assert "AS raw_rows" in sql
        if entry.source.table == "temporal_self_event":
            assert entry.source.tick_key in sql
        measurable += 1
    assert measurable > 0


def _composable(sql: str) -> str:
    """Run ``sql`` through psycopg's own placeholder parser, without a database.

    This is the same code path ``conn.execute(sql, params)`` takes before a
    statement is sent, so it raises the real error for a bad placeholder.
    """

    from psycopg._queries import PostgresQuery
    from psycopg._transformer import Transformer

    query = PostgresQuery(Transformer())
    query.convert(sql, {"window_start": 1, "window_end": 2})
    return query.query.decode()


def test_every_registry_filter_survives_psycopg_placeholders():
    """#5048: a clock filter with a literal ``%`` never reached Postgres.

    ``clocks.yaml`` keeps plain SQL. The measure pass passes params, so psycopg
    parses every ``%x`` in the composed query as a placeholder and raised
    ``only '%s', '%b', '%t' are allowed as placeholders, got '%'`` for
    ``run_id LIKE 'reminiscence-%'``. The pass stored ``skip_reason=measure_failed``
    for that one clock while the other new clocks measured.
    """

    from app.rhythm_measure_loop import _measurable, _source_sql
    from orion.rhythm.registry import load_clock_registry

    registry = load_clock_registry()
    for entry in registry.clocks.values():
        if not _measurable(entry.source):
            continue
        composed = _composable(_source_sql(entry.source))
        if entry.source.filter_sql and "%" in entry.source.filter_sql:
            # The doubled percent is the escape, not a changed filter: what
            # Postgres runs holds the plain SQL the registry says.
            # Do not count these filters. A later clock with a real percent
            # in its filter must pass this same check.
            assert f"AND ({entry.source.filter_sql})" in composed


def test_percent_filter_is_escaped_once_and_means_the_same_query():
    from app.rhythm_measure_loop import _percent_for_psycopg, _source_sql
    from orion.rhythm.registry import MeasureSource

    source = MeasureSource(
        table="durable_admission_runs",
        time_column="created_at",
        filter_sql="run_id LIKE 'reminiscence-%'",
    )
    assert _percent_for_psycopg(source.filter_sql) == "run_id LIKE 'reminiscence-%%'"
    composed = _composable(_source_sql(source))
    assert "AND (run_id LIKE 'reminiscence-%')" in composed
    # A filter with no percent is untouched, and a named placeholder stays one.
    assert _percent_for_psycopg("source_kind = 'prime_thought'") == "source_kind = 'prime_thought'"
    assert "$1" in composed and "%(window_start)s" not in composed


def test_measure_interval_is_one_day_and_lifespan_starts_it():
    import inspect

    from app import main
    from app.rhythm_measure_loop import MEASURE_INTERVAL_SEC
    from app.settings import Settings

    assert MEASURE_INTERVAL_SEC == 86400
    source = inspect.getsource(main.lifespan)
    assert "RhythmMeasureLoop" in source
    assert "rhythm_measure_enabled" in source
    field = Settings.model_fields["rhythm_measure_enabled"]
    assert field.default is False
    assert field.alias == "RHYTHM_MEASURE_ENABLED"
    example = (SERVICE_ROOT / ".env_example").read_text(encoding="utf-8")
    compose = (SERVICE_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dockerfile = (SERVICE_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "RHYTHM_MEASURE_ENABLED=true" in example  # live since 2026-12-06; the example matches live
    assert "RHYTHM_MEASURE_RETENTION_DAYS=180" in example
    assert "RHYTHM_MEASURE_ENABLED=${RHYTHM_MEASURE_ENABLED:-false}" in compose
    assert "RHYTHM_MEASURE_RETENTION_DAYS=${RHYTHM_MEASURE_RETENTION_DAYS:-180}" in compose
    retention = Settings.model_fields["rhythm_measure_retention_days"]
    assert retention.default == 180
    # A replay reads the clock measures beside the chronicle, so neither may be deleted first (issue #5129).
    assert Settings.model_fields["temporal_self_event_retention_days"].default == 180
    assert "TEMPORAL_SELF_EVENT_RETENTION_DAYS=180" in example
    assert "TEMPORAL_SELF_EVENT_RETENTION_DAYS=${TEMPORAL_SELF_EVENT_RETENTION_DAYS:-180}" in compose
    assert retention.alias == "RHYTHM_MEASURE_RETENTION_DAYS"
    assert "COPY config/rhythm /app/config/rhythm" in dockerfile
    emit = Settings.model_fields["rhythm_census_emit_enabled"]
    assert emit.default is False
    assert emit.alias == "RHYTHM_CENSUS_EMIT_ENABLED"
    assert "RHYTHM_CENSUS_EMIT_ENABLED=true" in example  # on live 2026-12-09 (#4564)
    assert "RHYTHM_CENSUS_EMIT_ENABLED=${RHYTHM_CENSUS_EMIT_ENABLED:-false}" in compose
    chronicle = inspect.getsource(main._build_chronicle)
    assert '("rhythm_measure", s.rhythm_census_emit_enabled)' in chronicle


def test_census_emit_off_does_not_read_rhythm_measure():
    """Flag off excludes the kind, so the chronicle never inserts that event."""
    import asyncio
    from app.temporal_self_sources import SourceReader

    class Conn:
        def __init__(self) -> None:
            self.sql: list[str] = []

        def transaction(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args: object) -> bool:
            return False

        async def execute(self, sql, params=None):
            self.sql.append(str(sql))
            if "to_regclass" in str(sql):
                return _Cursor([{"present": True}])
            return _Cursor([])

    class Pool:
        def __init__(self) -> None:
            self.conn = Conn()

        def connection(self):
            return self.conn

    lo = NOW - timedelta(hours=1)
    off = Pool()
    ticks, events = asyncio.run(
        SourceReader(off, "America/Denver", exclude_kinds=("rhythm_measure",)).read(
            lo, NOW, ticks=False, kinds=["rhythm_measure"],
        )
    )
    assert ticks == [] and events == []
    assert not any("rhythm_clock_measure" in sql for sql in off.conn.sql)

    on = Pool()
    asyncio.run(
        SourceReader(on, "America/Denver").read(lo, NOW, ticks=False, kinds=["rhythm_measure"])
    )
    assert any("rhythm_clock_measure" in sql for sql in on.conn.sql)


def test_clock_routes_ignore_the_measure_kill_switch():
    import inspect

    from app import rhythm_routes

    assert "rhythm_measure_enabled" not in inspect.getsource(rhythm_routes)


def test_config_root_finds_rhythm_next_to_gpu_pool(tmp_path: Path):
    from app.rhythm_measure_loop import config_root_from

    config = tmp_path / "config"
    config.mkdir()
    (config / "gpu_pool.yaml").write_text("classes: {}\n", encoding="utf-8")
    (config / "rhythm").mkdir()
    (config / "rhythm" / "clocks.yaml").write_text("clocks: {}\n", encoding="utf-8")
    start = tmp_path / "services" / "orion-durable-runs" / "app" / "rhythm_measure_loop.py"
    start.parent.mkdir(parents=True)
    start.write_text("#\n", encoding="utf-8")

    root = config_root_from(start)

    assert root == tmp_path
    assert (root / "config" / "gpu_pool.yaml").is_file()
    assert (root / "config" / "rhythm" / "clocks.yaml").is_file()


def test_config_root_refuses_gpu_pool_without_rhythm(tmp_path: Path):
    from app.rhythm_measure_loop import config_root_from

    config = tmp_path / "config"
    config.mkdir()
    (config / "gpu_pool.yaml").write_text("classes: {}\n", encoding="utf-8")
    start = tmp_path / "app" / "mod.py"
    start.parent.mkdir()
    start.write_text("#\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="clocks.yaml"):
        config_root_from(start)


def test_median_below_band_floor_logs_alarm(caplog):
    import asyncio
    import logging

    from orion.rhythm.registry import ClockRegistry

    from app.rhythm_measure_loop import BAND_MIN_SEC, denver_window_end, run_rhythm_measure_once

    caplog.set_level(logging.WARNING)
    end = denver_window_end(NOW)
    ticks = [
        {"occurred_at": end - timedelta(minutes=60)},
        {"occurred_at": end - timedelta(minutes=30)},
    ]
    clock = _band_clock("orion-mind.prime_tick", 3, configured_sec=300.0)
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})
    conn = FakeConn(by_table={"temporal_self_event": ticks})
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    gap = conn.inserts[0]["median_tick_gap_sec"]
    assert gap < BAND_MIN_SEC[3]
    assert gap <= 10 * 300.0
    assert result.band_alarms == ("orion-mind.prime_tick",)
    assert result.source_mismatches == ()
    assert "rhythm_band_alarm clock_id=orion-mind.prime_tick" in caplog.text
    assert "rhythm_source_mismatch" not in caplog.text


def test_gap_far_above_configured_period_is_source_mismatch(caplog):
    import asyncio
    import logging

    from orion.rhythm.registry import ClockRegistry

    from app.rhythm_measure_loop import denver_window_end, run_rhythm_measure_once

    caplog.set_level(logging.WARNING)
    end = denver_window_end(NOW)
    ticks = [
        {"occurred_at": end - timedelta(days=2)},
        {"occurred_at": end - timedelta(days=1)},
    ]
    clock = _band_clock("orion-mind.prime_tick", 3, configured_sec=90.0)
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})
    conn = FakeConn(by_table={"temporal_self_event": ticks})
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    assert conn.inserts[0]["median_tick_gap_sec"] > 10 * 90.0
    assert result.source_mismatches == ("orion-mind.prime_tick",)
    assert result.band_alarms == ()
    assert "rhythm_source_mismatch clock_id=orion-mind.prime_tick" in caplog.text
    assert "configured_sec=90" in caplog.text
    assert "rhythm_band_alarm" not in caplog.text


def test_event_driven_clock_skips_band_alarm(caplog):
    import asyncio
    import logging

    from orion.rhythm.registry import ClockRegistry

    from app.rhythm_measure_loop import denver_window_end, run_rhythm_measure_once

    caplog.set_level(logging.WARNING)
    end = denver_window_end(NOW)
    ticks = [
        {"occurred_at": end - timedelta(days=2)},
        {"occurred_at": end - timedelta(days=1)},
    ]
    clock = _band_clock("orion-hub.chat_turn", 2, configured_sec=None)
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})
    conn = FakeConn(by_table={"temporal_self_event": ticks})
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    assert result.written == 1
    assert result.band_alarms == ()
    assert result.source_mismatches == ()
    assert "rhythm_band_alarm" not in caplog.text
    assert "rhythm_source_mismatch" not in caplog.text


def test_missing_waited_ms_falls_back_to_admit_join(caplog):
    import asyncio
    import logging

    from app.rhythm_measure_loop import run_rhythm_measure_once

    caplog.set_level(logging.INFO)

    class Conn(FakeConn):
        async def execute(self, sql, params=None):
            if "waited_ms" in str(sql):
                missing = RuntimeError("column waited_ms does not exist")
                missing.sqlstate = "42703"
                raise missing
            return await FakeConn.execute(self, sql, params)

    conn = Conn(gpu_rows=[{"n": 2}])
    result = asyncio.run(run_rhythm_measure_once(conn, _registry(), now=NOW))

    assert result.load_holds_ge_10m == 2
    assert result.load_derivation == "admit_join"
    assert "load_derivation=admit_join" in caplog.text
    assert any("wait_sec" in sql for sql, _params in conn.calls)


def test_health_records_skip_reasons():
    import asyncio

    from psycopg.errors import UndefinedTable

    from app.rhythm_measure_loop import RhythmMeasureLoop, denver_window_end

    end = denver_window_end(NOW)

    class Pool:
        def __init__(self, conn):
            self.conn = conn

        def connection(self):
            conn = self.conn

            class _CM:
                async def __aenter__(self):
                    return conn

                async def __aexit__(self, *args):
                    return False

            return _CM()

    class Conn(FakeConn):
        def __init__(self):
            super().__init__(
                by_table={
                    # Band 4 daily clock (86400 s gap -> inside band, no alarm, short coverage).
                    "world_pulse_run": [
                        {"created_at": end - timedelta(days=2)},
                        {"created_at": end - timedelta(days=1)},
                    ],
                }
            )

        async def execute(self, sql, params=None):
            if "memory_page_fold_guard" in str(sql):
                raise UndefinedTable("relation memory_page_fold_guard does not exist")
            return await FakeConn.execute(self, sql, params)

    conn = Conn()
    loop = RhythmMeasureLoop(Pool(conn), now=lambda: NOW)
    asyncio.run(loop.tick())

    last = loop.health()["last"]
    reasons = last["skipped_reasons"]
    assert reasons["orion-heartbeat.tick"] == "unverified_source"
    assert reasons["orion-mind.prime_tick"] == "unverified_source"
    assert reasons["orion-durable-runs.core_page_fold"] == "missing_table"
    assert reasons["orion-durable-runs.physiology"] == "no_rows"
    assert last["written"] > 0
    assert last["band_alarms"] == []
    assert last["source_mismatches"] == []
    assert last["partial_coverage"] == ["orion-actions.daily_pulse"]
    heartbeat = next(row for row in conn.inserts if row["clock_id"] == "orion-heartbeat.tick")
    assert heartbeat["skip_reason"] == "unverified_source"
    assert heartbeat["tick_count"] == 0
    assert heartbeat["burst"] is True
    folded = next(row for row in conn.inserts if row["clock_id"] == "orion-durable-runs.core_page_fold")
    assert folded["skip_reason"] == "missing_table"
    assert folded["tick_count"] == 0
    assert folded["burst"] is True
    empty_table = next(row for row in conn.inserts if row["clock_id"] == "orion-durable-runs.physiology")
    assert empty_table["skip_reason"] == "no_rows"
    assert empty_table["tick_count"] == 0
    assert empty_table["burst"] is True


def test_later_pass_clears_skip_reason():
    import asyncio

    from psycopg.errors import UndefinedTable

    from orion.rhythm.registry import ClockRegistry

    from app.rhythm_measure_loop import run_rhythm_measure_once

    clock = _band_clock("orion-mind.prime_tick", 3, configured_sec=90.0)
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})

    class Conn(FakeConn):
        def __init__(self):
            super().__init__()
            self.missing = True

        async def execute(self, sql, params=None):
            text = str(sql)
            if self.missing and "temporal_self_event" in text and "INSERT" not in text:
                raise UndefinedTable("relation temporal_self_event does not exist")
            return await FakeConn.execute(self, sql, params)

    conn = Conn()
    first = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))
    assert first.skipped_reasons[clock.id] == "missing_table"
    assert conn.inserts[-1]["skip_reason"] == "missing_table"
    assert conn.inserts[-1]["tick_count"] == 0
    assert conn.inserts[-1]["burst"] is True

    conn.missing = False
    second = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))
    assert second.written == 1
    assert clock.id not in second.skipped_reasons
    assert conn.inserts[-1]["skip_reason"] is None
    assert conn.inserts[-1]["tick_count"] >= 2
    assert conn.inserts[-1]["burst"] is False


def test_same_correlation_id_at_two_times_is_one_tick():
    import asyncio

    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource

    from app.rhythm_measure_loop import denver_window_end, run_rhythm_measure_once

    end = denver_window_end(NOW)
    clock = ClockEntry(
        id="orion-mind.prime_tick",
        organ="prime",
        band=3,
        configured_sec=90.0,
        configured_from="const:test",
        source=MeasureSource(
            table="temporal_self_event",
            time_column="occurred_at",
            tick_key="correlation_id",
            temporal_source_kind="prime_thought",
            filter_sql="source_kind = 'prime_thought'",
        ),
    )
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})
    conn = FakeConn(
        by_table={
            "temporal_self_event": [
                {"occurred_at": end - timedelta(hours=5), "correlation_id": "turn-1"},
                {"occurred_at": end - timedelta(hours=4), "correlation_id": "turn-1"},
                {"occurred_at": end - timedelta(hours=1), "correlation_id": "turn-2"},
            ]
        }
    )
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW, retention_days=0))
    row = conn.inserts[0]
    assert result.written == 1
    assert row["tick_count"] == 2
    assert result.peak_rows == 3
    assert result.elapsed_sec >= 0
    source_sql = next(sql for sql, _params in conn.calls if "percentile_cont" in sql)
    assert "GROUP BY COALESCE" in source_sql
    assert "correlation_id" in source_sql


def test_retention_deletes_windows_older_than_the_setting():
    import asyncio

    from app.rhythm_measure_loop import run_rhythm_measure_once

    kept = FakeConn()
    asyncio.run(run_rhythm_measure_once(kept, _registry(), now=NOW, retention_days=0))
    assert not any("DELETE FROM rhythm_clock_measure" in sql for sql, _params in kept.calls)

    pruned = FakeConn()
    asyncio.run(run_rhythm_measure_once(pruned, _registry(), now=NOW, retention_days=30))
    delete = next(params for sql, params in pruned.calls if "DELETE FROM rhythm_clock_measure" in sql)
    assert delete["cutoff"] == NOW - timedelta(days=30)
    kinds = [
        "insert" if "INSERT INTO rhythm_clock_measure" in sql
        else "delete" if "DELETE FROM rhythm_clock_measure" in sql
        else ""
        for sql, _params in pruned.calls
    ]
    kinds = [kind for kind in kinds if kind]
    assert "insert" in kinds and kinds[-1] == "delete"
    assert kinds.index("delete") > kinds.index("insert")


def test_each_statement_checks_out_its_own_pool_connection():
    import asyncio

    from orion.rhythm.registry import ClockRegistry

    class Pool:
        def __init__(self, conn):
            self.conn = conn
            self.depth = 0
            self.max_depth = 0
            self.checkouts = 0

        def connection(self):
            pool = self

            class _CM:
                async def __aenter__(self):
                    pool.depth += 1
                    pool.max_depth = max(pool.max_depth, pool.depth)
                    pool.checkouts += 1
                    return pool.conn

                async def __aexit__(self, *_args):
                    pool.depth -= 1
                    return False

            return _CM()

    from app.rhythm_measure_loop import denver_window_end

    end = denver_window_end(NOW)
    clock = _band_clock("orion-mind.prime_tick", 3)
    registry = ClockRegistry(clocks={clock.id: clock}, exemptions={})
    conn = FakeConn(by_table={"temporal_self_event": [
        {"occurred_at": end - timedelta(hours=3)},
        {"occurred_at": end - timedelta(hours=1)},
    ]})
    pool = Pool(conn)

    async def _run():
        # The loop loads the real registry unless we pass one. Call the pass directly.
        from app.rhythm_measure_loop import run_rhythm_measure_once

        return await run_rhythm_measure_once(
            registry=registry, checkout=pool.connection, now=NOW, retention_days=30,
        )

    result = asyncio.run(_run())
    assert result.written == 1
    assert pool.max_depth == 1
    assert pool.checkouts >= 4
    assert pool.depth == 0


def test_missing_v2_columns_are_omitted_and_the_pass_still_writes():
    """A database without the v2 columns does not fail the pass."""
    import asyncio

    from app.rhythm_measure_loop import run_rhythm_measure_once

    conn = FakeConn(missing_optional_columns=True)
    result = asyncio.run(run_rhythm_measure_once(conn, _registry(), now=NOW))
    assert result.written == 1
    assert "upsert_failed" not in result.skipped_reasons.values()
    inserts = [sql for sql, _params in conn.calls if "INSERT INTO rhythm_clock_measure" in sql]
    assert inserts
    assert any("source_first_tick_at" not in sql for sql in inserts)
    assert conn.inserts


def test_phase_carry_keeps_yesterday_and_drops_an_older_origin():
    import asyncio

    from app.rhythm_measure_loop import denver_window_end, previous_denver_window_end, run_rhythm_measure_once
    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource

    end = denver_window_end(NOW)
    prev = previous_denver_window_end(end)
    ticks = [
        {"occurred_at": end - timedelta(seconds=1001)},
        {"occurred_at": end - timedelta(seconds=881)},
        {"occurred_at": end - timedelta(seconds=761)},
        {"occurred_at": end - timedelta(seconds=1)},
    ]
    entry = ClockEntry(
        id="orion-mind.prime_tick",
        organ="prime",
        band=3,
        configured_sec=90.0,
        configured_from="const:test",
        source=MeasureSource(table="temporal_self_event", time_column="occurred_at"),
    )
    registry = ClockRegistry(clocks={entry.id: entry}, exemptions={})

    fresh = FakeConn(
        by_table={"temporal_self_event": ticks},
        previous_row={"last_event_phase": 0.42, "phase_carried_from": None},
    )
    kept = asyncio.run(run_rhythm_measure_once(fresh, registry, now=NOW))
    assert kept.written == 1
    stored = [row for row in fresh.inserts if row.get("skip_reason") is None][-1]
    assert stored["last_event_phase"] == pytest.approx(0.42)
    assert stored["phase_carried_from"] == prev

    stale = FakeConn(
        by_table={"temporal_self_event": ticks},
        previous_row={"last_event_phase": 0.42, "phase_carried_from": end - timedelta(days=5)},
    )
    dropped = asyncio.run(run_rhythm_measure_once(stale, registry, now=NOW))
    assert dropped.written == 1
    stored_stale = [row for row in stale.inserts if row.get("skip_reason") is None][-1]
    assert stored_stale["last_event_phase"] is None
    assert stored_stale["phase_carried_from"] is None


def test_blank_unquoted_column_keeps_the_json_key():
    from app.temporal_self_sources import blank_unquoted_column

    sql = "json_build_object('source_coverage_sec', source_coverage_sec)"
    assert blank_unquoted_column(sql, "source_coverage_sec") == (
        "json_build_object('source_coverage_sec', NULL)"
    )


def test_real_table_with_zero_rows_stores_no_rows_skip_reason():
    """Issue #4998: zero source rows in the window stores skip_reason=no_rows, never null."""
    import asyncio

    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource

    from app.rhythm_measure_loop import denver_window_end, run_rhythm_measure_once

    end = denver_window_end(NOW)
    stopped = ClockEntry(
        id="orion-actions.daily_pulse",
        organ="world_pulse",
        band=4,
        configured_sec=86400.0,
        configured_from="const:test",
        source=MeasureSource(table="world_pulse_run", time_column="created_at"),
    )
    single_tick = ClockEntry(
        id="orion-mind.prime_tick",
        organ="prime",
        band=3,
        configured_sec=90.0,
        configured_from="const:test",
        source=MeasureSource(table="temporal_self_event", time_column="occurred_at"),
    )
    registry = ClockRegistry(clocks={stopped.id: stopped, single_tick.id: single_tick}, exemptions={})
    conn = FakeConn(
        by_table={
            "world_pulse_run": [],
            "temporal_self_event": [{"occurred_at": end - timedelta(hours=2)}],
        }
    )
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    assert result.written == 1
    assert result.skipped == (stopped.id,)
    assert result.skipped_reasons == {stopped.id: "no_rows"}
    by_id = {row["clock_id"]: row for row in conn.inserts}
    assert by_id[stopped.id]["skip_reason"] == "no_rows"
    assert by_id[stopped.id]["tick_count"] == 0
    assert by_id[stopped.id]["burst"] is True
    assert by_id[stopped.id]["rate_period_sec"] is None
    assert by_id[stopped.id]["median_tick_gap_sec"] is None
    assert by_id[stopped.id]["source_coverage_sec"] is None
    # One real tick is silent/burst, not no_rows.
    assert by_id[single_tick.id]["skip_reason"] is None
    assert by_id[single_tick.id]["tick_count"] == 1
    assert by_id[single_tick.id]["burst"] is True
    assert by_id[single_tick.id]["source_coverage_sec"] == pytest.approx(0.0)

    # Empty driver result set (_empty_aggregate path) also stores skip_reason=no_rows.
    class EmptyCursorConn(FakeConn):
        async def execute(self, sql, params=None):
            if "percentile_cont" in str(sql):
                return _Cursor([])
            return await FakeConn.execute(self, sql, params)

    empty_conn = EmptyCursorConn()
    empty_res = asyncio.run(
        run_rhythm_measure_once(
            empty_conn, ClockRegistry(clocks={stopped.id: stopped}, exemptions={}), now=NOW
        )
    )
    assert empty_res.written == 0
    assert empty_res.skipped_reasons == {stopped.id: "no_rows"}
    assert empty_conn.inserts[0]["skip_reason"] == "no_rows"


def test_short_coverage_span_is_marked_logged_and_surfaced_on_read(caplog):
    """Issue #5010: short coverage (e.g. 72h retention in 14d window) is flagged on pass and read."""
    import asyncio
    import logging

    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource
    from orion.rhythm.store import read_latest

    from app.rhythm_measure_loop import WINDOW_DAYS, denver_window_end, run_rhythm_measure_once

    caplog.set_level(logging.WARNING)
    end = denver_window_end(NOW)
    window_sec = WINDOW_DAYS * 86400.0
    short_clock = ClockEntry(
        id="orion-field-digester.receipt_poll",
        organ="field",
        band=0,
        configured_sec=2.0,
        configured_from="const:test",
        source=MeasureSource(table="substrate_field_state", time_column="updated_at"),
    )
    full_clock = ClockEntry(
        id="orion-mind.prime_tick",
        organ="prime",
        band=3,
        configured_sec=None,
        configured_from="const:test",
        source=MeasureSource(table="temporal_self_event", time_column="occurred_at"),
    )
    registry = ClockRegistry(clocks={short_clock.id: short_clock, full_clock.id: full_clock}, exemptions={})
    conn = FakeConn(
        by_table={
            # 72h retention span = 259,200 s (~21.4% of 14-day window).
            "substrate_field_state": [
                {"updated_at": end - timedelta(hours=72)},
                {"updated_at": end - timedelta(hours=36)},
                {"updated_at": end - timedelta(seconds=1)},
            ],
            # 13-day span (~92.9% of 14-day window).
            "temporal_self_event": [
                {"occurred_at": end - timedelta(days=13, hours=12)},
                {"occurred_at": end - timedelta(days=7)},
                {"occurred_at": end - timedelta(hours=12)},
            ],
        }
    )
    result = asyncio.run(run_rhythm_measure_once(conn, registry, now=NOW))

    assert result.written == 2
    assert result.partial_coverage == (short_clock.id,)
    assert f"rhythm_partial_coverage clock_id={short_clock.id}" in caplog.text
    assert f"rhythm_partial_coverage clock_id={full_clock.id}" not in caplog.text

    # Reading the stored DB rows back via store.read_latest marks the short span and leaves the full span clear.
    class ReadConn:
        async def execute(self, sql, params=None):
            return _Cursor(conn.inserts)

    latest = asyncio.run(read_latest(ReadConn(), [short_clock.id, full_clock.id]))
    short_row = latest[short_clock.id]
    full_row = latest[full_clock.id]
    assert short_row is not None and short_row["partial_coverage"] is True
    assert short_row["coverage_share"] == pytest.approx((72 * 3600 - 1) / window_sec)
    assert full_row is not None and full_row["partial_coverage"] is False
    assert full_row["coverage_share"] == pytest.approx((13 * 86400) / window_sec)


def test_persist_path_writes_all_span_shapes_without_measure_failed():
    """Orion Q8 on PR #5542: _measure_clock -> RhythmClockMeasureV1 -> upsert -> measure_from_row never turns a valid row into measure_failed."""
    import asyncio

    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource
    from orion.rhythm.store import measure_from_row

    from app.rhythm_measure_loop import WINDOW_DAYS, denver_window_end, run_rhythm_measure_once

    end = denver_window_end(NOW)
    window_sec = WINDOW_DAYS * 86400.0
    specs = [
        ("test.no_rows", "tbl_no_rows"),
        ("test.one_tick", "tbl_one_tick"),
        ("test.collapsed_same_ts", "tbl_collapsed"),
        ("test.short_span", "tbl_short_span"),
        ("test.exact_half_span", "tbl_half_span"),
        ("test.full_span", "tbl_full_span"),
    ]
    clocks = {
        cid: ClockEntry(
            id=cid,
            organ="body",
            band=1,
            configured_sec=60.0,
            configured_from="const:test",
            source=MeasureSource(table=tbl, time_column="occurred_at"),
        )
        for cid, tbl in specs
    }
    same_ts = end - timedelta(hours=4)
    conn = FakeConn(
        by_table={
            "tbl_no_rows": [],
            "tbl_one_tick": [{"occurred_at": end - timedelta(hours=6)}],
            "tbl_collapsed": [{"occurred_at": same_ts}, {"occurred_at": same_ts}],
            "tbl_short_span": [
                {"occurred_at": end - timedelta(hours=49)},
                {"occurred_at": end - timedelta(hours=24)},
                {"occurred_at": end - timedelta(seconds=1)},
            ],
            "tbl_half_span": [
                {"occurred_at": end - timedelta(days=7, hours=1)},
                {"occurred_at": end - timedelta(days=3, hours=13)},
                {"occurred_at": end - timedelta(hours=1)},
            ],
            "tbl_full_span": [
                {"occurred_at": end - timedelta(days=13, hours=12)},
                {"occurred_at": end - timedelta(days=7)},
                {"occurred_at": end - timedelta(hours=12)},
            ],
        }
    )
    result = asyncio.run(
        run_rhythm_measure_once(conn, ClockRegistry(clocks=clocks, exemptions={}), now=NOW)
    )

    assert "measure_failed" not in result.skipped_reasons.values()
    assert "upsert_failed" not in result.skipped_reasons.values()
    assert result.skipped == ("test.no_rows",)
    assert result.skipped_reasons == {"test.no_rows": "no_rows"}
    assert result.written == 5
    assert result.partial_coverage == ("test.short_span",)

    by_id = {row["clock_id"]: row for row in conn.inserts}
    assert set(by_id) == {cid for cid, _ in specs}

    # Every inserted row round-trips back through measure_from_row -> RhythmClockMeasureV1 without raising.
    models = {cid: measure_from_row(row) for cid, row in by_id.items()}
    assert models["test.no_rows"].skip_reason == "no_rows"
    assert models["test.no_rows"].partial_coverage is False
    assert models["test.no_rows"].coverage_share is None

    assert models["test.one_tick"].skip_reason is None
    assert models["test.one_tick"].burst is True
    assert models["test.one_tick"].partial_coverage is False
    assert models["test.one_tick"].coverage_share == pytest.approx(0.0)

    assert models["test.collapsed_same_ts"].skip_reason is None
    assert models["test.collapsed_same_ts"].burst is True
    assert models["test.collapsed_same_ts"].tick_count == 1
    assert models["test.collapsed_same_ts"].partial_coverage is False

    assert models["test.short_span"].partial_coverage is True
    assert models["test.short_span"].coverage_share == pytest.approx((49 * 3600 - 1) / window_sec)

    assert models["test.exact_half_span"].partial_coverage is False
    assert models["test.exact_half_span"].coverage_share == pytest.approx(0.5)

    assert models["test.full_span"].partial_coverage is False
    assert models["test.full_span"].coverage_share == pytest.approx(13 / 14)
