"""Daily measure pass: one trailing 14-day window, one row per clock, null load when the wait table is absent."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

UTC = timezone.utc
NOW = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)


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


class FakeConn:
    def __init__(self, *, gpu_rows=None, gpu_error=None):
        self.gpu_rows = gpu_rows
        self.gpu_error = gpu_error
        self.calls: list[tuple[str, object]] = []
        self.inserts: list[dict] = []

    async def execute(self, sql, params=None):
        text = str(sql)
        self.calls.append((text, params))
        if "gpu_pool_events" in text:
            if self.gpu_error is not None:
                raise self.gpu_error
            return _Cursor(self.gpu_rows or [{"n": 0}])
        if "INSERT INTO rhythm_clock_measure" in text:
            self.inserts.append(dict(params))
            return _Cursor([])
        ticks = [
            {"occurred_at": NOW - timedelta(days=2), "source_ref": "a"},
            {"occurred_at": NOW - timedelta(days=1), "source_ref": "b"},
            {"occurred_at": NOW - timedelta(days=1), "source_ref": "b"},
        ]
        return _Cursor(ticks)


def test_missing_gpu_table_stores_null_load_and_skips_unverified():
    import asyncio

    from psycopg.errors import UndefinedTable

    from app.rhythm_measure_loop import WINDOW_DAYS, run_rhythm_measure_once

    conn = FakeConn(gpu_error=UndefinedTable("relation gpu_pool_events does not exist"))
    result = asyncio.run(run_rhythm_measure_once(conn, _registry(), now=NOW))

    assert result.load_holds_ge_10m is None
    assert result.written == 1
    assert "orion-heartbeat.tick" in result.skipped
    assert len(conn.inserts) == 1
    row = conn.inserts[0]
    assert row["clock_id"] == "orion-mind.prime_tick"
    assert row["load_holds_ge_10m"] is None
    assert row["burst"] is False
    assert row["tick_count"] == 2
    assert row["window_start"] == NOW - timedelta(days=WINDOW_DAYS)
    assert row["window_end"] == NOW
    assert row["rate_period_sec"] == pytest.approx(WINDOW_DAYS * 86400 / 2)
    source_sql, source_params = next(call for call in conn.calls if "temporal_self_event" in call[0])
    assert "source_kind = 'prime_thought'" in source_sql
    assert "source_ref" in source_sql
    assert source_params["window_start"] == NOW - timedelta(days=WINDOW_DAYS)
    assert source_params["window_end"] == NOW
    assert all("UNVERIFIED" not in sql for sql, _params in conn.calls)


def test_load_count_is_copied_onto_the_measure_row():
    import asyncio

    from app.rhythm_measure_loop import run_rhythm_measure_once

    conn = FakeConn(gpu_rows=[{"n": 4}])
    result = asyncio.run(run_rhythm_measure_once(conn, _registry(), now=NOW))

    assert result.load_holds_ge_10m == 4
    assert conn.inserts[0]["load_holds_ge_10m"] == 4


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
    }

    class Conn:
        async def execute(self, sql, params=None):
            assert "DISTINCT ON (clock_id)" in str(sql)
            assert params["clock_ids"] == ["orion-mind.prime_tick", "orion-heartbeat.tick"]
            return _Cursor([row])

    found = asyncio.run(read_latest(Conn(), ["orion-mind.prime_tick", "orion-heartbeat.tick"]))
    assert found["orion-heartbeat.tick"] is None
    assert found["orion-mind.prime_tick"]["rate_period_sec"] == 100.0
    assert found["orion-mind.prime_tick"]["load_holds_ge_10m"] is None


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
        measurable += 1
    assert measurable > 0


def test_measure_interval_is_one_day_and_lifespan_starts_it():
    import inspect

    from app import main
    from app.rhythm_measure_loop import MEASURE_INTERVAL_SEC

    assert MEASURE_INTERVAL_SEC == 86400
    assert "RhythmMeasureLoop" in inspect.getsource(main.lifespan)
