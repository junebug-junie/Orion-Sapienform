"""GET /rhythm/clocks serves the registry plus stored measures. The store is faked."""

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


def _measure(clock_id: str, *, rate: float = 120.0, load: int | None = 3) -> dict:
    from orion.schemas.rhythm import RhythmClockMeasureV1

    start = NOW - timedelta(days=14)
    shares = [0.0] * 24
    shares[4] = 1.0
    return RhythmClockMeasureV1(
        clock_id=clock_id,
        window_start=start,
        window_end=NOW,
        window_length_sec=(NOW - start).total_seconds(),
        tick_count=4,
        rate_period_sec=rate,
        median_tick_gap_sec=100.0,
        spread=0.4,
        active_day_share=1 / 24,
        hourly_tick_shares=shares,
        last_event_phase=0.25,
        load_holds_ge_10m=load,
        burst=False,
    ).model_dump(mode="json")


def _registry():
    from orion.rhythm.registry import ClockEntry, ClockRegistry, MeasureSource

    def entry(clock_id: str, configured_sec: float | None) -> ClockEntry:
        return ClockEntry(
            id=clock_id,
            organ="prime",
            band=3,
            configured_sec=configured_sec,
            configured_from="const:test",
            source=MeasureSource(
                table="temporal_self_event",
                time_column="occurred_at",
                temporal_source_kind="prime_thought",
                filter_sql="source_kind = 'prime_thought'",
            ),
            notes="test clock",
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
        clocks={
            "orion-mind.prime_tick": entry("orion-mind.prime_tick", 90.0),
            "orion-mind.day_letter": entry("orion-mind.day_letter", None),
            "orion-heartbeat.tick": unverified,
        },
        exemptions={},
    )


class FakeStore:
    def __init__(self, latest: dict | None = None, recent: list | None = None):
        self.latest = latest if latest is not None else {}
        self.recent = recent if recent is not None else []
        self.recent_calls: list[tuple[str, int]] = []

    async def latest_measures(self, clock_ids):
        return {clock_id: self.latest.get(clock_id) for clock_id in clock_ids}

    async def recent_measures(self, clock_id, limit=14):
        self.recent_calls.append((clock_id, limit))
        return list(self.recent[:limit])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    from fastapi.testclient import TestClient

    from app import main
    from app.rhythm_routes import get_rhythm_store

    http = TestClient(main.app)  # no `with`: the lifespan (bus, pools) never starts
    yield main, http, get_rhythm_store
    main.app.dependency_overrides.clear()


def test_list_clocks_includes_configured_sec_and_measured_rate(client, monkeypatch):
    main, http, get_rhythm_store = client
    prime = _measure("orion-mind.prime_tick", rate=88.0, load=5)
    store = FakeStore(latest={"orion-mind.prime_tick": prime})
    monkeypatch.setattr("app.rhythm_routes.load_clock_registry", _registry)
    main.app.dependency_overrides[get_rhythm_store] = lambda: store

    body = http.get("/rhythm/clocks").json()

    clocks = {row["id"]: row for row in body["clocks"]}
    assert clocks["orion-mind.prime_tick"]["configured_sec"] == 90.0
    assert clocks["orion-mind.prime_tick"]["organ"] == "prime"
    assert clocks["orion-mind.prime_tick"]["band"] == 3
    assert clocks["orion-mind.prime_tick"]["measure_status"] == "measured"
    assert clocks["orion-mind.prime_tick"]["tick_count"] == 4
    assert clocks["orion-mind.prime_tick"]["burst"] is False
    assert clocks["orion-mind.prime_tick"]["skip_reason"] is None
    assert clocks["orion-mind.day_letter"]["configured_sec"] is None
    assert clocks["orion-mind.day_letter"]["measure_status"] == "no_row"
    assert "tick_count" not in clocks["orion-mind.day_letter"]
    assert clocks["orion-heartbeat.tick"]["measure_status"] == "uninstrumented"
    assert body["measures"]["orion-mind.prime_tick"]["rate_period_sec"] == 88.0
    assert body["measures"]["orion-mind.prime_tick"]["load_holds_ge_10m"] == 5
    assert body["measures"]["orion-mind.day_letter"] is None
    assert body["measures"]["orion-heartbeat.tick"] is None
    assert isinstance(body["census_emit_enabled"], bool)


def test_list_clocks_reports_census_emit_from_settings(client, monkeypatch):
    main, http, get_rhythm_store = client
    store = FakeStore(latest={})
    monkeypatch.setattr("app.rhythm_routes.load_clock_registry", _registry)
    main.app.dependency_overrides[get_rhythm_store] = lambda: store
    monkeypatch.setattr("app.rhythm_routes.census_emit_enabled", lambda: False)
    assert http.get("/rhythm/clocks").json()["census_emit_enabled"] is False
    monkeypatch.setattr("app.rhythm_routes.census_emit_enabled", lambda: True)
    assert http.get("/rhythm/clocks").json()["census_emit_enabled"] is True


def test_list_503_when_the_store_is_not_open(client, monkeypatch):
    main, http, _get_store = client
    monkeypatch.setattr(main, "_checkpointer_cm", None)
    resp = http.get("/rhythm/clocks")
    assert resp.status_code == 503


def test_one_clock_returns_recent_measures_default_14(client, monkeypatch):
    main, http, get_rhythm_store = client
    recent = [_measure("orion-mind.prime_tick", rate=70.0 + i) for i in range(3)]
    store = FakeStore(recent=recent)
    monkeypatch.setattr("app.rhythm_routes.load_clock_registry", _registry)
    main.app.dependency_overrides[get_rhythm_store] = lambda: store

    body = http.get("/rhythm/clocks/orion-mind.prime_tick").json()

    assert body["clock"]["configured_sec"] == 90.0
    assert body["clock"]["configured_from"] == "const:test"
    assert body["clock"]["measure_status"] == "measured"
    assert body["clock"]["tick_count"] == 4
    assert body["clock"]["burst"] is False
    assert [row["rate_period_sec"] for row in body["measures"]] == [70.0, 71.0, 72.0]
    assert store.recent_calls == [("orion-mind.prime_tick", 14)]


def test_one_clock_names_a_missing_row_and_an_unverified_source(client, monkeypatch):
    main, http, get_rhythm_store = client
    store = FakeStore(recent=[])
    monkeypatch.setattr("app.rhythm_routes.load_clock_registry", _registry)
    main.app.dependency_overrides[get_rhythm_store] = lambda: store

    empty = http.get("/rhythm/clocks/orion-mind.day_letter").json()
    assert empty["clock"]["measure_status"] == "no_row"
    assert empty["measures"] == []

    blind = http.get("/rhythm/clocks/orion-heartbeat.tick").json()
    assert blind["clock"]["measure_status"] == "uninstrumented"
    assert blind["measures"] == []


def test_one_clock_honors_limit_and_404s_unknown(client, monkeypatch):
    main, http, get_rhythm_store = client
    store = FakeStore(recent=[_measure("orion-mind.prime_tick")])
    monkeypatch.setattr("app.rhythm_routes.load_clock_registry", _registry)
    main.app.dependency_overrides[get_rhythm_store] = lambda: store

    limited = http.get("/rhythm/clocks/orion-mind.prime_tick?limit=2")
    assert limited.status_code == 200
    assert store.recent_calls == [("orion-mind.prime_tick", 2)]
    assert len(limited.json()["measures"]) == 1

    missing = http.get("/rhythm/clocks/no.such_clock")
    assert missing.status_code == 404
    assert http.get("/rhythm/clocks/orion-mind.prime_tick?limit=0").status_code == 422


def _quiet(clock_id: str, *, tick_count: int = 0, skip_reason: str | None = None) -> dict:
    from orion.schemas.rhythm import RhythmClockMeasureV1

    start = NOW - timedelta(days=14)
    shares = [0.0] * 24
    active = 0.0
    if tick_count:
        shares[4] = 1.0
        active = 1 / 24
    return RhythmClockMeasureV1(
        clock_id=clock_id,
        window_start=start,
        window_end=NOW,
        window_length_sec=(NOW - start).total_seconds(),
        tick_count=tick_count,
        rate_period_sec=None,
        median_tick_gap_sec=None,
        spread=None,
        active_day_share=active,
        hourly_tick_shares=shares,
        last_event_phase=None,
        load_holds_ge_10m=None,
        burst=True,
        skip_reason=skip_reason,
    ).model_dump(mode="json")


def test_silent_burst_and_skipped_reason_are_distinct(client, monkeypatch):
    main, http, get_rhythm_store = client
    store = FakeStore(
        latest={
            "orion-mind.prime_tick": _quiet("orion-mind.prime_tick", skip_reason="missing_table"),
            "orion-mind.day_letter": _quiet("orion-mind.day_letter"),
        }
    )
    monkeypatch.setattr("app.rhythm_routes.load_clock_registry", _registry)
    main.app.dependency_overrides[get_rhythm_store] = lambda: store

    clocks = {row["id"]: row for row in http.get("/rhythm/clocks").json()["clocks"]}

    skipped = clocks["orion-mind.prime_tick"]
    assert skipped["measure_status"] == "skipped"
    assert skipped["skip_reason"] == "missing_table"
    assert skipped["tick_count"] == 0
    assert skipped["burst"] is True
    silent = clocks["orion-mind.day_letter"]
    assert silent["measure_status"] == "silent"
    assert silent["tick_count"] == 0
    assert silent["burst"] is True
    assert silent["skip_reason"] is None
    assert clocks["orion-heartbeat.tick"]["measure_status"] == "uninstrumented"
    assert "tick_count" not in clocks["orion-heartbeat.tick"]

    bursty = FakeStore(recent=[_quiet("orion-mind.day_letter", tick_count=3)])
    main.app.dependency_overrides[get_rhythm_store] = lambda: bursty
    one = http.get("/rhythm/clocks/orion-mind.day_letter").json()["clock"]
    assert one["measure_status"] == "silent"
    assert one["tick_count"] == 3
    assert one["burst"] is True


def test_no_rows_skip_is_skipped_and_partial_coverage_is_exposed(client, monkeypatch):
    """Issues #4998 and #5010 on GET /rhythm/clocks and /rhythm/clocks/{clock_id}."""
    from orion.schemas.rhythm import RhythmClockMeasureV1

    main, http, get_rhythm_store = client
    start = NOW - timedelta(days=14)
    window_sec = (NOW - start).total_seconds()
    shares = [0.0] * 24
    shares[4] = 1.0
    partial_row = RhythmClockMeasureV1(
        clock_id="orion-mind.prime_tick",
        window_start=start,
        window_end=NOW,
        window_length_sec=window_sec,
        tick_count=500,
        rate_period_sec=window_sec / 500,
        median_tick_gap_sec=60.0,
        spread=0.2,
        active_day_share=1 / 24,
        hourly_tick_shares=shares,
        last_event_phase=0.25,
        load_holds_ge_10m=None,
        burst=False,
        source_first_tick_at=NOW - timedelta(seconds=262206),
        source_coverage_sec=262206.0,
        coverage_share=262206.0 / window_sec,
        partial_coverage=True,
    ).model_dump(mode="json")
    no_rows = _quiet("orion-mind.day_letter", tick_count=0, skip_reason="no_rows")
    store = FakeStore(
        latest={
            "orion-mind.prime_tick": partial_row,
            "orion-mind.day_letter": no_rows,
        },
        recent=[partial_row],
    )
    monkeypatch.setattr("app.rhythm_routes.load_clock_registry", _registry)
    main.app.dependency_overrides[get_rhythm_store] = lambda: store

    body = http.get("/rhythm/clocks").json()
    clocks = {row["id"]: row for row in body["clocks"]}
    assert clocks["orion-mind.prime_tick"]["measure_status"] == "measured"
    assert clocks["orion-mind.prime_tick"]["partial_coverage"] is True
    assert clocks["orion-mind.prime_tick"]["coverage_share"] == pytest.approx(262206.0 / window_sec)
    assert body["measures"]["orion-mind.prime_tick"]["partial_coverage"] is True
    assert clocks["orion-mind.day_letter"]["measure_status"] == "skipped"
    assert clocks["orion-mind.day_letter"]["skip_reason"] == "no_rows"
    assert clocks["orion-mind.day_letter"]["partial_coverage"] is False

    one = http.get("/rhythm/clocks/orion-mind.prime_tick").json()
    assert one["clock"]["partial_coverage"] is True
    assert one["clock"]["coverage_share"] == pytest.approx(262206.0 / window_sec)
    assert one["measures"][0]["partial_coverage"] is True
