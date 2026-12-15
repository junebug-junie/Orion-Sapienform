"""GET /api/energy/orion through its REAL SQL on a real Postgres: the tables come from sql-writer's own models,
so a renamed column, a broken GROUP BY or a wrong unpack fails here. Every other test injects the rows.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway database, e.g.:

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55499:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55499/postgres pytest tests/test_orion_energy_pg.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

REPO = Path(__file__).resolve().parents[3]
NOW = datetime(2026, 10, 22, 18, 30, tzinfo=timezone.utc)
START = datetime(2026, 9, 22, tzinfo=timezone.utc)
RMP_END = datetime(2026, 10, 21, 18, tzinfo=timezone.utc)


def _models(monkeypatch):
    """sql-writer's table classes, loaded by path: its ``app`` package would shadow the Hub's."""
    from sqlalchemy.orm import declarative_base

    db = types.ModuleType("app.db")
    db.Base = declarative_base()
    monkeypatch.setitem(sys.modules, "app", types.ModuleType("app"))
    monkeypatch.setitem(sys.modules, "app.db", db)
    loaded = []
    for name in ("orion_energy_hourly", "energy"):
        spec = importlib.util.spec_from_file_location(
            f"sqlw_{name}", REPO / f"services/orion-sql-writer/app/models/{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded.append(module)
    return db.Base, loaded[0].OrionEnergyHourlySQL, loaded[1].EnergyUsageIntervalSQL, loaded[1].EnergyCostAccruedSQL


@pytest.fixture
def client(monkeypatch):
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.orm import Session

    for key in ("VOICE_TRANSCRIPT", "VOICE_LLM", "VOICE_TTS", "COLLAPSE_INTAKE", "COLLAPSE_TRIAGE"):
        monkeypatch.setenv(f"CHANNEL_{key}", os.getenv(f"CHANNEL_{key}") or "x")
    from scripts import energy_routes

    base, Hourly, Usage, Cost = _models(monkeypatch)
    engine = create_engine(PG.replace("postgresql://", "postgresql+psycopg2://", 1))
    tables = [m.__table__ for m in (Hourly, Usage, Cost)]
    with engine.connect() as conn:  # never drop somebody's history
        for table in set(inspect(engine).get_table_names()) & {t.name for t in tables}:
            assert conn.execute(text(f"SELECT 1 FROM {table} LIMIT 1")).first() is None, f"{table} has rows: not a throwaway database"
    base.metadata.drop_all(engine, tables=tables)
    base.metadata.create_all(engine, tables=tables)
    rows, hour = [], START
    while hour < NOW:
        for source, kwh in (("athena", 0.5), ("circe", 1.0)):
            if source == "circe" and hour >= datetime(2026, 10, 22, 6, tzinfo=timezone.utc):
                continue  # circe's reading stops
            rows.append(Hourly(hour_start=hour, source=source, kwh=kwh, covered_sec=3600.0, sample_count=240))
        for half in (0, 30) if hour < RMP_END else ():
            at = hour + timedelta(minutes=half)
            span = dict(usage_point_id="UP1", interval_start=at, interval_end=at + timedelta(minutes=30), energy_kwh=1.5)
            rows.append(Usage(source="rmp", retrieved_at=NOW, **span))
            # A tariff revision re-prices the same interval: the newer row must win.
            for version, rate, computed in (("old", 0.50, NOW - timedelta(days=2)), ("new", 0.12, NOW - timedelta(days=1))):
                rows.append(Cost(interval_cost_usd=1.5 * rate, marginal_usd_per_kwh=rate, cycle_start=date(2026, 9, 15),
                                 cycle_accumulated_kwh=1.0, cycle_energy_cost_usd=1.0, cycle_to_date_total_usd=1.0,
                                 tariff_version=version, cost_basis="test", computed_at=computed, **span))
        hour += timedelta(hours=1)
    with Session(engine) as sess:
        sess.add_all(rows)
        sess.commit()
    monkeypatch.setenv("DATABASE_URL", PG)
    monkeypatch.setattr(energy_routes, "_now", lambda: NOW)
    app = FastAPI()
    app.include_router(energy_routes.router)
    yield TestClient(app)
    base.metadata.drop_all(engine, tables=tables)
    engine.dispose()


def test_every_time_frame_reads_the_real_tables(client) -> None:
    for grain in ("hour", "day", "week", "month", "quarter", "year"):
        body = client.get("/api/energy/orion", params={"grain": grain}).json()
        assert body["ok"] is True, (grain, body)
        # From the whole table: circe has no row inside the newest hours, and is still expected there.
        assert [s["source"] for s in body["silent_sources"]] == ["circe"], grain
        assert body["silent_sources"][0]["last_hour"] == "2026-10-22T05:00:00Z"
    oct_ = client.get("/api/energy/orion", params={"grain": "month"}).json()["buckets"][-1]
    assert oct_["house_kwh"] == pytest.approx(3.0 * oct_["house_hours"])
    assert oct_["orion_share"] == pytest.approx(0.5)
    assert oct_["house_usd"] == pytest.approx(3.0 * 0.12 * oct_["house_priced_hours"], abs=0.01)  # 0.12, not 0.50 or both
    assert oct_["orion_usd"] == pytest.approx(1.5 * 0.12 * oct_["orion_priced_hours"], abs=0.01)
    year = client.get("/api/energy/orion", params={"grain": "year"}).json()["buckets"][-1]
    assert (year["left_out_hours"], year["readings_start_day"]) == (12, "Sep 21")  # circe, 06:00 to 18:00


def test_hours_after_the_last_price_carry_a_rate_from_before_the_window(client) -> None:
    buckets = client.get("/api/energy/orion", params={"grain": "hour", "periods": 12}).json()["buckets"]
    assert all(b["orion_usd"] is None for b in buckets)  # RMP priced nothing inside this window
    assert [b["unpriced_hours"] for b in buckets] == [0] * 12
    assert buckets[0]["orion_usd_carried"] == pytest.approx(0.5 * 0.12)  # the newest earlier rate, re-priced


def test_a_source_dead_for_weeks_is_named_and_keeps_the_hours_before_it_died(client) -> None:
    import psycopg2

    with psycopg2.connect(PG) as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO orion_energy_hourly SELECT hour_start, 'atlas', 0.5, covered_sec, sample_count"
                    " FROM orion_energy_hourly WHERE source = 'athena' AND hour_start < '2026-09-25T00:00Z'")
    for grain in ("hour", "day", "week", "month", "quarter", "year"):
        body = client.get("/api/energy/orion", params={"grain": grain}).json()
        assert "atlas" in [s["source"] for s in body["silent_sources"]], grain
        assert body["buckets"][-1]["overlap_hours"] == (72 if grain == "year" else 0), grain
