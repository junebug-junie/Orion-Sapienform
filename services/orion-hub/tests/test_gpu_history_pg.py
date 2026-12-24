"""GET /api/biometrics/preview/gpu_history through its REAL SQL on a real Postgres. The table comes from
sql-writer's own model, so a renamed column, a broken query or an ISO-Z cutoff (which matches no row
of the same day, while 3d and 7d still draw) fails here. Every other test injects the rows.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway database (see test_orion_energy_pg.py).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

REPO = Path(__file__).resolve().parents[3]
NOW = datetime(2026, 12, 24, 3, 0, tzinfo=timezone.utc)  # 23 h ago shares its date with the 24 h cutoff
TABLE = "orion_biometrics_summary"


def _model(monkeypatch):
    """sql-writer's table class, loaded by path: its ``app`` package would shadow the Hub's."""
    from sqlalchemy.orm import declarative_base

    db = types.ModuleType("app.db")
    db.Base = declarative_base()
    monkeypatch.setitem(sys.modules, "app", types.ModuleType("app"))
    monkeypatch.setitem(sys.modules, "app.db", db)
    spec = importlib.util.spec_from_file_location(
        "sqlw_biometrics_summary", REPO / "services/orion-sql-writer/app/models/biometrics_summary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return next(m.class_ for m in db.Base.registry.mappers if m.class_.__tablename__ == TABLE)


def _stamp(at: datetime) -> str:
    return at.strftime("%Y-%m-%d %H:%M:%S.%f") + "+00"  # the TEXT form sql-writer stores


@pytest.fixture
def client(monkeypatch):
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.orm import Session

    for key in ("VOICE_TRANSCRIPT", "VOICE_LLM", "VOICE_TTS", "COLLAPSE_INTAKE", "COLLAPSE_TRIAGE"):
        monkeypatch.setenv(f"CHANNEL_{key}", os.getenv(f"CHANNEL_{key}") or "x")
    from scripts import biometrics_preview_routes as routes

    Summary = _model(monkeypatch)
    engine = create_engine(PG.replace("postgresql://", "postgresql+psycopg2://", 1))
    if TABLE in inspect(engine).get_table_names():  # never drop somebody's history
        with engine.connect() as conn:
            assert conn.execute(text(f"SELECT 1 FROM {TABLE} LIMIT 1")).first() is None, "not a throwaway database"
    Summary.__table__.drop(engine, checkfirst=True)
    Summary.__table__.create(engine)

    def row(ago: timedelta, node: str = "circe", **measurements):
        return Summary(timestamp=_stamp(NOW - ago), node=node, measurements=measurements)

    with Session(engine) as sess:
        sess.add_all([
            row(timedelta(minutes=1), gpu0_temp_c=61.0, gpu0_mem_total_mb=32768.0, gpu_temp_c_max=99.0, chassis_watts=400.0),
            row(timedelta(hours=23), gpu0_temp_c=50.0),  # the cutoff's own date: an ISO-Z cutoff loses it
            row(timedelta(hours=25), gpu0_temp_c=90.0),  # outside 24h, inside 3d
            row(timedelta(minutes=1), node="athena", gpu0_temp_c=12.0),
            Summary(timestamp=_stamp(NOW - timedelta(minutes=2)), node="circe", measurements=None),
        ])
        sess.commit()
    monkeypatch.setenv("DATABASE_URL", PG)
    monkeypatch.setattr(routes, "_gpu_history_query", None)
    monkeypatch.setattr(routes, "_now_utc", lambda: NOW)
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as tc:
        yield tc
        tc.portal.call(routes.aclose)
    Summary.__table__.drop(engine)
    engine.dispose()


def _temps(client, window: str) -> list[float]:
    body = client.get(f"/api/biometrics/preview/gpu_history?node=circe&window={window}").json()
    assert body["ok"] is True, body
    (card,) = body["cards"]
    assert card["index"] == "0" and card["memory_total_mb"] == 32768.0
    assert set(card["series"]) == {"temperature_c"}  # node-wide keys are not a card
    return [p["v"] for p in card["series"]["temperature_c"]]


def test_a_24h_window_finds_rows_on_the_cutoffs_own_date_and_stops_at_24h(client) -> None:
    assert _temps(client, "24h") == [50.0, 61.0]


def test_a_longer_window_reaches_further_back(client) -> None:
    assert _temps(client, "3d") == [90.0, 50.0, 61.0]
