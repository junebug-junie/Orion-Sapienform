"""What becomes of a reply at the car, as rows: the real migration, the real store and the real clock.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_explore_talk_pg.py

It works in a schema of its own and drops it.
"""
from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

import pytest

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
ROOT = Path(__file__).resolve().parents[3]
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_explore_talk_v1.sql"


@pytest.fixture
def engine():
    import sqlalchemy
    schema = f"car_{uuid.uuid4().hex[:8]}"
    engine = sqlalchemy.create_engine(PG.replace("postgresql://", "postgresql+psycopg2://", 1),
                                      connect_args={"options": f"-c search_path={schema}"})
    with engine.begin() as conn:
        conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
        conn.exec_driver_sql("CREATE TABLE chat_history_log (id text primary key)")    # the migration adds a column to it
        conn.connection.cursor().execute(MIGRATION.read_text())    # as psql: a % in it is only a %
    yield engine
    with engine.begin() as conn:
        conn.exec_driver_sql(f"DROP SCHEMA {schema} CASCADE")
    engine.dispose()


def _rows(engine, decision):
    with engine.connect() as conn:
        return [tuple(r) for r in conn.exec_driver_sql(
            "select reason, correlation_id, session_id, lease_id from explore_talk_tick_log where decision = %s "
            "order by correlation_id", (decision,))]


@pytest.fixture
def car(engine, monkeypatch):
    """A car socket that speaks into her thread, on the module's own store and clock."""
    import scripts.explore_talk as et
    monkeypatch.setattr(et.store, "_engine_getter", lambda: engine)
    for name in ("_car_sockets", "_browser_sessions", "_playback_lines"):
        monkeypatch.setattr(et, name, {})
    monkeypatch.setattr(et.clock, "_enabled", lambda: True)
    monkeypatch.setattr(et.clock, "_quiet_sec", lambda: 300.0)
    monkeypatch.setattr(et.clock, "_report_timeout", lambda: 0.05)
    return et


def _speak(et, *, then=None):
    async def scenario():
        et.note_browser_session("her-page", "her-thread")
        et.register_car_socket("car", lease_id="lease-1")
        assert et.resolve_car_browser_session("car") == "her-thread"
        et.note_car_turn_dispatch("car", True, correlation_id="corr-1")
        if then is None:
            await asyncio.sleep(0.2)
        else:
            then()
        et.drop_car_socket("car")
    asyncio.run(scenario())


def test_a_reply_the_car_never_reported_on_names_its_turn_and_her_thread(engine, car):
    _speak(car)
    assert _rows(engine, "playback_line_unresolved") == [("report_timeout", "corr-1", "her-thread", "lease-1")]


@pytest.mark.parametrize("ok, decision", [(True, "playback_line_complete"), (False, "playback_line_partial")])
def test_a_reply_the_car_did_report_on_names_her_thread_too(engine, car, ok, decision):
    _speak(car, then=lambda: car.note_device_playback("car", ok=ok, correlation_id="corr-1", chunk_index=0, chunk_total=1))
    assert [r[1:] for r in _rows(engine, decision)] == [("corr-1", "her-thread", "lease-1")]


def test_a_reply_lost_with_the_hub_names_her_thread_at_the_next_start(engine, car):
    _speak(car, then=car._playback_lines.clear)
    assert _rows(engine, "playback_line_unresolved") == []
    assert car.store.sweep_unresolved() == 1
    assert _rows(engine, "playback_line_unresolved") == [("hub_restart", "corr-1", "her-thread", "lease-1")]
