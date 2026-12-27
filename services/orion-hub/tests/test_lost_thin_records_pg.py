"""scripts/analysis/report_lost_thin_records.py on a real Postgres, on tables from sql-writer's own models and rows in Hub's own words.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_lost_thin_records_pg.py

It works in a schema of its own and drops it.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.hub.turn_depth import depth_meta, turn_depth_hop
from orion.schemas.thin_turn import ESCALATE, THIN_REPLY, THIN_THEN_DEEP, TurnDepthV1

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
ROOT = Path(__file__).resolve().parents[3]
NOW = datetime.now(timezone.utc).replace(tzinfo=None)
AN_HOUR_AGO = NOW - timedelta(hours=1)


@pytest.fixture
def tables(monkeypatch):
    """sql-writer's table classes, loaded by path: its ``app`` package would shadow the Hub's."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import declarative_base

    db = types.ModuleType("app.db")
    db.Base = declarative_base()
    monkeypatch.setitem(sys.modules, "app", types.ModuleType("app"))
    monkeypatch.setitem(sys.modules, "app.db", db)
    for name in ("chat_history_log", "thought_decision", "chat_stance_belief", "cockpit_turn_sighting"):
        spec = importlib.util.spec_from_file_location(f"sqlw_{name}", ROOT / f"services/orion-sql-writer/app/models/{name}.py")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    schema = f"thin_{uuid.uuid4().hex[:8]}"
    uri = PG.replace("postgresql://", "postgresql+psycopg2://", 1)
    engine = create_engine(uri, connect_args={"options": f"-c search_path={schema}"})
    with engine.begin() as conn:
        conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
    db.Base.metadata.create_all(engine)
    yield engine, db.Base.metadata.tables
    with engine.begin() as conn:
        conn.exec_driver_sql(f"DROP SCHEMA {schema} CASCADE")
    engine.dispose()


def test_lost_records_are_counted_and_thrown_away_stances_are_not(tables):
    engine, t = tables

    def turn(cid, *, path=THIN_REPLY, reason="needs_none", hop=True, row=True, decision="proceed", kept=True, parent=None, at=AN_HOUR_AGO):
        depth = TurnDepthV1(correlation_id=cid, depth=path, reason=reason, surface="desk", parent_correlation_id=parent)
        if hop:
            sent = turn_depth_hop(depth)["hop"]
            conn.execute(t["cockpit_turn_sighting"].insert().values(
                correlation_id=cid, seq=sent["seq"], ts=at, stage=sent["stage"], visor_line=sent["visor_line"],
                status=sent["status"], summary=sent["summary"], raw=sent["raw"], producer="orion-hub", created_at=at))
        if row:
            conn.execute(t["chat_history_log"].insert().values(id=cid, correlation_id=cid, client_meta=depth_meta(depth), created_at=at))
        if decision:
            conn.execute(t["thought_decision"].insert().values(id=cid, correlation_id=cid, disposition=decision, created_at=at))
        if kept:
            conn.execute(t["chat_stance_belief_log"].insert().values(entry_id=cid, correlation_id=cid))

    with engine.begin() as conn:
        turn("whole")
        turn("no-decision", decision=None)
        turn("not-kept", kept=False)
        turn("only-its-chat-row", hop=False, decision=None)
        turn("no-without-words", reason="stance_refused", row=False, decision="refuse")
        turn("lost-no", reason="stance_refused", row=False, decision=None)
        turn("no-stored-as-go-ahead", reason="reply_refused", decision="proceed")
        # Not lost: a thin stance that was thrown away, the deeper turn behind a short reply, and a turn of a minute ago.
        turn("escalated", path=ESCALATE, reason="stance_defer", decision=None, kept=False)
        turn("deeper", path=THIN_THEN_DEEP, parent="whole", decision=None, kept=False)
        turn("just-now", decision=None, kept=False, at=NOW - timedelta(minutes=1))
        conn.execute(t["thought_decision"].insert().values(id="full", correlation_id="full", disposition="proceed", created_at=AN_HOUR_AGO))

    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    import report_lost_thin_records as report
    with engine.connect() as conn:
        said = report.lines(*report.read(conn, days=7))
    assert said == [
        "answered thin turns: 7, of them a no from Orion: 3",
        "no decision stored: 4/7\n  lost-no\n  no-decision\n  no-stored-as-go-ahead\n  only-its-chat-row",
        "of the noes, not stored as a no: 2/3\n  lost-no\n  no-stored-as-go-ahead",
        "nothing stored of what was held (the kept message, or the writes it starts): 1/7\n  not-kept",
        "to compare, stances of other turns without a belief row: 1/1",
    ]
    # Orion's login has no such column. The report says so, and does not call a no stored that it can not see.
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE thought_decision DROP COLUMN disposition")
        said = report.lines(*report.read(conn, days=7))
    assert said[2] == "of the noes, not stored at all (this login can not see whether a stored one says no): 1/3\n  lost-no"
