"""client_meta and spark_meta survive the chat-row merge, against a real Postgres.

The bug (issue #5233 check 6): the turn event carries no client_meta, and SQLAlchemy
stored that None as the JSON value null, not as SQL NULL. coalesce() treats JSON null
as a value, so the message events' real client_meta could never fill the column.
spark_meta has the same binding. Live Hub turns send a non-empty spark_meta dict, so
that column is not JSON null today. An empty dict becomes Python None in
build_chat_turn_envelope, and this test makes that None SQL NULL too.

These tests call upsert_chat_history_row with model_cls. They do not call
_resolve_chat_history_model_cls. They build the table from the SQLAlchemy model:
no live trigger, no deployed default, no comparison to the live table.

ORION_TEST_PG_URI must be a throwaway database: these tests DROP both chat tables.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_chat_history_client_meta_pg.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[1]
if str(SERVICE) not in sys.path:
    sys.path.insert(0, str(SERVICE))

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

META = {"rest_transition_id": "hecate:resting:2026-12-18T02:22:22.687781+00:00"}
SPARK = {"mode": "orion", "unified_turn": True}
TURN = {"id": "c1", "correlation_id": "c1", "source": "hub_rest_note", "prompt": "p", "response": "r",
        "client_meta": None, "spark_meta": None}
MESSAGE = {"id": "c1", "correlation_id": "c1", "response": "r", "client_meta": META}

_TABLES = ("chat_history_log", "aitown_chat_history_log")


def _worker():
    spec = importlib.util.spec_from_file_location("sql_writer_worker_client_meta_pg", SERVICE / "app" / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _models():
    from app.models.aitown_chat_history_log import AitownChatHistoryLogSQL
    from app.models.chat_history_log import ChatHistoryLogSQL

    return (ChatHistoryLogSQL, AitownChatHistoryLogSQL)


@pytest.fixture(params=_TABLES)
def pg(request):
    from sqlalchemy import create_engine, text

    table = request.param
    model = {m.__tablename__: m for m in _models()}[table]
    engine = create_engine(PG)
    with engine.begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
    model.__table__.create(engine)
    yield engine, model
    engine.dispose()


def _write(engine, worker, model, values, *, incoming_wins):
    from sqlalchemy.orm import Session

    with Session(engine) as sess:
        worker.upsert_chat_history_row(
            sess, dict(values), incoming_wins=incoming_wins, model_cls=model
        )
        sess.commit()


def _stored(engine, model):
    from sqlalchemy import text

    table = model.__tablename__
    assert table in _TABLES
    with engine.connect() as conn:
        return conn.execute(text(
            "SELECT client_meta, jsonb_typeof(client_meta), spark_meta, jsonb_typeof(spark_meta) "
            f"FROM {table} WHERE id = 'c1'"
        )).one()


def test_turn_first_then_message_keeps_the_message_client_meta(pg):
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, TURN, incoming_wins=True)
    _write(engine, worker, model, MESSAGE, incoming_wins=False)
    assert _stored(engine, model)[0] == META


def test_message_first_then_turn_keeps_the_message_client_meta(pg):
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, MESSAGE, incoming_wins=False)
    _write(engine, worker, model, TURN, incoming_wins=True)
    assert _stored(engine, model)[0] == META


def test_a_turn_with_no_client_meta_stores_sql_null_not_json_null(pg):
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, TURN, incoming_wins=True)
    meta, meta_kind, spark, spark_kind = _stored(engine, model)
    assert meta is None and meta_kind is None  # jsonb_typeof is 'null' for the JSON value, NULL only for SQL NULL
    assert spark is None and spark_kind is None


def test_a_later_turn_with_empty_json_does_not_erase_the_objects(pg):
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, {**TURN, "client_meta": META, "spark_meta": SPARK}, incoming_wins=True)
    _write(engine, worker, model, TURN, incoming_wins=True)
    meta, meta_kind, spark, spark_kind = _stored(engine, model)
    assert meta == META and meta_kind == "object"
    assert spark == SPARK and spark_kind == "object"
