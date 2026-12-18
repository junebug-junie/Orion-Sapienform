"""client_meta survives the three-event merge of a chat row, against a REAL Postgres.

The bug (issue #5233 check 6): the turn event carries no client_meta, and SQLAlchemy stored that None as
the JSON value `null`, not as SQL NULL. coalesce() treats JSON null as a value, so the message events' real
client_meta (a rest note's rest_transition_id, a reply stamp's in_reply_to) could never fill the column.

The same binding applies to spark_meta, and to both chat tables. A JSON null already stored is still a
value: this file also checks that a later message does not replace one. The tables are built from the
SQLAlchemy models. Nothing here applies a live trigger, default, or deployed DDL.

``ORION_TEST_PG_URI`` must be a throwaway database: these tests DROP both chat tables.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_chat_history_client_meta_pg.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[1]
if str(SERVICE) not in sys.path:
    sys.path.insert(0, str(SERVICE))

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")

META = {"rest_transition_id": "hecate:resting:2026-12-18T02:22:22.687781+00:00"}
TURN = {"id": "c1", "correlation_id": "c1", "source": "hub_rest_note", "prompt": "p", "response": "r",
        "client_meta": None, "spark_meta": None}
SPARK = {"mode": "orion", "unified_turn": True}
MESSAGE = {"id": "c1", "correlation_id": "c1", "response": "r", "client_meta": META}


@lru_cache(maxsize=1)
def _worker():
    spec = importlib.util.spec_from_file_location("sql_writer_worker_client_meta_pg", SERVICE / "app" / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(table: str):
    from app.models.aitown_chat_history_log import AitownChatHistoryLogSQL
    from app.models.chat_history_log import ChatHistoryLogSQL

    return ChatHistoryLogSQL if table == "chat_history_log" else AitownChatHistoryLogSQL


@pytest.fixture(params=("chat_history_log", "aitown_chat_history_log"))
def pg(request):
    from sqlalchemy import create_engine, text

    model = _model(request.param)
    engine = create_engine(PG)
    with engine.begin() as conn:
        conn.execute(text(f'DROP TABLE IF EXISTS "{model.__tablename__}"'))
    model.__table__.create(engine)
    yield engine, model
    engine.dispose()


def _write(engine, worker, model, values, *, incoming_wins):
    from sqlalchemy.orm import Session

    with Session(engine) as sess:
        worker.upsert_chat_history_row(sess, dict(values), incoming_wins=incoming_wins, model_cls=model)
        sess.commit()


def _stored(engine, table: str):
    from sqlalchemy import text

    with engine.connect() as conn:
        return conn.execute(text(
            f'SELECT client_meta, jsonb_typeof(client_meta), spark_meta, jsonb_typeof(spark_meta) '
            f'FROM "{table}" WHERE id = \'c1\''
        )).one()


def test_turn_first_then_message_keeps_the_message_client_meta(pg):
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, TURN, incoming_wins=True)
    _write(engine, worker, model, MESSAGE, incoming_wins=False)
    client_meta, client_kind, spark_meta, spark_kind = _stored(engine, model.__tablename__)
    assert client_meta == META
    assert spark_meta is None and spark_kind is None


def test_message_first_then_turn_keeps_the_message_client_meta(pg):
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, MESSAGE, incoming_wins=False)
    _write(engine, worker, model, TURN, incoming_wins=True)
    client_meta, client_kind, spark_meta, spark_kind = _stored(engine, model.__tablename__)
    assert client_meta == META
    assert spark_meta is None and spark_kind is None


def test_a_turn_with_no_json_meta_stores_sql_null_not_json_null(pg):
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, TURN, incoming_wins=True)
    client_meta, client_kind, spark_meta, spark_kind = _stored(engine, model.__tablename__)
    # jsonb_typeof is 'null' for the JSON value, and NULL only for SQL NULL.
    assert client_meta is None and client_kind is None
    assert spark_meta is None and spark_kind is None


def test_a_stored_json_null_still_blocks_the_message(pg):
    """Rows already written as JSON null stay blocked. coalesce() still treats that as a value."""
    from sqlalchemy import text

    engine, model = pg
    table = model.__tablename__
    with engine.begin() as conn:
        conn.execute(text(
            f'INSERT INTO "{table}" (id, correlation_id, source, prompt, response, client_meta) '
            "VALUES ('c1', 'c1', 'hub_orion', 'p', 'r', 'null'::jsonb)"
        ))
    _write(engine, _worker(), model, MESSAGE, incoming_wins=False)
    client_meta, client_kind, _, _ = _stored(engine, table)
    assert client_kind == "null"
    assert client_meta is None


def test_a_later_turn_with_empty_json_does_not_erase_the_objects(pg):
    """incoming_wins coalesces the incoming value first. A None on a later turn must not wipe a stored object."""
    engine, model = pg
    worker = _worker()
    _write(engine, worker, model, {**TURN, "client_meta": META, "spark_meta": SPARK}, incoming_wins=True)
    _write(engine, worker, model, TURN, incoming_wins=True)
    client_meta, client_kind, spark_meta, spark_kind = _stored(engine, model.__tablename__)
    assert client_meta == META and client_kind == "object"
    assert spark_meta == SPARK and spark_kind == "object"
