"""client_meta survives the three-event merge of a chat_history_log row, against a REAL Postgres.

The bug (issue #5233 check 6, 2026-12-18): the turn event carries no client_meta, and SQLAlchemy stored that None as
the JSON value `null`, not as SQL NULL. coalesce() treats JSON null as a value, so the message events' real
client_meta (a rest note's rest_transition_id, a reply stamp's in_reply_to) could never fill the column. Every
hub_orion and hub_rest_note row of the 3 days checked had jsonb_typeof(client_meta) = 'null'.

``ORION_TEST_PG_URI`` must be a throwaway database: these tests DROP chat_history_log.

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
TURN = {"id": "c1", "correlation_id": "c1", "source": "hub_rest_note", "prompt": "p", "response": "r",
        "client_meta": None}
MESSAGE = {"id": "c1", "correlation_id": "c1", "response": "r", "client_meta": META}


def _worker():
    spec = importlib.util.spec_from_file_location("sql_writer_worker_client_meta_pg", SERVICE / "app" / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def pg():
    from sqlalchemy import create_engine, text

    from app.models.chat_history_log import ChatHistoryLogSQL

    engine = create_engine(PG)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS chat_history_log"))
    ChatHistoryLogSQL.__table__.create(engine)
    yield engine
    engine.dispose()


def _write(engine, worker, values, *, incoming_wins):
    from sqlalchemy.orm import Session

    with Session(engine) as sess:
        worker.upsert_chat_history_row(sess, dict(values), incoming_wins=incoming_wins)
        sess.commit()


def _stored(engine):
    from sqlalchemy import text

    with engine.connect() as conn:
        return conn.execute(text("SELECT client_meta, jsonb_typeof(client_meta) FROM chat_history_log "
                                 "WHERE id = 'c1'")).one()


def test_turn_first_then_message_keeps_the_message_client_meta(pg):
    worker = _worker()
    _write(pg, worker, TURN, incoming_wins=True)
    _write(pg, worker, MESSAGE, incoming_wins=False)
    assert _stored(pg)[0] == META


def test_message_first_then_turn_keeps_the_message_client_meta(pg):
    worker = _worker()
    _write(pg, worker, MESSAGE, incoming_wins=False)
    _write(pg, worker, TURN, incoming_wins=True)
    assert _stored(pg)[0] == META


def test_a_turn_with_no_client_meta_stores_sql_null_not_json_null(pg):
    worker = _worker()
    _write(pg, worker, TURN, incoming_wins=True)
    meta, kind = _stored(pg)
    assert meta is None and kind is None  # jsonb_typeof is 'null' for the JSON value, NULL only for SQL NULL
