"""A saved reply is never replaced by another writer, against a REAL Postgres (issue #5683).

Drives ``_write_row``, the function every chat event goes through, for both chat tables.
``ORION_TEST_PG_URI`` must be a throwaway database: these tests DROP both chat tables and chat_message.

    docker run -d --rm --name pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55511:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55511/postgres pytest tests/test_one_reply_per_message_pg.py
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

LIVE = {}
TOWN = {"external_room": {"platform": "aitown"}}


def _run(attempt, run_id="chat-c1"):
    return {"reply_run_id": run_id, "reply_attempt": attempt}


@lru_cache(maxsize=1)
def _worker():
    spec = importlib.util.spec_from_file_location("sql_writer_worker_one_reply_pg", SERVICE / "app" / "worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Chat:
    def __init__(self, engine, worker, table, client_meta):
        self.engine, self.worker, self.table, self.client_meta = engine, worker, table, client_meta

    def turn(self, response, writer, prompt="hi"):
        return self.worker._write_row(self.worker.ChatHistoryLogSQL, {
            "id": "c1", "correlation_id": "c1", "source": "hub_orion", "prompt": prompt, "response": response,
            "session_id": "s1", "client_meta": self.client_meta, **writer})

    def message(self, role, content, writer):
        return self.worker._write_row(self.worker.ChatMessageSQL, {
            "message_id": f"c1:{role}", "correlation_id": "c1", "session_id": "s1", "role": role,
            "content": content, "client_meta": self.client_meta, **writer})

    def everything(self, response, writer):
        """The three events one chat turn publishes."""
        return [self.message("user", "hi", writer), self.message("assistant", response, writer),
                self.turn(response, writer)]

    def saved(self):
        from sqlalchemy import text

        with self.engine.connect() as conn:
            rows = conn.execute(text(f'SELECT response, reply_run_id, reply_attempt FROM "{self.table}"')).all()
            said = conn.execute(text("SELECT content FROM chat_message WHERE role = 'assistant'")).scalars().all()
        assert len(rows) <= 1
        return (*rows[0], said) if rows else None


@pytest.fixture(params=("chat_history_log", "aitown_chat_history_log"))
def chat(request, monkeypatch):
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    worker = _worker()
    engine = create_engine(PG)
    models = (worker.ChatHistoryLogSQL, worker.AitownChatHistoryLogSQL, worker.ChatMessageSQL)
    with engine.begin() as conn:
        for model in models:
            conn.execute(text(f'DROP TABLE IF EXISTS "{model.__tablename__}"'))
    for model in models:
        model.__table__.create(engine)
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(worker, "get_session", factory)
    monkeypatch.setattr(worker, "session_factory", factory)
    monkeypatch.setattr(worker, "remove_session", lambda: None)
    monkeypatch.setattr(worker.settings, "sql_writer_aitown_routing_enabled", True)
    town = request.param == "aitown_chat_history_log"
    yield _Chat(engine, worker, request.param, TOWN if town else None)
    engine.dispose()


def test_a_durable_reply_never_replaces_a_live_one(chat):
    assert chat.everything("live reply", LIVE) == [True, True, True]
    assert chat.everything("late durable reply", _run(1)) == [False, False, False]
    assert chat.saved() == ("live reply", None, None, ["live reply"])


def test_a_live_reply_never_replaces_a_durable_one(chat):
    assert chat.everything("durable reply", _run(1)) == [True, True, True]
    assert chat.everything("live reply", LIVE) == [False, False, False]
    assert chat.saved() == ("durable reply", "chat-c1", 1, ["durable reply"])


def test_another_run_is_refused(chat):
    chat.everything("durable reply", _run(1))
    assert chat.everything("other run", _run(9, "chat-other")) == [False, False, False]
    assert chat.saved() == ("durable reply", "chat-c1", 1, ["durable reply"])


def test_a_later_attempt_replaces_its_own_text_and_the_earlier_one_can_not_come_back(chat):
    chat.everything("first try", _run(1))
    assert chat.message("assistant", "second try", _run(2)) is True
    assert chat.saved() == ("second try", "chat-c1", 2, ["second try"])    # row and message agree at once
    assert chat.turn("second try", _run(2)) is True
    assert chat.everything("first try", _run(1)) == [False, False, False]
    assert chat.saved() == ("second try", "chat-c1", 2, ["second try"])


def test_a_refused_runs_user_line_does_not_make_it_the_writer_of_a_live_row(chat):
    """The live row has no reply yet when the durable run's user line lands."""
    assert chat.message("user", "hi", _run(1)) is True
    assert chat.turn("live reply", LIVE) is True
    assert chat.message("assistant", "durable reply", _run(1)) is False
    assert chat.saved() == ("live reply", None, None, [])


def test_live_over_live_is_unchanged(chat):
    chat.everything("live reply", LIVE)
    assert chat.turn("live reply, enriched", LIVE) is True
    assert chat.message("assistant", "same id again", LIVE) is True
    assert chat.saved() == ("live reply, enriched", None, None, ["same id again"])


@pytest.mark.parametrize("order", [("user", "assistant", "turn"), ("turn", "assistant", "user"),
                                   ("assistant", "turn", "user")])
def test_one_turns_three_events_land_in_any_order(chat, order):
    for event in order:
        assert (chat.turn("reply", _run(1)) if event == "turn"
                else chat.message(event, "hi" if event == "user" else "reply", _run(1))) is True
    assert chat.saved() == ("reply", "chat-c1", 1, ["reply"])
