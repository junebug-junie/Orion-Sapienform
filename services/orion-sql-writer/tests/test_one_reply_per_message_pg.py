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
    return {"reply_run_id": run_id, "reply_attempt": attempt, "reply_turn_id": f"{run_id}-t{attempt}"}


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
    models = (worker.ChatHistoryLogSQL, worker.AitownChatHistoryLogSQL, worker.ChatMessageSQL,
              worker.ChatReplyRefusalSQL)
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
    assert chat.everything("late durable reply", _run(1)) == [None, None, None]
    assert chat.saved() == ("live reply", None, None, ["live reply"])


def test_a_live_reply_never_replaces_a_durable_one(chat):
    assert chat.everything("durable reply", _run(1)) == [True, True, True]
    assert chat.everything("live reply", LIVE) == [None, None, None]
    assert chat.saved() == ("durable reply", "chat-c1", 1, ["durable reply"])


def test_another_run_is_refused(chat):
    chat.everything("durable reply", _run(1))
    assert chat.everything("other run", _run(9, "chat-other")) == [None, None, None]
    assert chat.saved() == ("durable reply", "chat-c1", 1, ["durable reply"])


def test_a_later_attempt_replaces_its_own_text_and_the_earlier_one_can_not_come_back(chat):
    chat.everything("first try", _run(1))
    assert chat.message("assistant", "second try", _run(2)) is True
    assert chat.saved() == ("second try", "chat-c1", 2, ["second try"])    # row and message agree at once
    assert chat.turn("second try", _run(2)) is True
    assert chat.everything("first try", _run(1)) == [None, None, None]
    assert chat.saved() == ("second try", "chat-c1", 2, ["second try"])


def test_a_refused_runs_user_line_does_not_make_it_the_writer_of_a_live_row(chat):
    """The live row has no reply yet when the durable run's user line lands."""
    assert chat.message("user", "hi", _run(1)) is True
    assert chat.turn("live reply", LIVE) is True
    assert chat.message("assistant", "durable reply", _run(1)) is None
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


def test_a_reply_for_a_live_row_is_refused_even_when_the_first_check_fails(chat, monkeypatch):
    chat.everything("live reply", LIVE)

    def _db_blip(**_kw):
        raise RuntimeError("db blip")

    monkeypatch.setattr(chat.worker, "_ensure_chat_history_from_message", _db_blip)
    assert chat.message("assistant", "durable reply", _run(1)) is None
    assert chat.saved() == ("live reply", None, None, ["live reply"])


def test_when_no_check_works_a_durable_reply_raises_and_a_live_one_is_still_written(chat, monkeypatch):
    def _db_blip(*_a, **_kw):
        raise RuntimeError("db blip")

    monkeypatch.setattr(chat.worker, "_reply_verdict", _db_blip)
    with pytest.raises(RuntimeError, match="db blip"):    # the caller puts the event in the fallback log
        chat.message("assistant", "durable reply", _run(1))
    assert chat.message("assistant", "live reply", LIVE) is True


def test_a_later_attempt_that_lands_between_the_two_writes_of_an_earlier_one_wins(chat, monkeypatch):
    first_half = chat.worker._ensure_chat_history_from_message

    def _then_attempt_2(**kw):
        accepted = first_half(**kw)
        if kw["reply_attempt"] == 1:
            assert chat.message("assistant", "second try", _run(2)) is True
        return accepted

    monkeypatch.setattr(chat.worker, "_ensure_chat_history_from_message", _then_attempt_2)
    assert chat.message("assistant", "first try", _run(1)) is None
    assert chat.saved() == ("second try", "chat-c1", 2, ["second try"])


def test_a_replay_under_the_same_attempt_number_keeps_row_and_message_equal(chat):
    chat.everything("one", _run(1))
    assert chat.message("assistant", "two", _run(1)) is True
    assert chat.saved() == ("two", "chat-c1", 1, ["two"])


@pytest.mark.parametrize("attempt", [1, 2])
@pytest.mark.parametrize("message_first", [True, False])
@pytest.mark.parametrize("thought", ["thought two", None])
def test_a_replaced_reply_does_not_keep_the_old_replys_thought(chat, attempt, message_first, thought):
    from sqlalchemy import text

    chat.turn("one", {**_run(1), "thought_process": "thought one"})
    if message_first:
        chat.message("assistant", "two", _run(attempt))
    chat.turn("two", {**_run(attempt), "thought_process": thought})
    chat.message("assistant", "two", _run(attempt))
    with chat.engine.connect() as conn:
        row = conn.execute(text(f'SELECT response, thought_process FROM "{chat.table}"')).one()
    assert tuple(row) == ("two", thought)


def test_live_over_live_keeps_the_first_thought(chat):
    from sqlalchemy import text

    chat.turn("one", {"thought_process": "thought one"})
    chat.turn("two", {"thought_process": "thought two"})
    with chat.engine.connect() as conn:
        assert conn.execute(text(f'SELECT thought_process FROM "{chat.table}"')).scalar_one() == "thought one"


def test_a_turn_with_no_reply_does_not_name_the_writer_of_a_later_one(chat):
    chat.turn("", _run(1))
    assert chat.turn("live reply", LIVE) is True
    assert chat.saved()[:3] == ("live reply", None, None)


@pytest.mark.parametrize("response, saved_by, traces", [("durable reply", LIVE, 0), ("durable reply", None, 1)])
def test_a_refused_turn_leaves_no_reasoning_trace(chat, monkeypatch, response, saved_by, traces):
    import asyncio
    from uuid import uuid4

    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    if saved_by is not None:
        chat.everything("live reply", saved_by)
    real, written = chat.worker._write, []

    async def _spy(model, *args, **kw):
        if model is chat.worker.MetacognitiveTraceSQL:
            written.append(model)
            return True
        return await real(model, *args, **kw)

    monkeypatch.setattr(chat.worker, "_write", _spy)
    asyncio.run(chat.worker._handle_envelope_body(BaseEnvelope(
        kind="chat.history", source=ServiceRef(name="hub", version="0", node="t"), correlation_id=uuid4(),
        payload={"id": "c1", "correlation_id": "c1", "source": "hub_orion", "prompt": "hi", "response": response,
                 "session_id": "s1", "client_meta": chat.client_meta,
                 "reasoning_trace": {"content": "because", "trace_role": "reasoning"}, **_run(1)}), bus=None))
    assert len(written) == traces


def _refusals(chat):
    from sqlalchemy import text

    with chat.engine.connect() as conn:
        return [tuple(r) for r in conn.execute(text(
            "SELECT turn_id, chat_correlation_id, run_id, attempt, saved_run_id, saved_attempt, reason "
            "FROM chat_reply_refusal ORDER BY refused_at"))]


def test_every_refused_reply_is_stored_once_with_its_reason(chat):
    chat.everything("live reply", LIVE)
    assert _refusals(chat) == []
    chat.everything("late durable reply", _run(1))
    assert _refusals(chat) == [("chat-c1-t1", "c1", "chat-c1", 1, None, None, "another_writer_saved")]


def test_an_earlier_attempt_and_a_live_reply_that_come_too_late_are_stored(chat):
    chat.everything("second try", _run(2))
    chat.everything("first try", _run(1))
    chat.everything("live reply", LIVE)
    assert _refusals(chat) == [("chat-c1-t1", "c1", "chat-c1", 1, "chat-c1", 2, "later_attempt_saved"),
                               ("c1", "c1", None, None, "chat-c1", 2, "another_writer_saved")]


def test_the_row_names_the_attempt_whose_text_it_holds(chat):
    from sqlalchemy import text

    def turn_id():
        with chat.engine.connect() as conn:
            return conn.execute(text(f'SELECT reply_turn_id FROM "{chat.table}"')).scalar()

    chat.everything("first try", _run(1))
    assert turn_id() == "chat-c1-t1"
    chat.message("assistant", "second try", _run(2))
    assert turn_id() == "chat-c1-t2"    # the message alone moves it
    chat.everything("first try", _run(1))
    assert turn_id() == "chat-c1-t2"


def test_a_refusal_that_can_not_be_stored_is_still_a_refusal(chat):
    from sqlalchemy import text

    chat.everything("live reply", LIVE)
    with chat.engine.begin() as conn:
        conn.execute(text("DROP TABLE chat_reply_refusal"))
    assert chat.everything("late durable reply", _run(1)) == [None, None, None]
    assert chat.saved() == ("live reply", None, None, ["live reply"])


@pytest.mark.asyncio
async def test_a_refusal_is_counted_as_a_choice_not_to_write_and_not_as_a_duplicate(chat, monkeypatch):
    worker, health = chat.worker, chat.worker.write_health
    chat.everything("live reply", LIVE)
    monkeypatch.setattr(health, "_enabled", True)
    outcome, token = health.begin_envelope("chat_history_log")
    try:
        assert await worker._write(worker.ChatHistoryLogSQL, None, {
            "id": "c1", "correlation_id": "c1", "source": "hub_orion", "prompt": "hi", "response": "late",
            "client_meta": chat.client_meta, **_run(1)}, {}) is False
        assert outcome.close() == "skipped"
    finally:
        health._CURRENT.reset(token)


def test_claudes_reply_to_a_help_request_is_kept_as_a_message_and_never_as_a_chat_turn(chat):
    """Issue #5685. chat_history_log readers take ``response`` as Orion's words; these are Claude's."""
    from orion.schemas.room_claude import CONTRACTOR_PEER_ROOM_ID
    from sqlalchemy import text

    def room_reply(message_id, corr, room_id):
        return chat.worker._write_row(chat.worker.ChatMessageSQL, {
            "message_id": message_id, "correlation_id": corr, "session_id": None, "role": "assistant",
            "content": "what Claude found", "speaker": "Claude", "client_meta": {
                "external_room": {"platform": "hub", "room_id": room_id},
                "external_responder": {"participant_id": "claude", "participant_name": "Claude"},
                "room_claude": {"request_id": "room-claude-req-1", "help_id": "self-now-effector-hunt"}}})

    assert room_reply("utt-help", "help-1", CONTRACTOR_PEER_ROOM_ID) is True
    assert room_reply("utt-help", "help-1", CONTRACTOR_PEER_ROOM_ID) is True    # delivered twice: still one row
    assert room_reply("utt-room", "room-1", "hub-direct") is True    # Juniper asked Claude in the chat: unchanged
    with chat.engine.connect() as conn:
        turns = conn.execute(text("SELECT id FROM chat_history_log")).scalars().all()
        kept = conn.execute(text(
            "SELECT content, metadata->'client_meta'->'room_claude'->>'help_id', "
            "metadata->'client_meta'->'external_responder'->>'participant_name' "
            "FROM chat_message WHERE id = 'utt-help'")).one()
        copies = conn.execute(text("SELECT count(*) FROM chat_message WHERE correlation_id = 'help-1'")).scalar()
    assert turns == ["room-1"]
    assert copies == 1
    assert tuple(kept) == ("what Claude found", "self-now-effector-hunt", "Claude")
