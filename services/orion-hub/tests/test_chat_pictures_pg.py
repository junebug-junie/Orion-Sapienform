"""A sent daydream picture comes back in the tray after a reload: real delivery, real SQL, real route.

The two stored ids differ on purpose. orion-notify gives its row a new correlation id, so a lookup by
correlation id found nothing on the live Hub (0 of 439 rows, 2026-12-22) while a test with one made-up id passed.

Runs only when ``ORION_TEST_PG_URI`` points at a throwaway Postgres; orion-hub-office-reach-out-pg.yml runs it.
"""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

PG = os.getenv("ORION_TEST_PG_URI", "")
needs_pg = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
SHA = "ab" * 32


@needs_pg
def test_a_sent_picture_comes_back_through_the_tray_route(monkeypatch) -> None:
    from sqlalchemy import create_engine, text

    import scripts.chat_history as chat_history
    from scripts import api_routes
    from scripts.chat_pictures import daydream_picture
    from scripts.endogenous_outreach import EndogenousOutreach

    engine = create_engine(PG)
    monkeypatch.setenv("POSTGRES_URI", PG)
    envelopes, notified = [], []

    async def capture(_bus, envs, **_kw):
        envelopes.extend(envs)

    def chat_message(**kw):
        notified.append(kw)
        return SimpleNamespace(ok=True, notification_id=uuid4())

    monkeypatch.setattr(chat_history, "publish_chat_history", capture)
    outreach = EndogenousOutreach.__new__(EndogenousOutreach)
    outreach._bus = object()
    outreach._connections = {}
    outreach.notify_client = SimpleNamespace(chat_message=chat_message)
    picture = daydream_picture(SHA, "A brass orrery")
    for pictures in ([picture], None):
        asyncio.run(outreach._deliver(
            text="hello", session_id="s", correlation_id=str(uuid4()), unsolicited=False, pictures=pictures))

    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS chat_history_log (id varchar, correlation_id varchar, client_meta jsonb)"))
        conn.execute(text("DELETE FROM chat_history_log"))
        for env in envelopes:  # what orion-sql-writer stores: the envelope id, and client_meta as sent
            conn.execute(text("INSERT INTO chat_history_log (id, correlation_id, client_meta) "
                              "VALUES (:c, :c, CAST(:m AS jsonb))"),
                         {"c": str(env.correlation_id), "m": json.dumps(env.payload.client_meta)})

    resp = MagicMock()
    resp.json.return_value = [
        {"message_id": str(kw["message_id"]), "correlation_id": str(uuid4())} for kw in notified]
    monkeypatch.setattr(api_routes.requests, "get", MagicMock(return_value=resp))
    monkeypatch.setattr(api_routes.settings, "NOTIFY_BASE_URL", "http://notify")

    with_picture, without = api_routes.api_chat_messages(limit=100, status="open", tag="endogenous_outreach")
    assert with_picture["attachments"] == [picture]
    assert "attachments" not in without


@needs_pg
def test_a_slow_read_gives_the_messages_back_without_pictures(monkeypatch) -> None:
    """The real read, stopped by Postgres's own limit."""
    import time

    from scripts import chat_pictures

    monkeypatch.setenv("POSTGRES_URI", PG)
    monkeypatch.setattr(chat_pictures, "STATEMENT_TIMEOUT_MS", 300)
    monkeypatch.setattr(chat_pictures, "_META_SQL", "SELECT pg_sleep(20)::text AS message_id, :ids AS client_meta")
    chat_pictures._engine.cache_clear()
    rows = [{"message_id": "a"}]
    started = time.monotonic()
    try:
        with pytest.raises(Exception, match="statement timeout"):
            chat_pictures._fetch_meta(["a"])
        assert chat_pictures.add_pictures(rows) == rows
    finally:
        chat_pictures._engine.cache_clear()
    assert time.monotonic() - started < 10
