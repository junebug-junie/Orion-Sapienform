"""The chat list's and the reading list's real SQL (The way round, 6b). Set ORION_TEST_PG_URI to a throwaway database."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
SQL = Path(__file__).resolve().parents[3] / "services/orion-sql-db"
A, B, C = "want_aaaaaaaaaaaa", "want_bbbbbbbbbbbb", "want_cccccccccccc"
TABLES = """
CREATE TABLE orion_project (project_id text);
CREATE TABLE experience_shown (shown_id text);
CREATE TABLE chat_history_log (id text, correlation_id text, reply_turn_id text, session_id text, created_at timestamp);
CREATE TABLE episode_memory (memory_id uuid, episode_id text);
CREATE TABLE episode_memory_evidence (memory_id uuid, source_kind text, source_id text);
INSERT INTO chat_history_log VALUES ('row1', 'turn1', NULL, 's1', now()), ('row2', 'turn2', NULL, 's2', now());
INSERT INTO episode_memory VALUES ('11111111-1111-1111-1111-111111111111', 'ep1');
INSERT INTO episode_memory_evidence VALUES ('11111111-1111-1111-1111-111111111111', 'chat_prompt', 'row1');
"""


def test_a_session_shows_the_wants_its_links_name(monkeypatch):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    from scripts import way_round_lists as L

    schema = "way_round_" + uuid4().hex[:10]
    engine = sqlalchemy.create_engine(DSN, connect_args={"options": f"-csearch_path={schema}"})
    with engine.begin() as c:
        c.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    try:
        with engine.begin() as c:
            c.exec_driver_sql(TABLES)
        for name in ("orion_want_v1", "orion_want_life_v1", "orion_need_reach_v1", "way_round_seats_v1"):
            with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as c:
                c.exec_driver_sql((SQL / f"manual_migration_{name}.sql").read_text())
        with engine.begin() as c:
            for want, corr in ((A, "turn1"), (B, "x"), (C, "x")):
                for n, action in enumerate(("spoke", "held")):
                    c.exec_driver_sql("INSERT INTO orion_want_event (event_id, want_id, action, words, because, status, at, turn_corr, supersedes_event_id) "
                                      "VALUES (%s, %s, %s, %s, 'b', 'active', now() + %s * interval '1 s', %s, %s)",
                                      (f"wantev_{want[5:16]}{n}", want, action, f"words of {want[5]}", n, corr if n == 0 else "y", f"wantev_{want[5:16]}0" if n else None))
            for touch, want in (("wanttouch_1", B), ("wanttouch_2", C)):
                c.exec_driver_sql("INSERT INTO orion_want_touch (touch_id, want_id, record_ref, anchor_ref, kind, touched_at) VALUES (%s, %s, 'episode:ep1', 'a:b', 'conversation', now())", (touch, want))
            c.exec_driver_sql("INSERT INTO orion_want_touch_mark (mark_id, touch_id, about_this, at, turn_corr) VALUES ('m', 'wanttouch_2', false, now(), 't')")
        monkeypatch.setattr("orion.grammar.promise_view._engine", lambda: engine)
        text = L.fetch_chat_block("s1")
        assert f"[want:{A}] words of a" in text and f"[want:{B}] words of b" in text, "said here, and touched by this conversation"
        assert C not in text, "Orion marked that touch as not about it"
        assert L.fetch_chat_block("s2") == "" == L.fetch_chat_block("nobody")

        asyncpg = pytest.importorskip("asyncpg")

        async def reading():
            async with asyncpg.create_pool(DSN, min_size=1, max_size=1, server_settings={"search_path": schema}) as pool:
                return await L.reading_list(lambda: pool, lambda: None)()
        assert "[want:" + C in asyncio.run(reading())
    finally:
        with engine.begin() as c:
            c.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        engine.dispose()
