"""Outreach reads the speaker of a chat row (orion/schemas/said.py), against a REAL Postgres.

A row with no speaker, or 'juniper', is hers as before. An 'unknown' row is not her speaking and not a topic to bring her. A
clip from the car that is only assumed hers counts as her speaking, but never carries her name. ``ORION_TEST_PG_URI`` must be a
throwaway database. Every row is invented.
"""
from __future__ import annotations

import os
import time
from uuid import uuid4

import pytest

PG = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI (throwaway database) required")

SAID = {"not recorded": (None, None, None), "juniper": ("juniper", "assumed", "hub"), "unknown": ("unknown", "none", "car"),
        "car, assumed": ("juniper", "assumed", "car")}
SHE_SPOKE, SHE_SAID = {"not recorded", "juniper", "car, assumed"}, {"not recorded", "juniper"}


@pytest.fixture
def put(monkeypatch):
    from sqlalchemy import create_engine, text

    from scripts import pg_engine

    schema = "who_spoke_" + uuid4().hex[:10]
    engine = create_engine(PG, connect_args={"options": f"-c search_path={schema}"})
    with engine.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{schema}"'))
        c.execute(text("CREATE TABLE chat_history_log (correlation_id text, session_id text, source text, prompt text, response text,"
                       " client_meta jsonb, created_at timestamp, speaker text, speaker_basis text, door text)"))
    monkeypatch.setattr(pg_engine, "get_engine", lambda: engine)

    def one(kind: str, prompt: str = "How is the kiln?"):
        speaker, basis, door = SAID[kind]
        with engine.begin() as c:
            c.execute(text("TRUNCATE chat_history_log"))
            c.execute(text("INSERT INTO chat_history_log VALUES ('c', 's', 'hub_orion', :p, 'Still warm.', '{}',"
                           " (now() AT TIME ZONE 'UTC') - interval '5 minutes', :s, :b, :d)"),
                      {"p": prompt, "s": speaker, "b": basis, "d": door})

    one.engine = engine
    try:
        yield one
    finally:
        with engine.begin() as c:
            c.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        engine.dispose()


def counted(put, hit) -> set[str]:
    out = set()
    for kind in SAID:
        put(kind)
        if hit():
            out.add(kind)
    return out


def test_only_a_turn_that_may_be_hers_is_her_speaking(put):
    from scripts import endogenous_outreach as eo

    assert counted(put, lambda: eo._seconds_since_juniper_spoke() is not None) == SHE_SPOKE
    assert counted(put, lambda: eo._juniper_spoke_since(time.time() - 3600)) == SHE_SPOKE


@pytest.mark.parametrize("session_id", ["s", None])
def test_recent_talk_gives_her_name_only_to_her_words(put, session_id):
    from scripts import endogenous_outreach as eo

    roles = {}
    for kind in SAID:
        put(kind)
        roles[kind] = [role for role, _ in eo._fetch_recent_turns(session_id)]
    assert roles == {"not recorded": ["Juniper", "Orion"], "juniper": ["Juniper", "Orion"], "unknown": [],
                     "car, assumed": ["Someone at the car", "Orion"]}
    put("not recorded", prompt="")
    assert [role for role, _ in eo._fetch_recent_turns(session_id)] == ["Orion"]  # Orion's own line stays


def test_a_thread_somebody_else_began_is_no_topic_for_her(put):
    from sqlalchemy import text

    from scripts.outreach_world_topics import CHAT_SQL

    sql = CHAT_SQL.replace("$2::text[]", "ARRAY['hub_orion']").replace("$1", "'2020-01-01'")

    def hit():
        with put.engine.connect() as c:
            return c.execute(text(sql)).fetchall()

    assert counted(put, hit) == SHE_SAID


def test_only_her_reply_is_shown_under_a_curiosity_run(put):
    from sqlalchemy import text

    from scripts.curiosity_run_store import CHAT_SQL

    sql = CHAT_SQL.replace("$1::text[]", "ARRAY['run-key']")

    def hit():
        with put.engine.begin() as c:
            c.execute(text("""UPDATE chat_history_log SET client_meta = '{"in_reply_to": "run-key"}'"""))
            return c.execute(text(sql)).fetchall()

    assert counted(put, hit) == SHE_SAID


def test_the_paint_notice_knows_whose_words_it_quotes(put):
    import asyncio
    from contextlib import asynccontextmanager

    import asyncpg
    from sqlalchemy import text

    from scripts.paint_routes import PostgresPaintStore

    with put.engine.begin() as c:
        schema = c.execute(text("SELECT current_schema()")).scalar()
        c.execute(text("CREATE TABLE harness_turn_trace (correlation_id text, chat_correlation_id text, workflow text, run_artifact jsonb,"
                       " created_at timestamptz)"))

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            conn = await asyncpg.connect(PG, server_settings={"search_path": schema})
            try:
                yield conn
            finally:
                await conn.close()

    seen = {}
    for kind in SAID:
        put(kind)
        seen[kind] = asyncio.run(PostgresPaintStore(Pool()).load_turn("c"))["asker"]
    assert seen == {"not recorded": "Juniper", "juniper": "Juniper", "unknown": "Someone at the car", "car, assumed": "Someone at the car"}
