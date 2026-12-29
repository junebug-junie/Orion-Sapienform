"""The two reads that decide what Orion sees and what may leave, against a real Postgres and the real migration.

``ORION_TEST_PG_URI`` must be a throwaway server. The test makes a database of its own and drops it.

    timeout 900 docker run --rm --init --name threads-pg -e POSTGRES_PASSWORD=t -p 127.0.0.1:55519:5432 postgres:16-alpine
    ORION_TEST_PG_URI=postgresql://postgres:t@127.0.0.1:55519/postgres pytest orion/memory/threads/tests/test_reads_pg.py
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import timedelta
from pathlib import Path

import pytest

from orion.hub.chat_threads import load_block
from orion.memory import mesh_edge
from orion.memory.threads.store import save_moves
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid

PG = os.getenv("ORION_TEST_PG_URI", "")
pytestmark = pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
MIGRATION = Path(__file__).resolve().parents[4] / "services/orion-sql-db/manual_migration_chat_threads_v1.sql"
NOW = at(3)
# The columns of the live tables that the two reads use.
CHAT = """
CREATE TABLE chat_history_log (correlation_id text PRIMARY KEY, source text, session_id text, turn_origin text, client_meta jsonb, prompt text, response text,
                               created_at timestamp);
CREATE TABLE chat_turn_path (chat_correlation_id text PRIMARY KEY, path text, session_id text, message text, claimed_at timestamptz);
"""


def _with_db(body):
    asyncpg = pytest.importorskip("asyncpg")

    async def run():
        name = f"threads_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(PG)
        await admin.execute(f'CREATE DATABASE "{name}"')
        dsn = PG.rsplit("/", 1)[0] + f"/{name}"
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        try:
            async with pool.acquire() as conn:
                await conn.execute(CHAT)
                await conn.execute(MIGRATION.read_text())
            await body(pool, dsn)
        finally:
            await pool.close()
            await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(run())


async def _say(conn, turn, hours, prompt="hello", response="hi", source="hub_orion", meta=None):
    await conn.execute("INSERT INTO chat_history_log VALUES ($1, $2, 's', NULL, $3::jsonb, $4, $5, $6)", turn, source, json.dumps(meta or {}), prompt, response,
                       at(hours).replace(tzinfo=None))


async def _kept(conn, turn, outcome="kept", attempts=1, refused=0, asked=None):
    await conn.execute("INSERT INTO chat_thread_keep (turn_id, outcome, attempts, refused, asked_at, finished_at) VALUES ($1, $2, $3, $4, $5, $6)", turn, outcome,
                       attempts, refused, asked, None if outcome == "waiting" else NOW)


LIMP = [move("opens", "limp", at(0), "t0", "The dog is limping"), move("asks", "limp", at(0.1), "t1", "Which leg?", "orion", owed_by="juniper")]


def test_the_block_is_read_from_the_real_tables():
    async def body(pool, dsn):
        async with pool.acquire() as conn:
            for turn, hours in (("t0", 0), ("t1", 0.1), ("t2", 2.9)):
                await _say(conn, turn, hours)
                await _kept(conn, turn)
            await _say(conn, "guest", 2.95, source="retro_guest")
            # An old thread joined to a new one has to come along, or the joined thread would lose its first half.
            old = move("opens", "vet", at(days=-200), "v0", "We should see the vet")
            joined = fix("join", "limp", at(2), "t1", other_thread=tid("vet"), made_in_turn="o1")
            forgotten = move("opens", "forgotten", at(days=-200), "f0", "Something from long ago")
            async with conn.transaction():
                await save_moves(conn, [thread("limp", "The dog's limp"), thread("vet", "The vet"), thread("forgotten")], [*LIMP, old, joined, forgotten])
        block = await load_block("c", NOW, pool=pool, timeout_sec=10)
        assert block.health == "ok" and block.thread_ids == (str(tid("vet")),)
        assert "kept up to 11:54, nothing waiting" in block.text and "- The vet" in block.text and '"Which leg?"' in block.text

        async with pool.acquire() as conn:
            await _say(conn, "t3", 2.95)
            await conn.execute("INSERT INTO chat_turn_path VALUES ('lost', 'durable', 's', 'her words', $1), ('young', 'durable', 's', 'just sent', $2)",
                               NOW - timedelta(minutes=40), NOW - timedelta(minutes=5))
        # One saved and not read, and one durable message whose reply never came. The one sent five minutes ago is still being answered.
        assert "2 messages not read yet, last kept 11:54" in (await load_block("c", NOW, pool=pool, timeout_sec=10)).text
        async with pool.acquire() as conn:
            await _kept(conn, "t3", "waiting", 0, 1, NOW - timedelta(minutes=5))
        assert (await load_block("c", NOW, pool=pool, timeout_sec=10)).health == "waiting"
        async with pool.acquire() as conn:
            await conn.execute("DROP TABLE chat_thread_keep")
        assert (await load_block("c", NOW, pool=pool, timeout_sec=10)).health == "unread"      # and not "nothing open"

    _with_db(body)


def test_the_guard_reads_every_place_a_thread_keeps_words():
    psycopg2 = pytest.importorskip("psycopg2")

    async def body(pool, dsn):
        told = "The dog hurt his back leg the day the replies were fixed"
        async with pool.acquire() as conn:
            async with conn.transaction():
                await save_moves(conn, [thread("limp", "A title that is long enough to matter")], [
                    move("opens", "limp", at(0), "t0", "He will not put weight on it"),
                    fix("let_go", "limp", at(1), "t0", made_in_turn="o1", because="She asked me to forget all about the kettle")])
            await conn.execute("INSERT INTO chat_thread_keep (turn_id, outcome, raw_answer, dropped, finished_at) VALUES ('t0', 'failed', $1, $2::jsonb, now())",
                               json.dumps({"moves": [{"quote": "my cousin is moving to Quillville soon"}]}),
                               json.dumps([{"reason": "x", "offered": {"quote": "the boat keys fell into the lake"}}]))
            await conn.execute("INSERT INTO chat_thread_night (day, outcome, refused, prompt_version, latency_ms, finished_at) "
                               "VALUES ('2026-03-02', 'done', $1::jsonb, 'p', 1, now())", json.dumps([{"reason": "x", "offered": {"gist": "they never found the old boat"}}]))
            await conn.execute("INSERT INTO chat_thread_telling (thread_id, version, title, gist, story, why_now, created_at) VALUES ($1, 1, 'T', 'G', $2::jsonb, 'first', now())",
                               tid("limp"), json.dumps([{"id": "s1", "text": told}]))
        telling_part = mesh_edge.GUARD_MEMORY_SQL[mesh_edge.GUARD_MEMORY_SQL.index("SELECT 'thread_telling:'"):]

        def read(sql):
            conn = psycopg2.connect(dsn)
            try:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    return cur.fetchall()
            finally:
                conn.close()

        lived = dict(await asyncio.to_thread(read, telling_part))
        guard = mesh_edge.MeshEdgeGuard.from_texts(lived.items())
        guard.chat = mesh_edge.chat_guard([], [], [r[0] for r in await asyncio.to_thread(read, mesh_edge.THREAD_WORDS_SQL)])
        assert {h.source for h in guard.find(f"I heard: {told}!")} == {f"thread_telling:{tid('limp')}:v1"}      # an email is refused too
        assert guard.find("she asked me to forget all about the kettle")
        for words in ("A title that is long enough to matter", "he will not put weight on it", "my cousin is moving to quillville soon",
                      "the boat keys fell into the lake", "they never found the old boat"):
            assert guard.public_hits(words) and not guard.find(words), words

    _with_db(body)
