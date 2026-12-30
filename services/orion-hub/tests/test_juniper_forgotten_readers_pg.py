"""What stands in for an answer she took back is never served as something she said (PR #6038, Orion's review of 2026-12-29).

"Juniper took this answer back." keeps voice ``juniper_said`` in its row. So each reader of memory words is run on real Postgres
before and after "Forget this": one memory still true, and one an update had retired, which the past-tense read serves.
Readers inside other services say ``status = 'active'`` in the query itself; they are listed in the PR report.
Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from test_ask_names_pg import ADMIN_DSN, REPO_ROOT, _run
from test_juniper_card_memory_pg import card, memory_tables

from orion.living_memory.sql import TEXTS_SQL
from orion.memory import lived_memory as lived
from orion.memory.episode import confirmation, supersede
from orion.memory.episode.card_answer import FORGOTTEN_STATEMENT, forget_answer, memory_id_for
from orion.memory.pages import juniper as juniper_page
from orion.memory.pages import lately, origin
from scripts import curiosity_ask_juniper as caj

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
NOW, THEN = "The tin one, it rattles.", "The green one, until it broke."
LINKAGE = "select memory_id, statement from episode_memory where statement is not null and invalid_reason is distinct from 'forgotten'"


async def _asked(pool, when):
    ids = [memory_id_for("now"), memory_id_for("then")]
    read = {
        "true now": await pool.fetch(lived.EPISODE_SQL),
        "ended": await pool.fetch(lived.EPISODE_ENDED_SQL),
        "true then": await lived.fetch_valid_at(pool, when),
        "true at some point": await lived.fetch_valid_during(pool, when - timedelta(days=2), when + timedelta(days=9)),
        "only what an update retired": await lived.fetch_valid_during(pool, when - timedelta(days=2), when + timedelta(days=9), retired_only=True),
        "the re-check by id": await lived.fetch_valid_during(pool, when - timedelta(days=2), when + timedelta(days=9), ids=ids),
        "rows a correction may retire": await pool.fetch(supersede.LIVE_ROWS_SQL),
        "the page about her": await pool.fetch(juniper_page.EPISODE_MEMORY_SQL.replace("%%", "%")),
        "the page about lately": await pool.fetch(lately.EPISODE_SQL),
        "the page about Orion": await pool.fetch(origin.EPISODE_SQL),
        "a person's memories": await pool.fetch(LINKAGE),
        "marks: dig marks, the reader of replies, the hand-read sheet": await _texts(pool, ids),
    }
    return {name: str([r if isinstance(r, lived.LivedRecord) else dict(r) for r in rows]) for name, rows in read.items()}


async def _texts(pool, ids):
    memories = TEXTS_SQL.split("UNION ALL")[0]
    return await pool.fetch(memories.replace("%(refs)s", "$1::text[]"), [f"episode_memory:{i}" for i in ids])


def test_no_reader_serves_the_line_that_stands_in_for_her_words(monkeypatch):
    async def body(pool, client, published):
        await memory_tables(pool)
        for ask_id, answer in (("now", NOW), ("then", THEN)):
            await card(pool, ask_id, status="answered", answer=answer)
        await caj.remember_card_answers(pool)
        await pool.execute("UPDATE episode_memory SET created_at = now() - interval '3 days'")
        await pool.execute("UPDATE episode_memory SET status = 'superseded', invalid_reason = 'update', invalid_at = now() WHERE memory_id = $1::uuid",
                           memory_id_for("then"))
        when = datetime.now(timezone.utc) - timedelta(hours=6)
        before = await _asked(pool, when)
        # The readers do read these rows: each one that can serve a card memory serves it now.
        assert {n for n, text in before.items() if "rattles" in text} == set(before) - {
            "ended", "only what an update retired", "the page about Orion"}
        assert {n for n, text in before.items() if "until it broke" in text} >= {"true then", "only what an update retired", "the re-check by id"}

        for ask_id in ("now", "then"):
            async with pool.acquire() as conn, conn.transaction():
                assert await forget_answer(conn, ask_id) is True
        assert [tuple(r) for r in await pool.fetch("SELECT statement, voice, status FROM episode_memory")] == [
            (FORGOTTEN_STATEMENT, "juniper_said", "retired")] * 2
        after = await _asked(pool, when)
        assert {n: text for n, text in after.items() if text != "[]"} == {}
    _run(body, monkeypatch)


def test_undoing_an_update_does_not_bring_it_back_and_no_card_asks_about_it(monkeypatch):
    async def body(pool, client, published):
        import psycopg
        from psycopg.rows import dict_row

        await memory_tables(pool)
        for ask_id, answer in (("now", NOW), ("then", THEN)):
            await card(pool, ask_id, status="answered", answer=answer)
        await caj.remember_card_answers(pool)
        old, new = memory_id_for("then"), memory_id_for("now")
        await pool.execute("UPDATE episode_memory SET status = 'superseded', invalid_reason = 'update', invalid_at = now() WHERE memory_id = $1::uuid", old)
        await pool.execute("INSERT INTO episode_memory_event (event_id, memory_id, op, actor, evidence) VALUES (gen_random_uuid(), $1::uuid, $2, 't', $3::jsonb)",
                           old, supersede.OP_SUPERSEDED, json.dumps({"superseded_by": new, "prior_confirmation_state": "auto"}))
        async with pool.acquire() as conn, conn.transaction():
            await forget_answer(conn, "then")
        dsn = ADMIN_DSN.rsplit("/", 1)[0] + "/" + await pool.fetchval("SELECT current_database()")
        async with await psycopg.AsyncConnection.connect(dsn, row_factory=dict_row) as conn:
            assert await supersede.undo_link(conn, old_id=old, new_id=new, actor="t", note="") is None
        assert await pool.fetchval("SELECT status FROM episode_memory WHERE memory_id = $1::uuid", old) == "retired"
        async with pool.acquire() as conn:
            assert await confirmation.open_cards(conn) == []
    _run(body, monkeypatch)


def test_the_script_reads_with_the_query_tested_here():
    assert LINKAGE in (REPO_ROOT / "scripts" / "run_person_linkage.py").read_text()
