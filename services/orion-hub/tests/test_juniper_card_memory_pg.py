"""Juniper's answer to one of Orion's own cards becomes one lived memory (design of 2026-12-29, acceptance checks 4, 6 and 9),
through the real Hub answer route and real Postgres.

Set ORION_MEMORY_EPISODE_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone

import pytest
from test_ask_names_pg import ADMIN_DSN, REPO_ROOT, SQL_DIR, _run

from orion.curiosity.wonder import WONDER_ASK_KIND
from orion.memory.episode.card_answer import memory_id_for
from orion.memory.lived_memory import EPISODE_SQL, KIND_EPISODE, records_from_rows
from orion.memory.pages import juniper as juniper_page
from orion.temporal_self.sources import memory_episode
from scripts import curiosity_ask_juniper as caj

pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_MEMORY_EPISODE_TEST_DATABASE_URL not set")
MEMORY_SQL = ("manual_migration_episode_memory_v1.sql", "manual_migration_episode_memory_temporal_v1.sql",
              "manual_migration_juniper_guess_v1.sql")
ANSWER = "The tin one.\n\nIt rattles, and I LIKE that it rattles."


async def memory_tables(pool):
    for f in MEMORY_SQL:
        await pool.execute((SQL_DIR / f).read_text())


async def card(pool, ask_id, kind="curiosity_question", *, status="open", answer=None, question="Which kettle do you reach for?"):
    await pool.execute(
        "INSERT INTO orion_ask (ask_id, question, status, answer, answered_at, source_kind, source_ref, created_at, expires_at, answer_detail) "
        "VALUES ($1, $2, $3, $4, CASE WHEN $4::text IS NULL THEN NULL ELSE now() - interval '2 days' END, $5, 'curiosity_run:' || $1, "
        "now() - interval '3 days', now() + interval '4 days', '{\"why\": \"I only have the picture.\"}')",
        ask_id, question, status, answer, kind)


@pytest.mark.parametrize("kind", ["curiosity_question", WONDER_ASK_KIND])
def test_one_answer_makes_one_memory_with_her_exact_words(monkeypatch, kind):
    async def body(pool, client, published):
        await memory_tables(pool)
        await card(pool, "c1", kind)
        assert (await client.post("/api/asks/c1/answer", json={"answer": ANSWER})).status_code == 200
        row = dict(await pool.fetchrow("SELECT * FROM episode_memory"))
        assert str(row["memory_id"]) == memory_id_for("c1") and ANSWER in row["statement"]
        assert (row["purpose"], row["voice"], row["channel"], row["status"], row["episode_id"]) == (
            "about_juniper", "juniper_said", "juniper_card", "active", None)
        assert row["occurred_at"] == await pool.fetchval("SELECT answered_at FROM orion_ask")
        # Low stakes and 'auto': confirmation.py opens a "is this memory right?" card for neither.
        assert (row["stakes"], row["confirmation_state"]) == ("low", "auto")
        ev = dict(await pool.fetchrow("SELECT * FROM episode_memory_evidence"))
        assert (ev["source_kind"], ev["source_id"], ev["quote"], ev["verified"]) == ("orion_ask", "c1", ANSWER, True)
        assert json.loads(await pool.fetchval("SELECT answer_detail FROM orion_ask"))["why"]  # the card keeps its why

        before = await pool.fetchval("SELECT max(updated_at) FROM episode_memory")
        assert await caj.remember_card_answers(pool) == 0
        assert [await pool.fetchval(f"SELECT count(*) FROM {t}") for t in
                ("episode_memory", "episode_memory_evidence", "episode_memory_event")] == [1, 1, 1]
        assert await pool.fetchval("SELECT max(updated_at) FROM episode_memory") == before
    _run(body, monkeypatch)


def test_answers_from_before_are_picked_up_and_a_pass_is_not_a_memory(monkeypatch):
    async def body(pool, client, published):
        await memory_tables(pool)
        await card(pool, "old1", status="answered", answer="The blue door, always the blue door.")
        await card(pool, "old2", WONDER_ASK_KIND, status="answered", answer="Because it squeaks.")
        await card(pool, "gone", status="expired")
        await card(pool, "never", status="withdrawn")
        await card(pool, "blank", status="answered", answer="  ")
        await card(pool, "camera", "vision_individual", status="answered", answer="Somebody Invented")
        await card(pool, "pass")
        assert (await client.post("/api/asks/pass/dismiss")).status_code == 200
        assert await caj.remember_card_answers(pool) == 2 and await caj.remember_card_answers(pool) == 0
        made = {r["source_id"] for r in await pool.fetch("SELECT source_id FROM episode_memory_evidence")}
        assert made == {"old1", "old2"}
        assert await pool.fetchval("SELECT count(*) FROM juniper_guess") == 0
    _run(body, monkeypatch)


def test_a_memory_that_cannot_be_written_never_loses_her_answer(monkeypatch):
    async def body(pool, client, published):  # no memory tables at all
        await card(pool, "c1")
        assert (await client.post("/api/asks/c1/answer", json={"answer": ANSWER})).status_code == 200
        assert await pool.fetchval("SELECT answer FROM orion_ask") == ANSWER
        await memory_tables(pool)
        assert await caj.remember_card_answers(pool) == 1
    _run(body, monkeypatch)


def test_switched_off_nothing_is_written(monkeypatch):
    async def body(pool, client, published):
        await memory_tables(pool)
        await card(pool, "c1")
        from scripts.settings import settings  # here, not at the top: other Hub tests drop scripts.* from sys.modules
        monkeypatch.setattr(settings, "HUB_ASK_ANSWER_MEMORY_ENABLED", False)
        assert (await client.post("/api/asks/c1/answer", json={"answer": ANSWER})).status_code == 200
        assert await pool.fetchval("SELECT count(*) FROM episode_memory") == 0
    _run(body, monkeypatch)


def test_recall_the_nightly_page_and_the_timeline_all_return_it(monkeypatch):
    """The three readers the design counts on, by their own SQL."""
    async def body(pool, client, published):
        await memory_tables(pool)
        await card(pool, "c1", status="answered", answer=ANSWER)
        await caj.remember_card_answers(pool)
        lived = records_from_rows(KIND_EPISODE, [dict(r) for r in await pool.fetch(EPISODE_SQL)])
        assert [r.record_id for r in lived] == [memory_id_for("c1")] and "it rattles" in lived[0].text.lower()

        import psycopg
        from psycopg.rows import dict_row

        dsn = ADMIN_DSN.rsplit("/", 1)[0] + "/" + await pool.fetchval("SELECT current_database()")
        durable = str(REPO_ROOT / "services" / "orion-durable-runs" / "app" / "temporal_self_sources.py")
        source = open(durable, encoding="utf-8").read().split('SourceQuery("memory_episode", """')[1].split('"""')[0]
        with psycopg.connect(dsn, row_factory=dict_row) as conn:
            page = conn.execute(juniper_page.EPISODE_MEMORY_SQL).fetchall()
            assert [str(r["memory_id"]) for r in page] == [memory_id_for("c1")] and ANSWER in page[0]["statement"]
            conn.execute("CREATE TABLE IF NOT EXISTS grammar_acts (act_id text, actor text, object_ref text, correlation_id text, created_at timestamptz)")
            now = datetime.now(timezone.utc)
            rows = conn.execute(source, {"lo": now - timedelta(days=1), "hi": now + timedelta(days=1)}).fetchall()
        event = memory_episode(rows[0])
        assert event.source_ref == memory_id_for("c1") and event.related_refs == []
        assert "rattles" not in event.model_dump_json()
    _run(body, monkeypatch)
