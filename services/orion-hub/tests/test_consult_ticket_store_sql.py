"""The consult ticket SQL against a real Postgres: ask -> claim -> finish, retries, and old answers.

On TEMP tables made by the three real migrations, in a transaction that is rolled back.
Set ``ORION_TEST_PG_URI`` to a throwaway Postgres (CI: ``orion-hub-consult-pg``); skipped when
unset (never connects to the live database, issue #5308)."""

from __future__ import annotations

import os
import pathlib

import pytest
import pytest_asyncio

from scripts import consult_loop as cl
from scripts import consult_tickets as ct

asyncpg = pytest.importorskip("asyncpg")

SQL = pathlib.Path(__file__).resolve().parents[3] / "services/orion-sql-db"


@pytest_asyncio.fixture
async def conn():
    dsn = os.environ.get("ORION_TEST_PG_URI", "").strip()
    if not dsn:
        pytest.skip("ORION_TEST_PG_URI not set")
    if "55432" in dsn:
        pytest.fail("refusing to run consult ticket SQL test against live port 55432")
    try:
        c = await asyncpg.connect(dsn, timeout=3)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no test Postgres: {exc}")
    tx = c.transaction()
    await tx.start()
    try:
        v1 = (SQL / "manual_migration_orion_consult_v1.sql").read_text()
        await c.execute(v1.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE"))
        belief = (SQL / "manual_migration_orion_consult_belief_v1.sql").read_text()
        await c.execute(belief.replace("INDEX CONCURRENTLY", "INDEX"))
        await c.execute("INSERT INTO orion_consult (consult_id, source_kind, source_ref, question, status, decision) "
                        "VALUES ('old', 'x', 'old', 'q', 'brief_sent', 'yes')")
        await c.execute((SQL / "manual_migration_orion_consult_ticket_v1.sql").read_text())
        assert await c.fetchval("SELECT relpersistence::text FROM pg_class WHERE oid = 'orion_consult'::regclass") == "t"
        for cid in ("a", "b"):
            await c.execute("INSERT INTO orion_consult (consult_id, source_kind, source_ref, question, status) "
                            "VALUES ($1, 'x', $1, 'q', 'brief_sent')", cid)
        yield c
    finally:
        await tx.rollback()
        await c.close()


@pytest.mark.asyncio
async def test_answers_from_before_the_migration_are_never_filed(conn):
    assert await ct.due(conn) == [] and await ct.claim(conn, "old") is None


@pytest.mark.asyncio
async def test_a_yes_asks_for_a_ticket_and_one_try_holds_it(conn):
    assert (await cl.decide(conn, "a", decision="yes", reason=None))["ticket_state"] == "waiting"
    assert await ct.due(conn) == ["a"]
    row = await ct.claim(conn, "a")
    assert row["ticket_attempts"] == 1 and await ct.claim(conn, "a") is None and await ct.due(conn) == []
    assert await ct.finish(conn, row, state="filed", url="u", error=None) == "filed"
    assert (await cl.get(conn, "a"))["ticket_url"] == "u" and await ct.claim(conn, "a") is None


@pytest.mark.asyncio
async def test_a_plain_no_asks_for_nothing(conn):
    assert (await cl.decide(conn, "a", decision="no", reason=None))["ticket_state"] is None


@pytest.mark.asyncio
async def test_discussion_leaves_the_brief_open_and_an_answer_mid_try_is_filed_next(conn):
    asked = await cl.discuss(conn, "a", note="why?")
    assert asked["discussion_at"] and asked["decision"] is None and asked["discussion_note"] == "why?"
    assert await cl.discuss(conn, "a", note="again") is None
    assert "a" in [r["consult_id"] for r in await cl.recent(conn, undecided_only=True)]
    row = await ct.claim(conn, "a")
    assert (await cl.decide(conn, "a", decision="no", reason=None))["ticket_state"] == "filing"
    assert await ct.claim(conn, "a") is None, "the answer must not start a second try beside the first"
    assert await ct.finish(conn, row, state="filed", url="u", error=None) == "waiting"
    again = await ct.claim(conn, "a")
    assert again["decision"] == "no" and again["ticket_url"] == "u"


@pytest.mark.asyncio
async def test_failed_tries_wait_then_stop_and_the_button_still_works(conn):
    await cl.decide(conn, "a", decision="yes", reason=None)
    row = await ct.claim(conn, "a")
    await ct.finish(conn, row, state="failed", url=None, error="down")
    assert await ct.due(conn) == []
    await conn.execute("UPDATE orion_consult SET ticket_tried_at = now() - interval '11 minutes'")
    assert await ct.due(conn) == ["a"]
    await conn.execute("UPDATE orion_consult SET ticket_attempts = $1", ct.AUTO_ATTEMPTS)
    assert await ct.due(conn) == []
    assert await ct.claim(conn, "a") is not None


@pytest.mark.asyncio
async def test_her_answer_gets_its_own_tries_and_the_button_asks_again(conn):
    await cl.discuss(conn, "a", note=None)
    row = await ct.claim(conn, "a")
    await conn.execute("UPDATE orion_consult SET ticket_attempts = $1", ct.AUTO_ATTEMPTS)
    await ct.finish(conn, row, state="failed", url=None, error="down")
    assert (await ct.ask_again(conn, "a"))["ticket_state"] == "failed", "a lost reply may still be saving a ticket"
    await conn.execute("UPDATE orion_consult SET ticket_tried_at = now() - interval '11 minutes'")
    assert (await ct.ask_again(conn, "a"))["ticket_state"] == "waiting" and await ct.ask_again(conn, "b") is None
    await cl.decide(conn, "a", decision="yes", reason=None)
    row = await ct.claim(conn, "a")
    await ct.finish(conn, row, state="failed", url=None, error="down")
    await conn.execute("UPDATE orion_consult SET ticket_tried_at = now() - interval '11 minutes'")
    assert await ct.due(conn) == ["a"], "the discussion's failures must not use up the answer's tries"


@pytest.mark.asyncio
async def test_a_try_whose_hub_died_is_taken_over_and_cannot_write_back(conn):
    await cl.decide(conn, "a", decision="yes", reason=None)
    dead = await ct.claim(conn, "a")
    await conn.execute("UPDATE orion_consult SET ticket_tried_at = now() - interval '6 minutes'")
    assert await ct.due(conn) == ["a"] and await ct.claim(conn, "a") is not None
    assert await ct.finish(conn, dead, state="failed", url=None, error="late") is None


@pytest.mark.asyncio
async def test_a_failure_no_retry_can_fix_is_left_for_the_button(conn):
    await cl.decide(conn, "a", decision="yes", reason=None)
    row = await ct.claim(conn, "a")
    await ct.finish(conn, row, state="failed", url=None, error="token", final=True)
    await conn.execute("UPDATE orion_consult SET ticket_tried_at = now() - interval '11 minutes'")
    assert await ct.due(conn) == [] and await ct.claim(conn, "a") is not None


@pytest.mark.asyncio
async def test_a_yes_whose_ticket_failed_stays_on_the_page_however_old(conn):
    """Nothing retries it by itself, so the button must not leave the page after 48 hours."""
    for cid in ("a", "b"):
        await cl.decide(conn, cid, decision="yes", reason=None)
        row = await ct.claim(conn, cid)
        await ct.finish(conn, row, state="failed" if cid == "a" else "filed", url=None, error=None, final=True)
    await conn.execute("UPDATE orion_consult SET updated_at = now() - interval '30 days', "
                       "created_at = now() - interval '30 days' WHERE consult_id IN ('a', 'b')")
    await conn.execute("UPDATE orion_consult SET updated_at = now() WHERE consult_id = 'old'")
    assert [r["consult_id"] for r in await cl.recent(conn, undecided_only=True, recent_hours=48)] == ["a", "old"]
    assert [r["consult_id"] for r in await cl.recent(conn, undecided_only=True, recent_hours=48, limit=1)] == ["a"]


@pytest.mark.asyncio
async def test_a_final_failure_of_the_discussion_does_not_use_up_a_yes_given_meanwhile(conn):
    await cl.discuss(conn, "a", note=None)
    row = await ct.claim(conn, "a")
    await cl.decide(conn, "a", decision="yes", reason=None)
    assert await ct.finish(conn, row, state="failed", url=None, error="token", final=True) == "waiting"
    assert (await cl.get(conn, "a"))["ticket_attempts"] == 0 and await ct.due(conn) == ["a"]


@pytest.mark.asyncio
async def test_dig_opens_a_consult_before_and_after_the_migration(conn):
    from orion.dig.consults import consult_sql

    sql = consult_sql("a")
    await cl.discuss(conn, "a", note="why?")
    after = await conn.fetchrow(sql)
    assert after["discussion_note"] == "why?" and after["discussion_at"]
    for name in ("discussion_at", "discussion_note", "ticket_url"):
        await conn.execute(f"ALTER TABLE orion_consult DROP COLUMN {name}")
    before = await conn.fetchrow(sql)
    assert before["consult_id"] == "a" and before["ticket_url"] is None
