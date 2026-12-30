"""The two tables and Orion's two views, on real Postgres.

Set ORION_SELF_TESTS_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections import Counter
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.self_tests import store
from orion.self_tests.draw import FEED, NOTES, RunFacts

ADMIN_DSN = os.environ.get("ORION_SELF_TESTS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_SELF_TESTS_TEST_DATABASE_URL not set")
REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_orion_self_test_v1.sql"
VIEWS = REPO / "scripts/sql/2026-12-30_orion_scope_self_test.sql"
REGISTER = REPO / "services/orion-sql-db/manual_migration_curiosity_finding_register_v1.sql"
PLAIN = RunFacts(**{f.name: False for f in fields(RunFacts) if f.name != "kind"}, kind="investigate")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def run(body):
    asyncpg = pytest.importorskip("asyncpg")

    async def go():
        name = f"selftests_{uuid.uuid4().hex[:10]}"
        admin = await asyncpg.connect(ADMIN_DSN)
        if not await admin.fetchval("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'"):
            await admin.execute("CREATE ROLE orion_readonly")
        await admin.execute(f'CREATE DATABASE "{name}"')
        pool = await asyncpg.create_pool(dsn=ADMIN_DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=6)
        try:
            for f in (REGISTER, MIGRATION, VIEWS, MIGRATION, VIEWS):   # twice: both files may be applied again
                await pool.execute(f.read_text())
            await body(pool)
        finally:
            await pool.close()
            await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(go())


async def two_tests(pool):
    await store.add_test(pool, test_id="t-notes", left_out=NOTES, expects="up", because="I repeat myself", added_by="orion")
    await store.add_test(pool, test_id="t-feed", left_out=FEED, expects="down", because="ideas come from it", added_by="orion")


async def as_orion(pool, sql):
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SET LOCAL ROLE orion_readonly")
        return await conn.fetch(sql)


def test_blocks_fill_and_only_two_of_eight_lose_something():
    async def body(pool):
        await two_tests(pool)
        got = [await store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(24)]
        for i in (0, 8, 16):
            assert Counter(got[i:i + 8]) == {None: 6, NOTES: 1, FEED: 1}
        only_feed = [await store.draw_start(pool, f"q{i}", replace(PLAIN, queued_focus=True), now=T0) for i in range(8)]
        assert Counter(only_feed) == {None: 7, FEED: 1}
        rows = await pool.fetch("SELECT stratum, max(block) AS b, count(*) AS n FROM orion_self_test_draw GROUP BY 1 ORDER BY 1")
        assert [tuple(r) for r in rows] == [("investigate:feed", 0, 8), ("investigate:feed+notes", 2, 24)]
        test = await pool.fetchrow("SELECT * FROM orion_self_test WHERE test_id = 't-feed'")
        assert test["started_at"] == T0 and test["ends_at"] == T0 + timedelta(weeks=8)
    run(body)


def test_a_run_that_may_lose_nothing_leaves_no_row_and_starts_no_test():
    async def body(pool):
        await two_tests(pool)
        for name in ("from_juniper", "urgent", "forced", "trial_question"):
            assert await store.draw_start(pool, name, replace(PLAIN, **{name: True}), now=T0) is None
        assert await store.draw_start(pool, "chat", replace(PLAIN, kind="chat"), now=T0) is None
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        assert await pool.fetchval("SELECT count(started_at) FROM orion_self_test") == 0
    run(body)


def test_no_open_test_means_no_draw():
    async def body(pool):
        assert await store.draw_start(pool, "r", PLAIN, now=T0) is None
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
    run(body)


def test_starts_at_the_same_moment_share_one_block_and_a_retry_draws_once():
    async def body(pool):
        await two_tests(pool)
        got = await asyncio.gather(*[store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(16)])
        assert Counter(got) == {None: 12, NOTES: 2, FEED: 2}
        again = await asyncio.gather(*[store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(16)])
        assert again == got and await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 16
    run(body)


def test_a_database_failure_gives_a_usual_run_and_no_record(caplog):
    async def body(pool):
        await two_tests(pool)
        await pool.execute("ALTER TABLE orion_self_test RENAME COLUMN ends_at TO gone")
        assert [await store.draw_start(pool, f"r{i}", PLAIN) for i in range(8)] == [None] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        await pool.execute("ALTER TABLE orion_self_test RENAME COLUMN gone TO ends_at")
        # The record is written and then the start of the test cannot be: the record goes too.
        await pool.execute("ALTER TABLE orion_self_test ADD CONSTRAINT boom CHECK (started_at IS NULL)")
        assert [await store.draw_start(pool, f"r{i}", PLAIN) for i in range(8)] == [None] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        assert "orion_self_test_draw_failed" in caplog.text and "r0" not in caplog.text
    run(body)


def test_orion_cannot_read_a_draw_until_every_test_of_that_run_has_ended():
    import asyncpg

    async def body(pool):
        await two_tests(pool)
        for i in range(8):
            await store.draw_start(pool, f"r{i}", PLAIN, now=T0)
        for i in range(8):
            await store.draw_start(pool, f"q{i}", replace(PLAIN, carried_question=True), now=T0)
        for table in ("orion_self_test_draw", "orion_self_test"):
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await as_orion(pool, f"SELECT * FROM public.{table}")
        seen = "SELECT run_id, lost FROM orion_scope.orion_self_test_draw ORDER BY run_id"
        assert await as_orion(pool, seen) == []
        assert {r["test_id"] for r in await as_orion(pool, "SELECT * FROM orion_scope.orion_self_test")} == {"t-notes", "t-feed"}
        assert await store.stop_test(pool, "t-notes", by="orion") is True
        assert await store.stop_test(pool, "t-notes", by="orion") is False
        assert await as_orion(pool, seen) == []      # the feed test is still open, and these rows tell about it
        assert await store.stop_test(pool, "t-feed", by="juniper")
        assert len(await as_orion(pool, seen)) == 16
        # A row whose test is not in the table at all stays hidden.
        await pool.execute("DELETE FROM orion_self_test WHERE test_id = 't-feed'")
        assert await as_orion(pool, seen) == []
    run(body)


def test_a_third_test_waits_and_a_new_one_starts_a_new_block():
    async def body(pool):
        await two_tests(pool)
        with pytest.raises(Exception, match="orion_self_test_open_section_uq"):
            await store.add_test(pool, test_id="t2", left_out=NOTES, expects="up", because="again", added_by="orion")
        await pool.execute("INSERT INTO orion_self_test (test_id, left_out, expects, because, added_by) VALUES ('t3', 'dreams', 'up', 'x', 'orion')")
        for i in range(3):
            await store.draw_start(pool, f"r{i}", PLAIN, now=T0)
        assert await pool.fetchval("SELECT started_at FROM orion_self_test WHERE test_id = 't3'") is None
        await pool.execute("DELETE FROM orion_self_test WHERE test_id = 't3'")
        await store.stop_test(pool, "t-notes", by="orion")
        await store.add_test(pool, test_id="t-notes-2", left_out=NOTES, expects="down", because="other way", added_by="orion")
        got = [await store.draw_start(pool, f"s{i}", PLAIN, now=T0) for i in range(8)]
        assert Counter(got) == {None: 6, NOTES: 1, FEED: 1}
        assert await pool.fetchval("SELECT count(DISTINCT block) FROM orion_self_test_draw") == 2
    run(body)


@pytest.mark.parametrize("bad", [{"left_out": "dreams"}, {"because": " "}, {"expects": "sideways"}, {"added_by": "claude"}])
def test_a_hunch_nobody_can_test_is_refused(bad):
    async def body(pool):
        with pytest.raises(Exception):
            await store.add_test(pool, **{"test_id": "t", "left_out": NOTES, "expects": "up", "because": "b", "added_by": "orion", **bad})
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test") == 0
    run(body)


def test_the_whole_life_of_a_test_ends_in_the_right_answer_once():
    async def body(pool):
        await two_tests(pool)
        for i in range(320):
            at = T0 + timedelta(hours=4 * i)
            lost = await store.draw_start(pool, f"r{i}", PLAIN, now=at)
            score = 0.4 + 0.01 * (i * 7 % 10) + (0.06 if lost == NOTES else 0)
            if i % 40:      # a run without a score is counted
                await pool.execute("INSERT INTO curiosity_finding_register (run_id, line, novelty) VALUES ($1, 'investigate', $2)", f"r{i}", score)
        end = T0 + timedelta(weeks=8)
        assert await store.draw_start(pool, "late", PLAIN, now=end) is None      # its time is over
        assert await store.answer_test(pool, "t-notes", now=end) is None         # the last scores may still be on their way
        done = end + timedelta(days=1)
        answer = await store.answer_test(pool, "t-notes", now=done)
        assert answer["verdict"] == "held_up" and answer["missing"]["usual_without_score"] + answer["missing"]["lost_without_score"] <= 8
        assert answer["lost_scored"] >= 36 and any("not blind" in line for line in answer["words"])
        assert await store.answer_test(pool, "t-notes", now=done) is None and await store.stop_test(pool, "t-notes", by="orion") is False
        assert (await store.answer_test(pool, "t-feed", now=done))["verdict"] in ("was_wrong", "could_not_tell")
        shown = await as_orion(pool, "SELECT answer FROM orion_scope.orion_self_test WHERE test_id = 't-notes'")
        assert json.loads(shown[0]["answer"]) == json.loads(json.dumps(answer))
        assert len(await as_orion(pool, "SELECT * FROM orion_scope.orion_self_test_draw")) == 320
    run(body)
