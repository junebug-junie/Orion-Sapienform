"""The two tables and Orion's two views, on real Postgres.

Set ORION_SELF_TESTS_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.self_tests import store
from orion.self_tests.never_touch import RunFacts

ADMIN_DSN = os.environ.get("ORION_SELF_TESTS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_SELF_TESTS_TEST_DATABASE_URL not set")
REPO = Path(__file__).resolve().parents[3]
SQL = REPO / "services/orion-sql-db"
OTHERS = [SQL / f"manual_migration_{name}_v1.sql" for name in ("curiosity_finding_register", "experience_graph", "self_answer_check")]
OURS = [SQL / "manual_migration_orion_self_test_v1.sql", REPO / "scripts/sql/2026-12-30_orion_scope_self_test.sql"]
PLAIN = RunFacts(kind="investigate", question_id="", family="", from_juniper=False, urgent=False, forced=False, carried_over=False, naming=False)
SELF = replace(PLAIN, kind="self_inquiry", question_id="lived.orion.stale_cites", family="lived")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
VIEW = "SELECT run_id, lost FROM orion_scope.orion_self_test_draw ORDER BY nth"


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
            for f in (*OTHERS, *OURS, *OURS):   # twice: both of our files may be applied again
                await pool.execute(f.read_text())
            await body(pool)
        finally:
            await pool.close()
            await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
            await admin.close()

    asyncio.run(go())


async def open_test(pool, test_id="t", losses=2, expects="down"):
    await store.add_test(pool, test_id=test_id, expects=expects, because="ideas come from it", added_by="orion", losses=losses)
    assert await store.say_yes(pool, test_id)


async def nobody(conn, start, end):
    return set()


async def as_orion(pool, sql):
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SET LOCAL ROLE orion_readonly")
        return await conn.fetch(sql)


@pytest.mark.parametrize("losses", [1, 2])
def test_each_kind_of_run_fills_its_own_blocks(losses):
    async def body(pool):
        await open_test(pool, losses=losses)
        for i in range(16):
            await store.draw_start(pool, f"r{i}", PLAIN, now=T0)
            await store.draw_start(pool, f"q{i}", SELF, now=T0)
        rows = await pool.fetch("SELECT kind, block, count(*) AS n, count(*) FILTER (WHERE lost) AS lost FROM orion_self_test_draw GROUP BY 1, 2 ORDER BY 1, 2")
        assert [tuple(r) for r in rows] == [(kind, b, 8, losses) for kind in ("investigate", "self_inquiry") for b in (0, 1)]
        assert [r["nth"] for r in await pool.fetch("SELECT nth FROM orion_self_test_draw ORDER BY nth")] == list(range(32))
        test = await pool.fetchrow("SELECT * FROM orion_self_test")
        assert test["started_at"] == T0 and test["ends_at"] == T0 + timedelta(weeks=8)
    run(body)


def test_no_run_draws_without_juniper_s_yes_or_without_a_test():
    async def body(pool):
        assert await store.draw_start(pool, "r", PLAIN, now=T0) is False
        await store.add_test(pool, test_id="t", expects="down", because="b", added_by="orion")
        assert [await store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(8)] == [False] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        assert await store.say_yes(pool, "t") is True and await store.say_yes(pool, "t") is False and await store.say_yes(pool, "x") is False
        assert sum([await store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(8)]) == 2
    run(body)


def test_a_run_no_test_may_touch_leaves_no_row_and_starts_no_test():
    async def body(pool):
        await open_test(pool)
        for name in ("from_juniper", "urgent", "forced", "carried_over", "naming"):
            assert await store.draw_start(pool, name, replace(PLAIN, **{name: True}), now=T0) is False
        for question in ("self.now", "anatomy.as_one", "lived.voice", "lived.who_matters", "showing.chat"):
            assert await store.draw_start(pool, question, replace(SELF, question_id=question), now=T0) is False
        assert await store.draw_start(pool, "unknown", replace(PLAIN, forced=None), now=T0) is False
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        assert await pool.fetchval("SELECT count(started_at) FROM orion_self_test") == 0
    run(body)


def test_starts_at_the_same_moment_share_one_block_and_a_retry_draws_once():
    async def body(pool):
        await open_test(pool)
        got = await asyncio.gather(*[store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(16)])
        assert Counter(got) == {False: 12, True: 4}
        again = await asyncio.gather(*[store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(16)])
        assert again == got and await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 16
    run(body)


def test_a_database_failure_gives_a_usual_run_and_no_record(caplog):
    async def body(pool):
        await open_test(pool)
        await pool.execute("ALTER TABLE orion_self_test RENAME COLUMN ends_at TO gone")
        assert [await store.draw_start(pool, f"r{i}", PLAIN) for i in range(8)] == [False] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        await pool.execute("ALTER TABLE orion_self_test RENAME COLUMN gone TO ends_at")
        # The record is written and then the start of the test cannot be: the record goes too.
        await pool.execute("ALTER TABLE orion_self_test ADD CONSTRAINT boom CHECK (started_at IS NULL)")
        assert [await store.draw_start(pool, f"r{i}", PLAIN) for i in range(8)] == [False] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        assert "orion_self_test_draw_failed" in caplog.text and "r0" not in caplog.text
    run(body)


def test_the_shuffle_of_a_feed_is_kept_with_the_draw_and_a_run_without_a_feed_has_none():
    async def body(pool):
        await open_test(pool)
        lost = [await store.draw_start(pool, f"r{i}", PLAIN, now=T0) for i in range(8)]
        for i in range(8):
            await pool.execute("INSERT INTO experience_shown_shuffle VALUES ($1, $2, 0.1, '{}', '{}', '{}', now())", f"s{i}", i % 2 == 0)
            await store.note_shuffle(pool, f"r{i}", f"s{i}")
        got = [r["feed_shuffled"] for r in await pool.fetch("SELECT feed_shuffled FROM orion_self_test_draw ORDER BY nth")]
        assert got == [None if lost[i] else i % 2 == 0 for i in range(8)]
        await store.stop_test(pool, "t", by="orion")
        import asyncpg
        with pytest.raises(asyncpg.UndefinedColumnError):
            await as_orion(pool, "SELECT feed_shuffled FROM orion_scope.orion_self_test_draw")
    run(body)


def test_orion_cannot_read_a_draw_until_its_test_has_ended_and_the_live_check_agrees():
    import asyncpg
    from scripts.check_orion_readonly_blind_live import SELF_TEST_DRAWS, self_test_sql
    (table, _, view), = SELF_TEST_DRAWS

    async def body(pool):
        await open_test(pool)
        for i in range(8):
            await store.draw_start(pool, f"r{i}", PLAIN, now=T0)
        for name in ("orion_self_test_draw", "orion_self_test"):
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await as_orion(pool, f"SELECT * FROM public.{name}")
        assert await as_orion(pool, VIEW) == [] and await pool.fetchval(self_test_sql(table, view)) == "0|0|0"
        assert [r["test_id"] for r in await as_orion(pool, "SELECT * FROM orion_scope.orion_self_test")] == ["t"]
        assert await store.stop_test(pool, "t", by="orion") is True and await store.stop_test(pool, "t", by="juniper") is False
        assert len(await as_orion(pool, VIEW)) == 8 and await pool.fetchval(self_test_sql(table, view)) == "0|8|8"
        # A view that shows too much is seen by the check.
        await open_test(pool, "t2")
        await store.draw_start(pool, "late", PLAIN, now=T0)
        assert len(await as_orion(pool, VIEW)) == 8 and await pool.fetchval(self_test_sql(table, view)) == "0|8|8"
        await pool.execute(f"CREATE OR REPLACE VIEW {view} AS SELECT run_id, test_id, nth, drawn_at, kind, block, place, lost FROM {table}")
        assert await pool.fetchval(self_test_sql(table, view)) == "1|9|8"
    run(body)


def test_a_second_test_waits_until_the_first_has_ended_and_starts_new_blocks():
    async def body(pool):
        await open_test(pool)
        await store.draw_start(pool, "r", PLAIN, now=T0)
        with pytest.raises(Exception, match="orion_self_test_open_section_uq"):
            await store.add_test(pool, test_id="t2", expects="up", because="again", added_by="orion")
        await store.stop_test(pool, "t", by="juniper")
        assert await store.draw_start(pool, "between", PLAIN, now=T0) is False
        await open_test(pool, "t2")
        assert sum([await store.draw_start(pool, f"s{i}", PLAIN, now=T0) for i in range(8)]) == 2
        assert await pool.fetchval("SELECT min(nth) FROM orion_self_test_draw WHERE test_id = 't2'") == 0
    run(body)


@pytest.mark.parametrize("bad", [{"because": " "}, {"expects": "sideways"}, {"added_by": "claude"}, {"losses": 3}])
def test_a_hunch_nobody_can_test_is_refused(bad):
    async def body(pool):
        with pytest.raises(Exception):
            await store.add_test(pool, **{"test_id": "t", "expects": "up", "because": "b", "added_by": "orion", **bad})
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test") == 0
    run(body)


def test_the_whole_life_of_a_test_ends_in_the_right_answer_once():
    async def body(pool):
        await open_test(pool)
        asked = []

        async def reached(conn, start, end):
            asked.append((start, end))
            return {"r1", "r2", "not one of these"}

        lost = []
        for i in range(320):
            at = T0 + timedelta(hours=4 * i)
            lost.append(await store.draw_start(pool, f"r{i}", PLAIN if i % 3 else SELF, now=at))
            if i % 40:      # a run without a score is counted
                await pool.execute("INSERT INTO curiosity_finding_register (run_id, line, novelty, nearest_ref) VALUES ($1, 'x', $2, $3)",
                                   f"r{i}", 0.4 + 0.01 * (i * 7 % 10) - (0.06 if lost[-1] else 0), f"w{i % 2}")
        # w1 was written days before the last runs, w0 long before all of them.
        for ref, at in (("w0", T0 - timedelta(days=90)), ("w1", T0 + timedelta(hours=4 * 318))):
            await pool.execute("INSERT INTO curiosity_novelty_corpus (ref, text_sha256, kind, written_at, embed_model, embedding) "
                               "VALUES ($1, 'x', 'finding', $2, 'm', '{1}')", ref, at)
        first = next(i for i in range(320) if lost[i])
        await pool.execute("INSERT INTO self_answer_check (check_id, run_id, question_id, slot, written_at, claim, query, expected_op, expected_a) "
                           "VALUES ('c', $1, 'q', 0, now(), 'c', 'SELECT 1', '==', 1)", f"r{first}")
        for minutes, holds in ((0, True), (5, False)):     # only the first reading counts
            await pool.execute("INSERT INTO self_answer_check_reading (check_id, read_at, value, holds) VALUES ('c', $1, 1, $2)",
                               T0 + timedelta(minutes=minutes), holds)
        end = T0 + timedelta(weeks=8)
        assert await store.draw_start(pool, "late", PLAIN, now=end) is False      # its time is over
        assert await store.answer_test(pool, "t", nobody, now=end) is None         # the last scores may still be on their way
        done = end + timedelta(days=1)
        answer = await store.answer_test(pool, "t", reached, now=done)
        assert asked == [(T0, done)] and answer["verdict"] == "held_up"
        assert answer["missing"]["usual_without_score"] + answer["missing"]["lost_without_score"] <= 8 and answer["lost_scored"] >= 72
        a, b = answer["beside"]["without"], answer["beside"]["usual"]
        after = {i for i in range(1, 320) if lost[i - 1] and not lost[i]}
        assert a["reached_attention"] + b["reached_attention"] == 2 - len(after & {1, 2})
        assert b["near_own_last_14_days"] == sum(i % 2 == 1 and i % 40 > 0 and not lost[i] and i not in after for i in range(320))
        assert (a["numbers_held"], a["numbers_checked"], b["numbers_checked"]) == (1, 1, 0)
        assert any("You knew that a test was running" in line for line in answer["words"])
        assert any("compete for your attention" in line for line in answer["words"])
        assert await store.answer_test(pool, "t", nobody, now=done) is None and await store.stop_test(pool, "t", by="orion") is False
        shown = await as_orion(pool, "SELECT answer FROM orion_scope.orion_self_test")
        assert json.loads(shown[0]["answer"]) == json.loads(json.dumps(answer))
        assert len(await as_orion(pool, VIEW)) == 320
    run(body)
