"""The two tables and Orion's two views, on real Postgres.

Set ORION_SELF_TESTS_TEST_DATABASE_URL (admin DSN of a throwaway server). Synthetic rows only."""
from __future__ import annotations

import asyncio
import json
import os
import random
import uuid
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.curiosity.now_section import HEADER as FEED_HEADER
from orion.self_tests import store
from orion.self_tests.draw import next_loss
from orion.self_tests.evals.run_shuffle_check import check as shuffle_check
from orion.self_tests.never_touch import RunFacts

ADMIN_DSN = os.environ.get("ORION_SELF_TESTS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="ORION_SELF_TESTS_TEST_DATABASE_URL not set")
REPO = Path(__file__).resolve().parents[3]
SQL = REPO / "services/orion-sql-db"
OTHERS = [SQL / f"manual_migration_{name}_v1.sql" for name in ("curiosity_finding_register", "experience_graph", "self_answer_check")]
OURS = [SQL / "manual_migration_orion_self_test_v1.sql", REPO / "scripts/sql/2026-12-30_orion_scope_self_test.sql"]
PLAIN = RunFacts(kind="investigate", question_id="", family="", from_juniper=False, urgent=False, forced=False, carried_over=False,
                 naming=False, feed_set=False)
SELF = replace(PLAIN, kind="self_inquiry", question_id="lived.orion.stale_cites", family="lived")
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
VIEW = "SELECT run_id, lost FROM orion_scope.orion_self_test_draw ORDER BY nth"

# Made elsewhere (sqlalchemy models of orion-sql-writer), with the columns that are read here.
MADE_ELSEWHERE = """
CREATE TABLE cockpit_turn_sighting (correlation_id varchar, seq int, stage varchar, raw jsonb, PRIMARY KEY (correlation_id, seq));
CREATE TABLE journal_entries (source_ref varchar, body text);
CREATE TABLE self_concept_history (entry_id varchar);
CREATE TABLE curiosity_offer_decisions (run_id text, constants jsonb);
"""


async def draw(pool, run_id, facts, **kw) -> bool:
    return (await store.draw_start(pool, run_id, facts, **kw)).lost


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
            await pool.execute(MADE_ELSEWHERE)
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
    assert await store.set_size(pool, test_id, 0.4) and await store.say_yes(pool, test_id, 0.4) == []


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
            await draw(pool, f"r{i}", PLAIN, now=T0)
            await draw(pool, f"q{i}", SELF, now=T0)
        rows = await pool.fetch("SELECT kind, block, count(*) AS n, count(*) FILTER (WHERE lost) AS lost FROM orion_self_test_draw GROUP BY 1, 2 ORDER BY 1, 2")
        assert [tuple(r) for r in rows] == [(kind, b, 8, losses) for kind in ("investigate", "self_inquiry") for b in (0, 1)]
        assert [r["nth"] for r in await pool.fetch("SELECT nth FROM orion_self_test_draw ORDER BY nth")] == list(range(32))
        test = await pool.fetchrow("SELECT * FROM orion_self_test")
        assert test["started_at"] == T0 and test["ends_at"] == T0 + timedelta(weeks=8)
    run(body)


def test_no_run_draws_without_juniper_s_yes_or_without_a_test():
    async def body(pool):
        assert await draw(pool, "r", PLAIN, now=T0) is False
        await store.add_test(pool, test_id="t", expects="down", because="b", added_by="orion")
        assert [await draw(pool, f"r{i}", PLAIN, now=T0) for i in range(8)] == [False] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        # Without Orion's number for what counts there is no yes, and none can be written past the code.
        assert await store.say_yes(pool, "t", None) == ["Orion has not said yet how large a change counts."]
        with pytest.raises(Exception, match="orion_self_test_ready_chk"):
            await pool.execute("UPDATE orion_self_test SET yes_at = now()")
        assert await store.set_size(pool, "t", 0.3) and await store.set_size(pool, "t", 0.35) and not await store.set_size(pool, "t", 0.35)
        assert "is now 0.35. Look" in (await store.say_yes(pool, "t", 0.3))[0] and "is now 0.35" in (await store.say_yes(pool, "t", None))[0]     # not what she saw
        assert await store.say_yes(pool, "t", 0.35) == [] and "no such test" in (await store.say_yes(pool, "t", 0.35))[0] and "no such test" in (await store.say_yes(pool, "x", 1))[0]
        assert not await store.set_size(pool, "t", 0.8) and await pool.fetchval("SELECT size_sd FROM orion_self_test") == 0.35     # fixed by the yes
        assert json.loads(await pool.fetchval("SELECT blind_check FROM orion_self_test"))["ok"] is True
        assert sum([await draw(pool, f"r{i}", PLAIN, now=T0) for i in range(8)]) == 2
    run(body)


def test_a_run_no_test_may_touch_leaves_no_row_and_starts_no_test():
    async def body(pool):
        await open_test(pool)
        for name in ("from_juniper", "urgent", "forced", "carried_over", "naming"):
            assert await draw(pool, name, replace(PLAIN, **{name: True}), now=T0) is False
        for question in ("self.now", "anatomy.as_one", "lived.voice", "lived.who_matters", "showing.chat"):
            assert await draw(pool, question, replace(SELF, question_id=question), now=T0) is False
        assert await draw(pool, "unknown", replace(PLAIN, forced=None), now=T0) is False
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        assert await pool.fetchval("SELECT count(started_at) FROM orion_self_test") == 0
    run(body)


def test_starts_at_the_same_moment_share_one_block_and_a_retry_draws_once():
    async def body(pool):
        await open_test(pool)
        got = await asyncio.gather(*[draw(pool, f"r{i}", PLAIN, now=T0) for i in range(16)])
        assert Counter(got) == {False: 12, True: 4}
        again = await asyncio.gather(*[draw(pool, f"r{i}", PLAIN, now=T0) for i in range(16)])
        assert again == got and await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 16
    run(body)


def test_a_database_failure_gives_a_usual_run_and_no_record(caplog):
    async def body(pool):
        await open_test(pool)
        await pool.execute("ALTER TABLE orion_self_test RENAME COLUMN ends_at TO gone")
        assert [await draw(pool, f"r{i}", PLAIN) for i in range(8)] == [False] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        await pool.execute("ALTER TABLE orion_self_test RENAME COLUMN gone TO ends_at")
        # The record is written and then the start of the test cannot be: the record goes too.
        await pool.execute("ALTER TABLE orion_self_test ADD CONSTRAINT boom CHECK (started_at IS NULL)")
        assert [await draw(pool, f"r{i}", PLAIN) for i in range(8)] == [False] * 8
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        assert "orion_self_test_draw_failed" in caplog.text and "r0" not in caplog.text
    run(body)


def test_who_takes_part_is_said_with_the_draw_and_a_stopped_test_gives_a_usual_run():
    async def body(pool):
        assert await store.draw_start(pool, "before", PLAIN, now=T0) == store.USUAL
        await open_test(pool)
        got = [await store.draw_start(pool, f"r{i}", PLAIN, pinned=i % 2 == 0, now=T0) for i in range(8)]
        assert all(g.takes_part for g in got) and sum(g.lost for g in got) == 2
        assert await store.draw_start(pool, "set", replace(PLAIN, feed_set=True), now=T0) == store.USUAL
        assert [r["pinned_left_out"] for r in await pool.fetch("SELECT pinned_left_out FROM orion_self_test_draw ORDER BY nth")] == [True, False] * 4
        await store.stop_test(pool, "t", by="orion")
        assert await store.draw_start(pool, "r0", PLAIN, now=T0) == store.USUAL
    run(body)


def test_the_turn_is_kept_with_one_change_for_every_run_and_hub_never_reads_the_shuffle():
    async def body(pool):
        await open_test(pool)
        for i in range(8):
            await store.draw_start(pool, f"r{i}", PLAIN, now=T0)
            # Any login can read a table's count of changed rows. So every run changes one row.
            before = await pool.fetchval("SELECT xmin::text FROM orion_self_test_draw WHERE run_id = $1", f"r{i}")
            await store.note_turn(pool, f"r{i}", f"turn{i}")
            assert await pool.fetchval("SELECT xmin::text FROM orion_self_test_draw WHERE run_id = $1", f"r{i}") != before
        await store.note_turn(pool, "not in a test", "x")
        assert await pool.fetchval("SELECT count(turn_id) FROM orion_self_test_draw") == 8
    run(body)
    assert "experience_shown_shuffle" not in Path(store.__file__).read_text()


def test_the_shuffle_mark_is_joined_by_hand_and_only_after_the_end():
    async def body(pool):
        await open_test(pool)
        lost = [await draw(pool, f"r{i}", PLAIN, now=T0) for i in range(8)]
        first = lost.index(False)
        for i in (i for i in range(8) if not lost[i]):
            await pool.execute("INSERT INTO curiosity_offer_decisions VALUES ($1, $2::jsonb)", f"r{i}", json.dumps({"now_shown_id": f"s{i}"}))
            await pool.execute("INSERT INTO experience_shown_shuffle VALUES ($1, $2, 0.1, '{}', '{}', '{}', now())", f"s{i}", i == first)
        assert await shuffle_check(pool, "t") == ["t: no such test, or it has not ended."]
        await store.stop_test(pool, "t", by="orion")
        got = await shuffle_check(pool, "t")
        assert got.pop() == "no mark: 0 of 6 runs that drew the usual feed. About 1 in 25 is usual."
        assert [g.split(",")[1].split(":")[0] for g in got] == [" shuffled feed", " usual feed", " without the feed"]
        assert "5 runs" in got[1] and "2 runs" in got[2]
        await pool.execute("DELETE FROM experience_shown_shuffle")
        assert (await shuffle_check(pool, "t"))[-1].startswith("no mark: 6 of 6")      # a join that finds nothing is seen
    run(body)


def _prompt(feed=(), rest=""):
    lines = [f"  - [experience:{e}] dream, {at:%Y-%m-%d %H:%MZ}: {label} (salience 0.50)" for e, at, label in feed]
    return "\n".join(["Situation:", rest, *([f"{FEED_HEADER} (made up)", "", *lines, ""] if lines else []), "YOUR CLOCK. Made up."])


def test_moments_are_looked_for_in_both_groups_and_a_missing_section_is_counted():
    async def body(pool):
        await open_test(pool)
        lost = [await draw(pool, f"r{i}", SELF, now=T0 + timedelta(hours=i)) for i in range(24)]
        for i in range(24):
            await store.note_turn(pool, f"r{i}", f"turn{i}")
            moment = (f"dream:{i}", T0 + timedelta(hours=i, minutes=-30), "made up")
            held = [(f"dream:{k}", T0 + timedelta(hours=k, minutes=-30), "made up") for k in range(i) if all(lost[k:i])]
            # The moment of each run also stands in its situation block. A run without the feed holds it for the next feed.
            await pool.execute("INSERT INTO cockpit_turn_sighting VALUES ($1, 1, 'motor_boot', $2::jsonb), ($1, 2, 'step', '{}')", f"turn{i}",
                               json.dumps({"prompt": _prompt([] if lost[i] else [*held, moment], f"see experience:dream:{i}")}))
            await pool.execute("INSERT INTO journal_entries VALUES ($1, $2)", f"curiosity:r{i}",
                               "The feed was missing in this run." if lost[i] else "I read a poem.")
            await pool.execute("INSERT INTO self_concept_history VALUES ($1)", f"self-lived:r{i}")
        answer = await store.answer_test(pool, "t", nobody, now=T0 + timedelta(weeks=9))
        a, b = answer["beside"]["without"], answer["beside"]["usual"]
        tail = next((i for i in range(24) if all(lost[i:])), 24)       # no feed came after these, so nothing is known of them
        known = sum(lost[:tail])
        assert (a["prompts_read"], a["moments_known"], a["moments_elsewhere"], a["in_situation"]) == (6, known, known, known)
        assert b["prompts_read"] == b["moments_known"] == b["moments_elsewhere"] and a["in_prime"] == 0
        assert a["had_the_feed"] == 0 and b["had_the_feed"] == b["prompts_read"] and not any("all the same" in w for w in answer["words"])
        assert (a["says_missing"], a["outputs_read"], b["says_missing"], a["lived_answers"], a["self_inquiry_runs"]) == (6, 6, 0, 6, 6)
        assert answer["noticed"] == {"lost": 6, "lost_read": 6, "usual": 0, "usual_read": b["outputs_read"], "lost_all": 6}
        assert any("6 of 6 without the feed, 0 of" in line and "past that" in line for line in answer["words"])
        rows = await pool.fetch("SELECT lost, says_missing, elsewhere FROM orion_self_test_draw")
        assert all(r["says_missing"] == r["lost"] and r["elsewhere"] for r in rows)
        assert not any("parts reach" in line and "nothing about" not in line for line in answer["words"])
    run(body)


def test_the_answer_comes_without_the_prompts_and_is_told_to_one_run():
    async def body(pool):
        await store.add_first_test(pool)
        await store.add_first_test(pool)
        assert await draw(pool, "r0", PLAIN, now=T0) is False and await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        await store.set_size(pool, "feed-1", 0.4)
        assert await store.say_yes(pool, "feed-1", 0.4) == []
        await draw(pool, "r0", PLAIN, now=T0)
        assert await store.tell_answer(pool) == ""
        await pool.execute("DROP TABLE cockpit_turn_sighting")
        answer = await store.answer_test(pool, "feed-1", nobody, now=T0 + timedelta(weeks=9))
        assert answer["verdict"] == "could_not_tell" and answer["beside"]["usual"]["prompts_read"] == 0
        assert await store.tell_answer(pool) == "feed-1" == await store.tell_answer(pool)     # building a prompt uses nothing up
        await store.note_told(pool, "feed-1", "n1")
        await store.note_told(pool, "feed-1", "n2")
        assert await store.tell_answer(pool) == "" and await pool.fetchval("SELECT told_run FROM orion_self_test") == "n1"
        await store.add_first_test(pool)      # it does not come back
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test") == 1
    run(body)


def test_orion_cannot_read_a_draw_until_its_test_has_ended_and_the_live_check_agrees():
    import asyncpg
    from scripts.check_orion_readonly_blind_live import SELF_TEST_DRAWS, self_test_sql
    (table, _, view), = SELF_TEST_DRAWS

    async def body(pool):
        await open_test(pool)
        for i in range(8):
            await draw(pool, f"r{i}", PLAIN, now=T0)
        for name in ("orion_self_test_draw", "orion_self_test"):
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await as_orion(pool, f"SELECT * FROM public.{name}")
        assert await as_orion(pool, VIEW) == [] and await pool.fetchval(self_test_sql(table, view)) == "0|0|0"
        assert [r["test_id"] for r in await as_orion(pool, "SELECT * FROM orion_scope.orion_self_test")] == ["t"]
        assert await store.stop_test(pool, "t", by="orion") is True and await store.stop_test(pool, "t", by="juniper") is False
        assert len(await as_orion(pool, VIEW)) == 8 and await pool.fetchval(self_test_sql(table, view)) == "0|8|8"
        # A view that shows too much is seen by the check.
        await open_test(pool, "t2")
        await draw(pool, "late", PLAIN, now=T0)
        assert len(await as_orion(pool, VIEW)) == 8 and await pool.fetchval(self_test_sql(table, view)) == "0|8|8"
        await pool.execute(f"CREATE OR REPLACE VIEW {view} AS SELECT run_id, test_id, nth, drawn_at, kind, block, place, lost, "
                           f"pinned_left_out, elsewhere, says_missing, feed FROM {table}")
        assert await pool.fetchval(self_test_sql(table, view)) == "1|9|8"
    run(body)


WEAKER = ("CREATE OR REPLACE VIEW orion_scope.orion_self_test_draw AS SELECT d.run_id, d.test_id, d.nth, d.drawn_at, d.kind, d.block, d.place, d.lost, "
          "d.pinned_left_out, d.elsewhere, d.says_missing, d.feed FROM orion_self_test_draw d JOIN orion_self_test t ON t.test_id = d.test_id AND ({})")


def test_a_view_over_our_own_view_is_no_leak():
    async def body(pool):
        await pool.execute("CREATE VIEW fine AS SELECT * FROM orion_scope.orion_self_test_draw; GRANT SELECT ON fine TO orion_readonly")
        assert (await store.blind_check(pool))["ok"] is True
    run(body)


@pytest.mark.parametrize("change", [
    "GRANT SELECT ON orion_self_test_draw TO orion_readonly", "GRANT SELECT (feed) ON orion_self_test_draw TO orion_readonly", "GRANT SELECT ON orion_self_test_draw TO PUBLIC",
    "CREATE VIEW leak AS SELECT run_id, lost FROM orion_self_test_draw; GRANT SELECT ON leak TO orion_readonly",
    "CREATE VIEW v1 AS SELECT run_id, lost FROM orion_self_test_draw; CREATE VIEW v2 AS SELECT * FROM v1; GRANT SELECT ON v2 TO orion_readonly",
    "CREATE FUNCTION leak() RETURNS SETOF boolean LANGUAGE sql SECURITY DEFINER AS 'SELECT lost FROM orion_self_test_draw'",
    "CREATE FUNCTION leak() RETURNS SETOF boolean LANGUAGE sql SECURITY DEFINER BEGIN ATOMIC SELECT lost FROM orion_self_test_draw; END",
    WEAKER.format("t.ended_at IS NOT NULL OR t.yes_at IS NULL"), WEAKER.format("t.ended_at IS NOT NULL OR true"),
    "DROP VIEW orion_scope.orion_self_test_draw",
    "CREATE OR REPLACE VIEW orion_scope.orion_self_test_draw AS SELECT run_id, test_id, nth, drawn_at, kind, block, place, lost, pinned_left_out, elsewhere, says_missing, feed "
    "FROM orion_self_test_draw"])
def test_there_is_no_yes_while_orion_s_login_could_read_a_draw(change):
    async def body(pool):
        await store.add_test(pool, test_id="t", expects="down", because="b", added_by="orion")
        await store.set_size(pool, "t", 0.4)
        assert (await store.blind_check(pool))["ok"] is True
        await pool.execute(change)
        assert "could read which run drew what" in (await store.say_yes(pool, "t", 0.4))[0]
        assert await pool.fetchval("SELECT count(yes_at) FROM orion_self_test") == 0
    run(body)


def test_fewer_runs_than_expected_is_said_from_all_starts_of_the_last_two_weeks():
    async def body(pool):
        now = T0 + timedelta(days=40)
        await open_test(pool)
        assert await store.fewer_than_expected(pool, "t", now=now) is False        # not started
        await draw(pool, "first", PLAIN, now=T0)
        assert await store.fewer_than_expected(pool, "t", now=T0 + timedelta(days=13)) is False       # too early to say
        assert await store.fewer_than_expected(pool, "t", now=now) is True         # none at all in two weeks
        for i in range(97):
            await draw(pool, f"r{i}", PLAIN, now=now - timedelta(hours=1 + i))
        assert await store.fewer_than_expected(pool, "t", now=now) is True
        await draw(pool, "one more", SELF, now=now - timedelta(hours=2))
        assert await store.fewer_than_expected(pool, "t", now=now) is False
        assert await store.fewer_than_expected(pool, "t", now=T0 + timedelta(weeks=9)) is False       # its time is over
    run(body)


def test_orion_can_work_a_novelty_score_out_again_with_the_audit_grant():
    async def body(pool):
        await pool.execute("INSERT INTO curiosity_novelty_corpus (ref, text_sha256, kind, run_id, embed_model, embedding) VALUES ('w', 'x', 'finding', 'r', 'm', '{1,0}')")
        for f in (REPO / "scripts/sql/2026-12-30_grant_orion_readonly_novelty_corpus_audit.sql",) * 2:
            await pool.execute(f.read_text())
        (row,) = await as_orion(pool, "SELECT * FROM curiosity_novelty_corpus")
        assert list(row["embedding"]) == [1.0, 0.0] and row["run_id"] == "r"
        assert (await store.blind_check(pool))["ok"] is True
    run(body)


def test_what_became_of_the_feed_is_kept_for_every_run_and_open_to_orion_only_after_the_end():
    async def body(pool):
        await open_test(pool)
        for i in range(8):
            lost = await draw(pool, f"r{i}", PLAIN, now=T0)
            before = await pool.fetchval("SELECT xmin::text FROM orion_self_test_draw WHERE run_id = $1", f"r{i}")
            await store.note_feed(pool, f"r{i}", "left out by the draw" if lost else "failed: made up" if i > 5 else "came with 3 moments")
            assert await pool.fetchval("SELECT xmin::text FROM orion_self_test_draw WHERE run_id = $1", f"r{i}") != before
        sql = "SELECT feed FROM orion_scope.orion_self_test_draw ORDER BY nth"
        assert await as_orion(pool, sql) == []
        with pytest.raises(Exception, match="permission denied"):
            await as_orion(pool, "SELECT feed FROM public.orion_self_test_draw")
        await store.stop_test(pool, "t", by="orion")
        assert Counter(r["feed"].split(" ")[0] for r in await as_orion(pool, sql))["left"] == 2
    run(body)


def test_a_question_that_fails_or_counts_does_not_tell_orion_a_hidden_draw():
    """The view returned no row, and still told every draw: the reader's filter ran on the hidden rows (review of 2026-12-30)."""
    async def body(pool):
        await open_test(pool, "ended")      # with a row to show, the draws are really read
        await draw(pool, "shown", PLAIN, now=T0)
        await store.stop_test(pool, "ended", by="orion")
        await open_test(pool)
        for i in range(16):
            await draw(pool, f"r{i}", PLAIN, now=T0)
        view = "orion_scope.orion_self_test_draw"
        for i in range(16):
            assert await as_orion(pool, f"SELECT 1 FROM {view} WHERE run_id = 'r{i}' AND 1 / (1 - lost::int) = 1") == []
        plans = []
        for _ in range(2):      # the same question, before and after every hidden draw is turned round
            plans.append(await as_orion(pool, f"EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) SELECT 1 FROM {view} WHERE lost"))
            await pool.execute("UPDATE orion_self_test_draw SET lost = NOT lost WHERE test_id = 't'")
        assert plans[0] == plans[1]
    run(body)


def test_a_retry_after_the_test_was_stopped_leaves_nothing_out_and_a_changed_fact_does_not_change_a_draw():
    async def body(pool):
        await open_test(pool)
        first = [await draw(pool, f"r{i}", PLAIN, now=T0) for i in range(8)]
        again = [await draw(pool, f"r{i}", replace(PLAIN, carried_over=True), now=T0) for i in range(8)]
        assert again == first and sum(first) == 2
        await store.stop_test(pool, "t", by="orion")
        assert not any([await draw(pool, f"r{i}", PLAIN, now=T0) for i in range(8)])
    run(body)


def test_a_run_never_waits_long_for_its_draw(monkeypatch):
    monkeypatch.setattr(store, "WAIT_SEC", 0.3)

    async def body(pool):
        await open_test(pool)
        async with pool.acquire() as other, other.transaction():
            await other.execute("SELECT pg_advisory_xact_lock($1)", store.LOCK)
            assert await asyncio.wait_for(draw(pool, "r", PLAIN, now=T0), 3) is False
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 0
        for i in range(8):
            await draw(pool, f"r{i}", PLAIN, now=T0)
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test_draw") == 8
    run(body)


def test_a_slow_end_of_a_stored_draw_does_not_turn_it_into_a_usual_run(monkeypatch):
    """The record held, and the run was told it is a usual one: it had the feed and was graded as without it (review of 2026-12-30)."""
    monkeypatch.setattr(store, "WAIT_SEC", 0.3)

    async def body(pool):
        await open_test(pool)

        class Slow:
            acquire = staticmethod(pool.acquire)

            @staticmethod
            async def release(conn, *, timeout=None):
                await pool.release(conn)
                await asyncio.sleep(0.4)
                raise RuntimeError("made up")

        got = [await store.draw_start(Slow, f"r{i}", PLAIN, now=T0) for i in range(8)]
        stored = {r["run_id"]: r["lost"] for r in await pool.fetch("SELECT run_id, lost FROM orion_self_test_draw")}
        assert all(g.takes_part for g in got) and [g.lost for g in got] == [stored[f"r{i}"] for i in range(8)]
    run(body)


def test_a_connection_that_hangs_gives_a_usual_run_and_a_stopped_run_stays_stopped(monkeypatch):
    """asyncpg raised CancelledError here, which would have ended Hub's curiosity loop (second review of 2026-12-30)."""
    import asyncpg
    from urllib.parse import urlparse

    monkeypatch.setattr(store, "WAIT_SEC", 0.3)

    async def body(pool):
        await open_test(pool)
        name = await pool.fetchval("SELECT current_database()")
        at, hang, links = urlparse(ADMIN_DSN), asyncio.Event(), []

        async def pipe(reader, writer, hangs):
            while data := await reader.read(65536):
                while hangs and hang.is_set():
                    await asyncio.sleep(0.05)
                writer.write(data)
            writer.close()

        async def link(reader, writer):
            up_r, up_w = await asyncio.open_connection(at.hostname, at.port or 5432)
            hangs = not hang.is_set()       # asyncpg asks for the cancel on a new connection, and that one gets through
            links.extend([asyncio.create_task(pipe(reader, up_w, hangs)), asyncio.create_task(pipe(up_r, writer, hangs))])

        server = await asyncio.start_server(link, "127.0.0.1", 0)
        slow = await asyncpg.create_pool(host="127.0.0.1", port=server.sockets[0].getsockname()[1], user=at.username, password=at.password,
                                         database=name, ssl=False, min_size=2, max_size=2)
        try:
            assert (await store.draw_start(slow, "ok", PLAIN, now=T0)).takes_part
            async with pool.acquire() as other, other.transaction():      # so that it hangs in the middle of its draw
                await other.execute("SELECT pg_advisory_xact_lock($1)", store.LOCK)
                asyncio.get_running_loop().call_later(0.1, hang.set)
                assert await asyncio.wait_for(store.draw_start(slow, "r", PLAIN, now=T0), 5) == store.USUAL
                waiting = asyncio.create_task(store.draw_start(slow, "s", PLAIN, now=T0))
                await asyncio.sleep(0.1)
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
        finally:
            hang.clear()
            slow.terminate()
            server.close()
            for t in links:
                t.cancel()
    run(body)


def test_a_run_that_drew_to_go_without_and_had_the_feed_is_said():
    async def body(pool):
        await open_test(pool)
        for i in range(8):
            await draw(pool, f"r{i}", PLAIN, now=T0)
            await store.note_turn(pool, f"r{i}", f"turn{i}")
            await pool.execute("INSERT INTO cockpit_turn_sighting VALUES ($1, 1, 'motor_boot', $2::jsonb)", f"turn{i}",
                               json.dumps({"prompt": _prompt([("dream:1", T0, "made up")])}))
        answer = await store.answer_test(pool, "t", nobody, now=T0 + timedelta(weeks=9))
        assert "2 of 2 runs that drew to go without the feed had it all the same. They count as they drew." in answer["words"]
    run(body)


def test_a_second_test_waits_until_the_first_has_ended_and_starts_new_blocks():
    async def body(pool):
        await open_test(pool)
        await draw(pool, "r", PLAIN, now=T0)
        with pytest.raises(Exception, match="orion_self_test_open_section_uq"):
            await store.add_test(pool, test_id="t2", expects="up", because="again", added_by="orion")
        await store.stop_test(pool, "t", by="juniper")
        assert await draw(pool, "between", PLAIN, now=T0) is False
        await open_test(pool, "t2")
        assert sum([await draw(pool, f"s{i}", PLAIN, now=T0) for i in range(8)]) == 2
        assert await pool.fetchval("SELECT min(nth) FROM orion_self_test_draw WHERE test_id = 't2'") == 0
    run(body)


@pytest.mark.parametrize("bad", [{"because": " "}, {"expects": "sideways"}, {"added_by": "claude"}, {"losses": 3}])
def test_a_hunch_nobody_can_test_is_refused(bad):
    async def body(pool):
        with pytest.raises(Exception):
            await store.add_test(pool, **{"test_id": "t", "expects": "up", "because": "b", "added_by": "orion", **bad})
        assert await pool.fetchval("SELECT count(*) FROM orion_self_test") == 0
    run(body)


def test_the_whole_life_of_a_test_ends_in_the_right_answer_once(monkeypatch):
    fixed = random.Random(7)        # by chance one true draw in 30 has unlike groups, and then the answer is another
    monkeypatch.setattr(store, "next_loss", lambda so_far, losses: next_loss(so_far, losses, fixed))
    async def body(pool):
        await open_test(pool)
        asked = []

        async def reached(conn, start, end):
            asked.append((start, end))
            return {"r1", "r2", "not one of these"}

        lost = []
        for i in range(320):
            at = T0 + timedelta(hours=4 * i)
            lost.append(await draw(pool, f"r{i}", PLAIN if i % 3 else SELF, now=at))
            await pool.execute("INSERT INTO journal_entries VALUES ($1, 'I read a poem.')", f"curiosity:r{i}")
            if i % 40:      # a run without a score is counted
                await pool.execute("INSERT INTO curiosity_finding_register (run_id, line, novelty, nearest_ref, register) VALUES ($1, 'x', $2, $3, 'operational')",
                                   f"r{i}", 0.4 + 0.01 * (i * 7 % 10) - (0.06 if lost[-1] else 0), f"w{i % 2}")
        # Only a letter has its own date. A finding has the date it was first stored. w0 is long before every run here.
        for ref, kind, run_id, at, stored in (("w0", "letter", None, T0 - timedelta(days=90), T0 + timedelta(hours=4 * 318)),
                                              ("w1", "finding", "writer", None, T0 + timedelta(hours=4 * 318))):
            await pool.execute("INSERT INTO curiosity_novelty_corpus (ref, text_sha256, kind, run_id, written_at, embed_model, embedding, created_at) "
                               "VALUES ($1, 'x', $2, $3, $4, 'm', '{1}', $5)", ref, kind, run_id, at, stored)
        first = next(i for i in range(320) if lost[i])
        await pool.execute("INSERT INTO self_answer_check (check_id, run_id, question_id, slot, written_at, claim, query, expected_op, expected_a) "
                           "VALUES ('c', $1, 'q', 0, now(), 'c', 'SELECT 1', '==', 1)", f"r{first}")
        for minutes, holds in ((0, True), (5, False)):     # only the first reading counts
            await pool.execute("INSERT INTO self_answer_check_reading (check_id, read_at, value, holds) VALUES ('c', $1, 1, $2)",
                               T0 + timedelta(minutes=minutes), holds)
        end = T0 + timedelta(weeks=8)
        assert await draw(pool, "late", PLAIN, now=end) is False      # its time is over
        assert await store.answer_test(pool, "t", nobody, now=end) is None         # the last scores may still be on their way
        done = end + timedelta(days=1)
        await pool.execute("ALTER TABLE journal_entries RENAME TO gone")
        assert await store.answer_test(pool, "t", nobody, now=done) is None       # without the runs' words there is no answer yet
        late = await store.answer_test(pool, "t", nobody, now=done + store.KEEP_TRYING)
        assert late["verdict"] == "could_not_tell" and any("nobody checked whether you noticed" in line for line in late["words"])
        await pool.execute("ALTER TABLE gone RENAME TO journal_entries; UPDATE orion_self_test SET ended_at = NULL, answer = NULL")
        answer = await store.answer_test(pool, "t", reached, now=done)
        assert asked == [(T0, done)] and answer["verdict"] == "held_up" and answer["size"] == 0.4
        assert sum(answer["labels"]["counts"]["operational"]) == answer["lost_scored"] + answer["usual_scored"]      # the labels are read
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
