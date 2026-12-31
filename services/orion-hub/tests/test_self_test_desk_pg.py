"""Orion's tests on their own mind, in Hub, against a real Postgres (issue #3291): both SQL files, the desk's minute, Juniper's yes, the act
`dig self-test stop` files, and an answer with the findings that reached attention. Skipped without ORION_TEST_PG_URI (a throwaway
database: the test makes and drops its own database). Made-up words only."""
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

REPO = Path(__file__).resolve().parents[3]
FILES = [REPO / f"services/orion-sql-db/manual_migration_{n}_v1.sql" for n in ("orion_self_test", "curiosity_finding_register", "experience_graph", "self_answer_check")]
FILES.append(REPO / "scripts/sql/2026-12-30_orion_scope_self_test.sql")
MADE_ELSEWHERE = """
CREATE TABLE grammar_acts (act_id varchar PRIMARY KEY, actor varchar, verb varchar, object_ref text, test_before text, opened_at timestamptz);
CREATE TABLE cockpit_turn_sighting (correlation_id varchar, seq int, stage varchar, raw jsonb, PRIMARY KEY (correlation_id, seq));
CREATE TABLE journal_entries (source_ref varchar, body text);
CREATE TABLE self_concept_history (entry_id varchar);"""


@pytest.mark.asyncio
async def test_from_the_yes_to_orion_s_stop_and_to_an_answer():
    asyncpg = pytest.importorskip("asyncpg")
    from orion.dig import self_test as st
    from orion.self_tests import store
    from orion.self_tests.never_touch import RunFacts
    from orion.self_tests.size_act import IN_SCORES_SQL
    from scripts.self_test_desk import SelfTestDesk

    facts = RunFacts(kind="investigate", question_id="", family="", from_juniper=False, urgent=False, forced=False, carried_over=False, naming=False,
                     feed_set=False)
    name = "selftest_" + uuid4().hex[:10]
    admin = await asyncpg.connect(DSN)
    if not await admin.fetchval("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'"):
        await admin.execute("CREATE ROLE orion_readonly")
    await admin.execute(f'CREATE DATABASE "{name}"')
    pool = await asyncpg.create_pool(DSN.rsplit("/", 1)[0] + f"/{name}", min_size=1, max_size=3)
    try:
        desk = SelfTestDesk(pool_provider=lambda: pool)
        assert await desk.draw("r", facts, pinned=False) == store.USUAL      # no tables yet
        await pool.execute(MADE_ELSEWHERE)
        for f in FILES:
            await pool.execute(f.read_text())
        await desk.tick()
        (test,) = (await desk.card())["tests"]
        assert test["state"] == "asked" and await desk.draw("r", facts, pinned=False) == store.USUAL
        # No yes before Orion said how large a change counts. The newest number counts, and one that is no number does not.
        assert test["needs"] == ["Orion has not said yet how large a change counts."] == await desk.say_yes(test["test_id"], None)
        for minutes, number in ((2, 0.8), (3, 0.35)):
            sent = []
            st.size(None, number, rows=lambda _sql: [{"test_id": "feed-1"}], publish=sent.extend, session_id="turn-0")
            act = sent[0].act
            await pool.execute("INSERT INTO grammar_acts VALUES ($1, $2, $3, $4, $5, now() + $6::int * interval '1 minute')", act.act_id, act.actor, act.verb,
                               act.object_ref, act.test_before, minutes)
            if number == 0.8:
                # The act is on the ledger and Hub has not taken it over: the card says so, and not that Orion said nothing.
                (test,) = (await desk.card())["tests"]
                assert test["size"] is None and len(test["needs"]) == 1 and test["needs"][0].startswith("Orion said 0.80, and Hub has not taken it over yet.")
                await pool.execute("ALTER TABLE grammar_acts RENAME TO gone")
                assert "could not look on the act ledger" in (await desk.card())["tests"][0]["needs"][0]
                assert "a newer number" in store.needs(0.4, {"ok": True}, filed_read=False)[0]
                await pool.execute("ALTER TABLE gone RENAME TO grammar_acts")
                await desk.tick()
                assert (await desk.card())["tests"][0]["size"] == 0.8
        # The second number came after the card was drawn. Her yes to the first is refused, and says why.
        assert "is now 0.35" in (await desk.say_yes("feed-1", 0.8))[0]
        await pool.execute("INSERT INTO grammar_acts VALUES ('odd', $1, $2, $3, 'self_test_size:9.99', now() + interval '1 hour')", act.actor, act.verb, act.object_ref)
        await desk.tick()
        (test,) = (await desk.card())["tests"]
        assert (test["size"], test["needs"]) == (0.35, [])
        # What the help of `dig self-test size` is made of.
        await pool.execute("INSERT INTO curiosity_finding_register (run_id, line, novelty) SELECT 's' || i, 'investigate', i / 100.0 FROM generate_series(1, 20) i")
        got = await pool.fetch(IN_SCORES_SQL)
        assert [r["size"] for r in got] == [0.2, 0.4, 0.8] and 0 <= got[2]["still_top"] <= got[0]["still_top"] <= 1
        await pool.execute("DELETE FROM curiosity_finding_register")
        assert await desk.say_yes(test["test_id"], test["size"]) == [] and (await desk.card())["tests"][0]["state"] == "waiting"
        assert (await desk.draw("r0", facts, pinned=True)).takes_part and (await desk.card())["tests"][0]["state"] == "running"
        assert (await desk.card())["tests"][0]["few"] is False
        await pool.execute("UPDATE orion_self_test SET started_at = now() - interval '20 days'; UPDATE orion_self_test_draw SET drawn_at = now() - interval '20 days'")
        assert (await desk.card())["tests"][0]["few"] is True

        async def fails(*a, **k):
            raise OSError("gone")
        with pytest.MonkeyPatch.context() as mp:        # the card and its Stop button stay
            mp.setattr(store, "fewer_than_expected", fails)
            assert (await desk.card())["tests"][0]["few"] is False

        # Orion stops it from a turn. The very next run is a usual one, before any minute has passed.
        sent: list = []

        async def rows(sql):
            return [{k: r[k] for k in r.keys()} for r in await pool.fetch(sql)]

        found = await rows(st.TESTS_SQL)
        lines, _ = st.stop(None, rows=lambda _sql: found, publish=sent.extend, session_id="turn-1")
        act = sent[0].act
        await pool.execute("INSERT INTO grammar_acts VALUES ($1, $2, $3, $4, NULL, now())", act.act_id, act.actor, act.verb, act.object_ref)
        assert await desk.draw("r0", facts, pinned=False) == await desk.draw("r1", facts, pinned=False) == store.USUAL
        (test,) = (await desk.card())["tests"]
        assert (test["state"], test["stopped_by"], test["words"]) == ("stopped", "orion", [])
        await desk.tick()
        assert len((await desk.card())["tests"]) == 1 and await desk.say_yes(test["test_id"], 0.35)

        # Another test, to its end. The old stop does not reach it.
        await store.add_test(pool, test_id="t2", expects="down", because="made up", added_by="orion")
        assert await store.set_size(pool, "t2", 0.4) and await desk.say_yes("t2", 0.4) == []
        start = datetime.now(timezone.utc) - timedelta(weeks=9)
        for i in range(24):
            at = start + timedelta(hours=i)
            await store.draw_start(pool, f"q{i}", facts, now=at)
            await pool.execute("INSERT INTO curiosity_finding_register (run_id, line, register, novelty, created_at) VALUES ($1, 'x', 'philosophical', $2, $3)",
                               f"q{i}", 0.1 + i / 100, at)       # each is newer than all before it, so the late ones reach attention
        await desk.tick()
        test = next(t for t in (await desk.card())["tests"] if t["test_id"] == "t2")
        assert test["state"] == "answered" and any("compete for your attention" in w for w in test["words"])
        import json

        beside = json.loads(await pool.fetchval("SELECT answer FROM orion_self_test WHERE test_id = 't2'"))["beside"]
        assert 1 <= beside["without"]["reached_attention"] + beside["usual"]["reached_attention"] <= 4
        # A run that never finished does not use the answer up. One that finished does.
        # The prompt says that there is an answer and how to read it, and holds nothing of it: a prompt is kept.
        told = "\n".join(await desk.tell("cut short"))
        assert "self-test t2" in told and not any(w in told for w in test["words"]) and await desk.tell("n1")
        desk.note_turn("n1", "turn n1")
        await asyncio.gather(*desk._notes)
        assert await desk.tell("n2") == [] and await pool.fetchval("SELECT told_run FROM orion_self_test WHERE test_id = 't2'") == "n1"
    finally:
        await pool.close()
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()
