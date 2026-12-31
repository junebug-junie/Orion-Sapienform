"""What a run said about what came back to a belief, Hub side (scripts/curiosity_answers.py). One test runs on real Postgres (TEST_POSTGRES_DSN)."""
from __future__ import annotations

import asyncio
import os
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.curiosity_answers as ca
from orion.curiosity import asked_back as ab
from orion.curiosity.worldview import Prior, WorldviewSnapshot
from scripts.curiosity_investigation import INVESTIGATION_TAG, CuriosityInvestigation

ROOT = Path(__file__).resolve().parents[3]
MIGRATION = ROOT / "services/orion-sql-db/manual_migration_mind_answer_v1.sql"
RUN, TURN = "ab12cd34", "turn-1"
VIEW = WorldviewSnapshot(live_priors=[Prior("p.bet", "a claim", 0.5, "open", 1, lost_bet_note="missed", lost_bet_run_id="run-b")], stale_priors=[], live_total=1)
PROMPT = "\n".join(p.preview() for p in ab.with_questions(VIEW).live_priors)


class Reader:
    def __init__(self, *rows, error=None):
        self.rows, self.error = list(rows), error

    def query(self, cypher):
        assert "answer_q1" in cypher and RUN in cypher
        if self.error:
            raise self.error
        return self.rows


class Pool:
    """Counts what is asked of it. ``down``: every read fails."""

    def __init__(self, down=False):
        self.down, self.sql = down, []

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def fetch(self, sql, *args):
        self.sql.append(sql)
        if self.down:
            raise RuntimeError("no such table")
        return [{"n": 0}] if sql == ca.OPEN_NOW_SQL else []

    async def execute(self, sql, *args):
        self.sql.append(sql)
        return "INSERT 0 1"


def test_the_migration_is_additive_and_names_both_writers():
    from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

    text = MIGRATION.read_text()
    assert not auto_apply_refusals(text, existing_tables={"orion_pursuit"}) and {"orion-durable-runs", "orion-hub"} <= set(re.findall(r"orion-[a-z-]+", str(parse_required_by(text))))


def hub(monkeypatch, on, pool, reader=None):
    monkeypatch.setattr(ca, "enabled", lambda: on)
    return SimpleNamespace(_pool_provider=lambda: pool, _reader=reader or Reader({"q1": "keep | it fits", "q2": None}))


def test_off_nothing_is_read_asked_or_stored(monkeypatch):
    async def go():
        pool = Pool()
        h = hub(monkeypatch, False, pool)
        assert await CuriosityInvestigation._ask_back(h, VIEW) is VIEW
        CuriosityInvestigation._schedule_answers(h, RUN, INVESTIGATION_TAG, "text", PROMPT, TURN)
        assert pool.sql == [] and "_answer_tasks" not in h.__dict__
    asyncio.run(go())


def test_on_a_turn_that_ran_is_stored_and_one_that_did_not_is_no_showing(monkeypatch):
    async def go():
        pool = Pool()
        h = hub(monkeypatch, True, pool)
        assert (await CuriosityInvestigation._ask_back(h, VIEW)).live_priors[0].question.startswith("Q1 (curiosity_finding_bet:run-b about prior:p.bet)")
        for text, tag in (("", INVESTIGATION_TAG), (None, INVESTIGATION_TAG), ("text", "chat")):
            CuriosityInvestigation._schedule_answers(h, RUN, tag, text, PROMPT, TURN)
        assert "_answer_tasks" not in h.__dict__
        CuriosityInvestigation._schedule_answers(h, RUN, INVESTIGATION_TAG, "text", PROMPT, TURN)
        await asyncio.gather(*h.__dict__["_answer_tasks"])
        assert pool.sql.count(ca.INSERT_SQL) == 1
    asyncio.run(go())


def test_without_its_table_nothing_is_asked_and_the_run_goes_on(monkeypatch):
    async def go():
        assert await CuriosityInvestigation._ask_back(hub(monkeypatch, True, Pool(down=True)), VIEW) is VIEW
        assert await ca.store_answers(Pool(down=True), Reader({}), RUN, TURN, PROMPT) == 0
        assert await ca.store_answers(None, Reader({}), RUN, TURN, PROMPT) == 0 and await ca.read_showings(None) is None
    asyncio.run(go())


def test_a_graph_that_cannot_be_read_is_not_a_silence():
    pool = Pool()
    assert asyncio.run(ca.store_answers(pool, Reader(error=RuntimeError("down")), RUN, TURN, PROMPT)) == 0 and pool.sql == []


def test_every_place_where_a_turn_ends_keeps_the_answers():
    src = (Path(ca.__file__).parent / "curiosity_investigation.py").read_text()
    assert src.count("self._schedule_finding_bet(") == src.count("self._schedule_answers(") == 3
    for build in ("prompt = build_kickoff_prompt(", "prompt = build_self_inquiry_prompt("):
        before = src.split(build)[0]
        assert "view = await self._ask_back(view)" in before[before.rindex("await self._read_worldview("):]


@pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_DSN"), reason="TEST_POSTGRES_DSN (a disposable database) required")
def test_on_real_postgres_two_silent_runs_and_then_it_is_closed():
    import asyncpg

    async def go():
        schema = f"t_{uuid.uuid4().hex[:8]}"
        pool = await asyncpg.create_pool(os.environ["TEST_POSTGRES_DSN"], min_size=1, max_size=2, server_settings={"search_path": schema})
        try:
            async with pool.acquire() as conn:
                await conn.execute(f"CREATE SCHEMA {schema}")
                await conn.execute(MIGRATION.read_text())
                await conn.execute(MIGRATION.read_text())
                await conn.execute("CREATE TABLE orion_pursuit (pursuit_id text, opened_turn_id text, about_ref text, state text, opened_at timestamptz DEFAULT now())")
                await conn.execute("INSERT INTO orion_pursuit VALUES ('pursuit_1', $1, 'prior:p.bet', 'open')", TURN)

            class AnyRun(Reader):
                def query(self, cypher):
                    return self.rows

            assert await ca.store_answers(pool, AnyRun(), "aa110000", "turn-0", PROMPT) == 1
            assert await ca.store_answers(pool, AnyRun({"q1": "keep | late"}), "aa110000", "turn-0", PROMPT) == 0, "the first one stays"
            assert ab.next_showing(ca.showings(await ca.read_showings(pool)), *ab.questions_in(PROMPT)["Q1"]) == 2
            assert await ca.store_answers(pool, AnyRun({"q1": "not_sure | I have to look"}), "bb220000", TURN, PROMPT) == 1
            async with pool.acquire() as conn:
                rows = [dict(r) for r in await conn.fetch("SELECT * FROM mind_answer ORDER BY shown_count")]
            assert [(r["shown_count"], r["answer"], r["pursue"], r["pursuit_id"]) for r in rows] == [(1, "not_answered", False, None), (2, "not_sure", True, "pursuit_1")]
            assert ab.next_showing(ca.showings(await ca.read_showings(pool)), *ab.questions_in(PROMPT)["Q1"]) is None
        finally:
            async with pool.acquire() as conn:
                await conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            await pool.close()
    asyncio.run(go())
