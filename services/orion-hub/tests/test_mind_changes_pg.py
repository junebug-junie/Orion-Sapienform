"""Last known words and changes of mind against a real Postgres (scripts/mind_changes.py): the two migrations (twice), the grants, every
rule of part 6d, and the read the story and the letter use. Skipped without ORION_TEST_PG_URI (a throwaway database: each test makes and
drops its own schema). Every sentence is invented."""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.curiosity import last_words as L
from orion.curiosity.mind_change import TOLD_CHANGES_SQL
from orion.curiosity.tests.test_last_words import Reader
from orion.hub import live_turns
from orion.orion_day.changes_day import changes_section, gather_mind_changes
from scripts import mind_change_routes
from scripts.mind_changes import MindChangeDesk

DSN = os.getenv("ORION_TEST_PG_URI")
needs_pg = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
REPO = Path(__file__).resolve().parents[3]
MIGRATIONS = [REPO / f"services/orion-sql-db/manual_migration_{n}_v1.sql" for n in ("worldview_last_words", "mind_change")]
T0 = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)
RUN, OTHER = "aaaaaaaaaaaa", "bbbbbbbbbbbb"


class World:
    """A graph, a clock and a desk."""

    def __init__(self, pool):
        self.pool, self.at = pool, T0
        self.graph = Reader(Prior=[{"prior_id": "tea", "claim": "Tea cools fast", "status": "open", "times_tested": 1}],
                            Finding=[{"finding_id": "f1", "text": "Nine minutes"}], Concept=[{"concept_id": "warm", "note": "What a cup is"}])
        self.desk = MindChangeDesk(reader=self.graph, pool_provider=lambda: pool, now=lambda: self.at)

    @property
    def tea(self):
        return self.graph.rows["Prior"][0]

    async def later(self, minutes=5, **tea):
        self.at += timedelta(minutes=minutes)
        self.tea.update(tea)
        return await self.desk.compare("test")

    async def rows(self, sql="SELECT * FROM mind_change ORDER BY created_at, change_id"):
        return [dict(r) for r in await self.pool.fetch(sql)]


def with_world(play):
    async def go():
        asyncpg = pytest.importorskip("asyncpg")
        schema = "mind_change_test_" + uuid4().hex[:10]
        admin = await asyncpg.connect(DSN)
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            pool = await asyncpg.create_pool(DSN, min_size=1, max_size=4, server_settings={"search_path": schema})
            try:
                for path in (*MIGRATIONS, *MIGRATIONS):
                    await pool.execute(path.read_text())
                await play(World(pool))
            finally:
                await pool.close()
        finally:
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
            await admin.close()

    live_turns._reset_for_tests()
    asyncio.run(go())
    live_turns._reset_for_tests()


@needs_pg
def test_the_first_read_fills_and_says_nothing_and_a_new_node_later_does_too():
    async def play(w):
        assert await w.desk.compare("test") == {}
        w.graph.rows["Finding"].append({"finding_id": "f2", "text": "New today"})
        assert await w.later() == {}
        assert await w.rows() == [] and len(await w.rows("SELECT * FROM worldview_last_words")) == 4
    with_world(play)


@needs_pg
def test_new_words_are_one_row_with_the_old_words_whole_and_confidence_alone_is_none():
    async def play(w):
        long = "Tea cools fast. " * 200
        w.tea["claim"] = long
        await w.desk.compare("test")
        assert await w.later(confidence=0.9, times_tested=5) == {}
        w.at += timedelta(minutes=1)
        w.desk.turns.run_opened(RUN, "corr-a")
        changes = await w.later(4, claim="Tea cools slowly")
        assert list(changes) == ["prior:tea"] and await w.later() == {}
        (row,) = await w.rows()
        assert row["old_words"] == long.strip() and row["new_words"] == "Tea cools slowly" and row["kind"] == "words"
        assert (row["made_by"], row["reason"], row["answer_id"], row["times_tested"]) == ("unknown", None, None, 5)   # opened after the last read
        assert row["between_from"] == T0 + timedelta(minutes=5) and row["between_to"] == T0 + timedelta(minutes=10)
        assert (await w.rows("SELECT confidence, words FROM worldview_last_words WHERE node_key = 'prior:tea'")) == [{"confidence": 0.9, "words": "Tea cools slowly"}]
    with_world(play)


@needs_pg
def test_a_lone_run_is_named_and_two_open_ones_are_an_unknown_hand_unless_the_node_says():
    async def play(w):
        w.desk.turns.run_opened(RUN, "corr-a")
        await w.desk.compare("run_start")
        await w.later(claim="one")
        w.desk.turns.run_opened(OTHER, "corr-b")
        await w.later(claim="two")
        await w.later(claim="three", last_run_id=OTHER)
        w.desk.turns.run_closed("corr-b")
        await w.later(claim="four")                       # B was open for part of this time
        await w.later(claim="five", last_run_id=None)      # A alone again
        with live_turns.opened("chat-1", browser_turn_outside_docker=True):
            await w.later(claim="six")
        assert [(r["new_words"], r["made_by"], r["run_id"]) for r in await w.rows("SELECT * FROM mind_change ORDER BY between_to")] == [
            ("one", "run", RUN), ("two", "unknown", None), ("three", "run", OTHER), ("four", "unknown", None), ("five", "run", RUN), ("six", "unknown", None)]
        assert (await w.rows())[0]["event_ids"] in ([], [f"curiosity_run:{RUN}"], [f"curiosity_run:{OTHER}"])
    with_world(play)


@needs_pg
def test_a_failed_cut_or_empty_read_changes_nothing(monkeypatch):
    async def play(w):
        await w.desk.compare("test")
        before = await w.rows("SELECT * FROM worldview_last_words ORDER BY 1")
        w.graph.broken = ("Concept",)
        assert await w.later(claim="unseen") is None
        w.graph.broken = ()
        monkeypatch.setattr(L, "READ_LIMIT", 1)
        assert await w.later() is None
        monkeypatch.setattr(L, "READ_LIMIT", 10_000)
        kept, w.graph.rows = w.graph.rows, {}
        assert await w.desk.compare("test") is None
        w.graph.rows = {**kept, "Concept": []}
        assert await w.desk.compare("test") is None, "one label that is empty is a graph being rebuilt"
        assert await w.rows("SELECT * FROM worldview_last_words ORDER BY 1") == before and await w.rows() == []
        w.graph.rows = kept
        assert list(await w.later()) == ["prior:tea"]
        assert (await w.rows())[0]["between_from"] == T0, "the wider time is said"
    with_world(play)


@needs_pg
def test_a_node_that_leaves_and_one_that_comes_back_are_a_row_each_with_the_last_words():
    async def play(w):
        other = {"finding_id": "f2", "text": "Another"}
        w.graph.rows["Finding"].append(other)
        await w.desk.compare("test")
        gone = w.graph.rows["Finding"][0]
        w.graph.rows["Finding"] = [other]
        assert list(await w.later()) == ["finding:f1"] and await w.later() == {}, "said once"
        assert (await w.rows("SELECT gone_at FROM worldview_last_words WHERE node_key = 'finding:f1'"))[0]["gone_at"] is not None
        w.graph.rows["Finding"] = [other, dict(gone)]
        assert list(await w.later()) == ["finding:f1"] and await w.later() == {}, "the same words, and still a change"
        w.graph.rows["Finding"] = [other]
        await w.later()
        got = await w.rows("SELECT * FROM mind_change ORDER BY between_to")
        assert [(r["kind"], r["old_words"], r["new_words"], r["made_by"]) for r in got] == [
            ("gone", "Nine minutes", None, "unknown"), ("returned", "Nine minutes", "Nine minutes", "unknown"), ("gone", "Nine minutes", None, "unknown")]
        assert got[1]["between_from"] == got[0]["between_to"]
        w.graph.rows["Finding"] = [other, dict(gone)]
        await w.later()
        assert (await w.rows("SELECT gone_at FROM worldview_last_words WHERE node_key = 'finding:f1'"))[0]["gone_at"] is None
    with_world(play)


@needs_pg
def test_the_hourly_pass_waits_for_the_stored_time():
    async def play(w):
        await w.desk.hourly()
        w.at += timedelta(minutes=59)
        w.tea["claim"] = "changed by hand"
        await w.desk.hourly()
        assert await w.rows() == []
        w.at += timedelta(minutes=1)
        await MindChangeDesk(reader=w.graph, pool_provider=lambda: w.pool, now=lambda: w.at).hourly()    # another Hub, the same store
        (row,) = await w.rows()
        assert row["made_by"] == "unknown" and row["between_to"] - row["between_from"] == timedelta(hours=1)
    with_world(play)


@needs_pg
def test_orions_command_keeps_old_words_reason_and_turn_and_another_compare_does_not_take_it():
    async def play(w):
        w.desk.turns.run_opened(RUN, "turn-1")
        app = FastAPI()
        app.include_router(mind_change_routes.router)
        app.state.mind_change_desk = w.desk
        from httpx import ASGITransport, AsyncClient
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://hub") as hub:
            async def ask(step, **body):
                return await hub.post(f"/api/mind-change/{step}", json={"turn_id": "turn-1", **body})

            assert (await ask("begin", target="prior:tea")).status_code == 403                # no such turn runs
            with live_turns.opened("turn-1", browser_turn_outside_docker=False):
                begun = (await ask("begin", target="prior:tea")).json()
                assert (begun["words"], begun["property"], begun["run_id"]) == ("Tea cools fast", "claim", RUN)
                assert (await ask("begin", target="prior:none")).status_code == 404
                assert await w.later(1, claim="Tea cools slowly") == {}                           # another run ends just now
                done = (await ask("done", target="prior:tea", reason="I timed it")).json()
                (row,) = await w.rows()
                assert done["change_id"] == row["change_id"] and row["old_words"] == "Tea cools fast"
                assert (row["made_by"], row["run_id"], row["reason"]) == ("orion_dig", RUN, "I timed it") and "correlation:turn-1" in row["event_ids"]
                assert (await ask("done", target="prior:tea", reason="again")).json()["change_id"] is None
                assert (await ask("why", target="prior:tea", reason="And I asked twice")).json()["change_id"] == row["change_id"]
                assert (await ask("why", target="finding:f1", reason="x")).status_code == 404
                w.graph.broken = ("Prior",)
                assert (await ask("begin", target="prior:tea")).status_code == 503
        rows = await w.rows()
        assert [r["kind"] for r in rows] in (["words", "reason_added"], ["reason_added", "words"])
        assert await w.rows("SELECT kind, reason FROM mind_change WHERE change_id LIKE 'mc_%'") == [{"kind": "words", "reason": "I timed it"}]
    with_world(play)


@needs_pg
def test_the_story_and_the_letter_take_only_rows_with_the_old_words_and_never_an_untested_belief():
    async def play(w):
        w.graph.rows["Prior"] += [{"prior_id": "guess", "claim": "Never tested", "times_tested": 0}, {"prior_id": "wrong", "claim": "Also never", "times_tested": 0}]
        w.graph.rows["Finding"].append({"finding_id": "f2"})
        await w.desk.compare("test")
        w.graph.rows["Prior"][1]["claim"] = "Still never tested"
        w.graph.rows["Prior"][2]["status"] = "refuted"
        w.graph.rows["Finding"][0]["text"] = "Ten [arc:x] minutes"
        w.graph.rows["Finding"][1]["text"] = "It had no words before"
        assert len(await w.later(claim="Tea cools slowly")) == 5
        await w.desk.add_reason("prior:tea", "I timed it", "turn-9")
        lo, hi = datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(2100, 1, 1, tzinfo=timezone.utc)
        told = {r["node_key"]: r["reason"] for r in await w.pool.fetch(TOLD_CHANGES_SQL, lo, hi)}
        assert told == {"prior:tea": "I timed it", "prior:wrong": None, "finding:f1": None}
        day = await gather_mind_changes(w.pool, lo, hi)
        said = changes_section(day)
        assert len(day.items) == 3 and "Why: I timed it" in said and "no reason given" in said and "[arc" not in said
        assert await gather_mind_changes(w.pool, hi, hi) is None
    with_world(play)


@needs_pg
def test_the_grants_let_hub_and_durable_runs_do_what_they_do_and_no_more():
    async def play(w):
        code = "\n".join(line for name in ("grant_services_mind_change", "grant_orion_readonly_mind_change")
                         for line in (REPO / f"scripts/sql/2026-12-31_{name}.sql").read_text().splitlines() if not line.startswith("--"))
        assert "orion_scope" not in code
        schema = await w.pool.fetchval("SELECT current_schema()")
        for role in ("orion_hub", "orion_durable_runs", "orion_readonly"):
            await w.pool.execute(f"DO $$ BEGIN CREATE ROLE {role}; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
        await w.pool.execute(code.replace("public.", f'"{schema}".'))
        may = {(r["grantee"], r["table_name"], r["privilege_type"]) for r in await w.pool.fetch(
            "SELECT grantee, table_name, privilege_type FROM information_schema.role_table_grants WHERE table_schema = $1 AND grantee LIKE 'orion_%'", schema)}
        assert may == {("orion_hub", "worldview_last_words", p) for p in ("SELECT", "INSERT", "UPDATE")} | {
            ("orion_hub", "mind_change", "SELECT"), ("orion_hub", "mind_change", "INSERT"), ("orion_durable_runs", "mind_change", "SELECT")}
        for table in ("worldview_last_words", "mind_change"):
            assert not await w.pool.fetch(f'SELECT column_name FROM information_schema.columns WHERE table_schema = $1 AND table_name = $2 '
                                          "AND NOT has_column_privilege('orion_readonly', format('%I.%I', table_schema, table_name), column_name, 'SELECT')", schema, table)
    with_world(play)


def test_with_the_switch_off_there_is_no_desk_and_the_command_is_told_so():
    app = FastAPI()
    app.include_router(mind_change_routes.router)
    for step in ("begin", "done", "why"):
        got = TestClient(app).post(f"/api/mind-change/{step}", json={"turn_id": "t", "target": "prior:a"})
        assert got.status_code == 409 and got.json()["detail"] == mind_change_routes.OFF


def test_all_three_switches_are_off_unless_somebody_turns_them_on():
    from app.settings import Settings

    for name in ("WAY_ROUND_CHANGES_ENABLED", "WAY_ROUND_IN_STORY_ENABLED", "WAY_ROUND_IN_LETTER_ENABLED"):
        assert Settings.model_fields[name].default is False
        assert f"\n{name}=false\n" in (REPO / "services/orion-hub/.env_example").read_text()
