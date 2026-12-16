"""Project steps and the shelf of ideas against a real Postgres. Steps (PR #5271, Orion's review question 2): the real
migrations v1 to v5, then Hub's real store and the ledger read every step's prompt is built from. Ideas (issue #5273):
migration v6 on top, then the reads behind `dig project ideas` and the card in the step prompt. Skipped without ORION_TEST_PG_URI (a
throwaway database: the test creates and drops its own schema). CI: .github/workflows/orion-sql-writer-tests.yml."""
from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from uuid import uuid4

import pytest

from orion.dig import project as pr
from orion.dig import project_shelf as shelf
from orion.prime.intention_sources import project_step

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

SQL_DIR = Path(__file__).resolve().parents[3] / "services" / "orion-sql-db"
PID = "proj_111111111111"


async def _migrate(conn, versions) -> None:
    for n in versions:
        body = re.sub(r"--[^\n]*", "", (SQL_DIR / f"manual_migration_orion_project_v{n}.sql").read_text())
        for stmt in body.split(";"):  # one at a time: CREATE INDEX CONCURRENTLY refuses a transaction
            if stmt.strip():
                await conn.execute(stmt)


def test_the_real_insert_fails_before_v5_and_round_trips_after_it() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    schema = "orion_project_test_" + uuid4().hex[:10]

    async def go() -> None:
        admin = await asyncpg.connect(DSN)
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2, server_settings={"search_path": schema})
        try:
            store = pr.AsyncpgProjectStore(pool)
            async with pool.acquire() as conn:
                await _migrate(conn, (1, 2, 3, 4))
                await conn.execute(
                    "INSERT INTO orion_project (project_id, title, why, status, workdir, opened_at, active_slot) "
                    "VALUES ($1, 'Ridge', 'map the ridge well', 'active', '/x', now(), 1)", PID)
                # A row closed before v5, as the live table holds three of.
                await conn.execute(
                    "INSERT INTO orion_project_step (step_id, project_id, correlation_id, produced, artifact, "
                    "closed_at) VALUES ('step_old', $1, 'old', 1, 'abc1234', now() - interval '2 days')", PID)
            with pytest.raises(asyncpg.UndefinedColumnError):
                await store.record_step(PID, "early", 0)
            async with pool.acquire() as conn:
                await _migrate(conn, (5, 5))  # twice: changes nothing

            review = pr.StepReview(verdict="stop", quote="map the ridge", commits=("c" * 40, "d" * 40))
            first = await store.record_step(PID, "c1", 1, artifact="b" * 40, note="n", workdir="/x",
                                            plan_updated=False, review=review)
            assert await store.step_by_correlation("c1") == first
            refused = await store.record_step(PID, "c2", 0, note="plan only", plan_updated=True,
                                              review=pr.StepReview(refused="a" + chr(0) + chr(0xD800)))
            assert await store.step_by_correlation("c2") == refused and refused.review_refused == "a?"
            again = await store.record_step(PID, "c1", 0)  # the same carry closed twice
            assert again == first
            old = await store.step_by_correlation("old")
            assert (old.plan_updated, old.review_verdict, old.review_commits) == (None, None, None)
            assert await store.why_and_closed_steps(PID) == ("map the ridge well", 3)

            for n in range(3):  # push the review out of the three newest rows
                await store.record_step(PID, f"late{n}", 0)
            async with pool.acquire() as conn:
                await conn.execute("UPDATE orion_project_step SET closed_at = now() + interval '1 hour' "
                                   "WHERE correlation_id LIKE 'late%'")
                rows = [dict(r) for r in await conn.fetch(pr.LEDGER_SQL, PID)]
                assert await conn.fetch(pr.LEDGER_SQL, "proj_none") == []
            assert len(rows) == 3 and all(r["review_verdict"] is None for r in rows)
            assert rows[0]["closed_steps"] == 6 and rows[0]["last_verdict"] == "stop"
        finally:
            await pool.close()
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
            await admin.close()

    asyncio.run(go())


def test_v6_keeps_old_projects_and_allows_one_project_per_idea() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    schema = "orion_project_test_" + uuid4().hex[:10]
    add = ("INSERT INTO orion_project (project_id, title, why, status, workdir, opened_at, active_slot, idea_id) "
           "VALUES ($1, 'Ridge', 'w', 'active', '/x', now(), $2, $3)")

    async def go() -> None:
        conn = await asyncpg.connect(DSN)
        await conn.execute(f'CREATE SCHEMA "{schema}"')
        await conn.execute(f'SET search_path TO "{schema}"')
        try:
            await _migrate(conn, (1, 2, 3, 4, 5))
            await conn.execute("INSERT INTO orion_project (project_id, title, why, status, workdir, opened_at, "
                               "active_slot) VALUES ($1, 'Old', 'w', 'active', '/x', now(), 1)", PID)
            await _migrate(conn, (6, 6))  # twice: changes nothing
            assert await conn.fetchval("SELECT indisvalid FROM pg_index WHERE indexrelid = 'uq_orion_project_idea'::regclass")
            for n, done in ((1, "ten hops"), (2, None)):
                await conn.execute("INSERT INTO orion_project_idea (idea_id, title, why, written_at, done_when) "
                                   "VALUES ($1, 'T', 'w', now() + $2 * interval '1 s', $3)", f"idea_{n}", n, done)
            await conn.execute(add, "proj_new", 2, "idea_1")
            with pytest.raises(asyncpg.UniqueViolationError):
                await conn.execute(add, "proj_twin", 3, "idea_1")
            await conn.execute(add, "proj_none", 3, None)  # two projects with no idea are no clash

            ideas = [json.loads(r[0]) for r in await conn.fetch(shelf.IDEAS_SQL)]
            assert [(i["idea_id"], i["project_id"], i["project_status"]) for i in ideas] == [
                ("idea_1", "proj_new", "active"), ("idea_2", None, None)]
            listed = [json.loads(r[0]) for r in await conn.fetch(pr.list_sql())]
            assert {r["project_id"]: r["idea_id"] for r in listed} == {
                PID: None, "proj_new": "idea_1", "proj_none": None}
            new = await project_step.fetch(conn, "project:proj_new")
            old = await project_step.fetch(conn, f"project:{PID}")
            assert (new["done_when"], old["title"], old["done_when"]) == ("ten hops", "Old", None)
        finally:
            await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
            await conn.close()

    asyncio.run(go())
