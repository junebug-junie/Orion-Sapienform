"""The project step close against a real Postgres (PR #5271, Orion's review question 2): the real migrations v1 to v5,
then Hub's real store and the ledger read every step's prompt is built from. Skipped without ORION_TEST_PG_URI (a
throwaway database: the test creates and drops its own schema). CI: .github/workflows/orion-sql-writer-tests.yml."""
from __future__ import annotations

import asyncio
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from orion.dig import project as pr
from orion.prime.project_concerns import ACTIVE_PROJECTS_SQL, open_missing_project_concerns
from orion.prime.state import PrimeStateV1
from orion.prime.thought import _concern_line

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

            # From a recorded stop to the line Prime chooses from (issue #5272), and the same verdict as the prompt.
            async def both() -> tuple[dict, str]:
                async with pool.acquire() as conn:
                    seen = [dict(r) for r in await conn.fetch(ACTIVE_PROJECTS_SQL)]
                    prompt = (await conn.fetch(pr.LEDGER_SQL, PID))[0]["last_verdict"]
                return {r["project_id"]: r for r in seen}, prompt

            other = "proj_222222222222"
            async with pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO orion_project (project_id, title, why, status, workdir, opened_at, active_slot) "
                    "VALUES ($1, 'Other', 'another', 'active', '/y', now(), 2)", other)
                stopped_on = await conn.fetchval("SELECT closed_at FROM orion_project_step WHERE correlation_id = 'c1'")
                latest = await conn.fetchval("SELECT max(closed_at) FROM orion_project_step")
            seen, prompt = await both()
            assert (seen[PID]["last_verdict"], prompt, seen[other]["last_verdict"]) == ("stop", "stop", None)
            # The day after the latest step, not the wall clock: the 'late' rows sit an hour ahead, so after
            # 23:00 UTC "now + 1 day" was their own day and used up the attempt (failed CI twice near midnight).
            now = latest + timedelta(days=1)
            state, added = open_missing_project_concerns(PrimeStateV1(), list(seen.values()), now)
            lines = [_concern_line(c, now, take_on=True) for c in state.concerns]
            # One family slot (issue #4913). Neither project has held it, and the rows carry no
            # opened_at, so the earlier project id is seated. The other project gets no line.
            assert len(added) == 1 and len(lines) == 1
            assert state.concerns[0].event_ref == f"project:{PID}"
            assert (f"Ridge (my review of {stopped_on:%Y-%m-%d} said stop; my own judgement, not checked): "
                    "map the ridge well") in lines[0]

            # A newer review clears it. Everything before is moved into the past, then the real writer closes a step.
            async with pool.acquire() as conn:
                await conn.execute("UPDATE orion_project_step SET closed_at = closed_at - interval '2 days'")
            await store.record_step(PID, "changed", 0, review=pr.StepReview(
                verdict="on_purpose", quote="map the ridge", commits=("c" * 40,)))
            seen, prompt = await both()
            assert (seen[PID]["last_verdict"], prompt) == ("on_purpose", "on_purpose")

            # Two reviews closed at the same moment: the higher step id, for both readers.
            async with pool.acquire() as conn:
                await conn.execute("UPDATE orion_project_step SET closed_at = now() WHERE review_verdict IS NOT NULL")
                last = await conn.fetchval("SELECT review_verdict FROM orion_project_step "
                                           "WHERE review_verdict IS NOT NULL ORDER BY step_id DESC LIMIT 1")
            seen, prompt = await both()
            assert (seen[PID]["last_verdict"], prompt) == (last, last)
        finally:
            await pool.close()
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
            await admin.close()

    asyncio.run(go())
