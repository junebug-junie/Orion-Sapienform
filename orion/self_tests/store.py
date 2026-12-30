"""The two tables of the tests on Orion's own mind (services/orion-sql-db/manual_migration_orion_self_test_v1.sql).

Nothing calls this yet. The caller will be Hub, where a run starts. ``pool`` is an asyncpg pool.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from orion.self_tests.draw import BLOCK, MAX_OPEN, SECTIONS, RunFacts, in_play, may_lose, next_loss, stratum
from orion.self_tests.grade import Start, grade

logger = logging.getLogger("orion.self_tests")

RUNS_FOR = timedelta(weeks=8)
SCORES_SETTLE = timedelta(days=1)   # the last run still has to finish and get its score
LOCK = 32911230                     # one draw, start or end at a time (issue #3291, 12-30)

# The two oldest tests that have not ended. A third one waits. One whose time is over draws no more and holds no place.
OPEN_SQL = ("SELECT test_id, left_out, started_at FROM orion_self_test WHERE ended_at IS NULL AND (ends_at IS NULL OR ends_at > $1) "
            "ORDER BY started_at NULLS LAST, created_at, test_id LIMIT $2")
BLOCK_SQL = ("SELECT block, lost, tests FROM orion_self_test_draw WHERE stratum = $1 AND block = "
             "(SELECT max(block) FROM orion_self_test_draw WHERE stratum = $1) ORDER BY place")
ROWS_SQL = ("SELECT d.stratum, d.block, d.place, d.sections, d.tests, d.lost, r.novelty FROM orion_self_test_draw d "
            "LEFT JOIN curiosity_finding_register r USING (run_id) WHERE $1 = ANY (d.tests) ORDER BY d.stratum, d.block, d.place")


async def add_test(pool: Any, *, test_id: str, left_out: str, expects: str, because: str, added_by: str) -> None:
    """Store a hunch. It starts with its first draw, when fewer than two others are running."""
    if left_out not in SECTIONS:
        raise ValueError(f"no code can leave out {left_out!r} (only {SECTIONS})")
    if not because.strip():
        raise ValueError("a hunch says why")
    await pool.execute("INSERT INTO orion_self_test (test_id, left_out, expects, because, added_by) VALUES ($1, $2, $3, $4, $5)",
                       test_id, left_out, expects, because.strip(), added_by)


async def draw_start(pool: Any, run_id: str, facts: RunFacts, *, now: Optional[datetime] = None) -> Optional[str]:
    """What this run goes without. None: nothing, it is a usual run. The draw is stored before it is returned.

    Any failure gives a usual run and no record. The same run asked twice gets its first draw."""
    try:
        allowed = may_lose(facts)
        if not allowed:
            return None
        now = now or datetime.now(timezone.utc)
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
            had = await conn.fetchrow("SELECT lost FROM orion_self_test_draw WHERE run_id = $1", run_id)
            if had is not None:
                return had["lost"]
            tests = {r["left_out"]: r for r in await conn.fetch(OPEN_SQL, now, MAX_OPEN)}
            sections = in_play(allowed, tests)
            if not sections:
                return None
            ids, name = [tests[s]["test_id"] for s in sections], stratum(facts.kind, sections)
            rows = await conn.fetch(BLOCK_SQL, name)
            # A block belongs to its tests. A new test on the same section starts a new one.
            same = bool(rows) and len(rows) < BLOCK and list(rows[0]["tests"]) == ids
            block = rows[0]["block"] + (0 if same else 1) if rows else 0
            so_far = [r["lost"] for r in rows] if same else []
            lost = next_loss(so_far, sections)
            await conn.execute("INSERT INTO orion_self_test_draw (run_id, drawn_at, stratum, block, place, sections, tests, lost) "
                               "VALUES ($1, $2, $3, $4, $5, $6, $7, $8)", run_id, now, name, block, len(so_far), list(sections), ids, lost)
            await conn.execute("UPDATE orion_self_test SET started_at = $2, ends_at = $3 WHERE test_id = ANY ($1) AND started_at IS NULL",
                               ids, now, now + RUNS_FOR)
        return lost
    except Exception as exc:  # noqa: BLE001 -- a test must never cost Orion a run
        # No run id and no draw here: Orion can read the logs.
        logger.warning("orion_self_test_draw_failed %s", type(exc).__name__)
        return None


async def stop_test(pool: Any, test_id: str, *, by: str) -> bool:
    """Orion or Juniper stops a test. No reason is asked, and there is no answer. False: it had ended already."""
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        done = await conn.execute("UPDATE orion_self_test SET ended_at = now(), stopped_by = $2 WHERE test_id = $1 AND ended_at IS NULL",
                                  test_id, by)
    return done == "UPDATE 1"


async def answer_test(pool: Any, test_id: str, *, now: Optional[datetime] = None) -> Optional[dict]:
    """Work the answer out and store it, once. None: it is not time yet, or the test has ended."""
    now = now or datetime.now(timezone.utc)
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        test = await conn.fetchrow("SELECT left_out, expects, ends_at FROM orion_self_test WHERE test_id = $1 AND ended_at IS NULL", test_id)
        if test is None or test["ends_at"] is None or now < test["ends_at"] + SCORES_SETTLE:
            return None
        starts = [Start(r["stratum"], r["block"], r["place"], tuple(r["sections"]), r["lost"], r["novelty"])
                  for r in await conn.fetch(ROWS_SQL, test_id)]
        got = grade(starts, test["left_out"], test["expects"])
        answer = {**asdict(got), "words": got.words()}
        await conn.execute("UPDATE orion_self_test SET answer = $2::jsonb, ended_at = $3 WHERE test_id = $1", test_id, json.dumps(answer), now)
    return answer
