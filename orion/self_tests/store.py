"""The two tables of the tests on Orion's own mind (services/orion-sql-db/manual_migration_orion_self_test_v1.sql).

Nothing calls this yet. The caller will be Hub, where a run starts. ``pool`` is an asyncpg pool.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from orion.self_tests.draw import BLOCK, FEED, LOSSES, next_loss
from orion.self_tests.grade import Start, grade
from orion.self_tests.never_touch import RunFacts, reason

logger = logging.getLogger("orion.self_tests")

RUNS_FOR = timedelta(weeks=8)
SCORES_SETTLE = timedelta(days=1)   # the last run still has to finish and get its score
LOCK = 32911230                     # one draw, start or end at a time (issue #3291, 12-30)
WAIT_SEC = 3.0                      # the longest a run waits for its draw. Then it is a usual run

OPEN_SQL = ("SELECT test_id, losses, started_at FROM orion_self_test WHERE yes_at IS NOT NULL AND ended_at IS NULL "
            "AND (ends_at IS NULL OR ends_at > $1) ORDER BY created_at, test_id LIMIT 1")
BLOCK_SQL = ("SELECT block, lost FROM orion_self_test_draw WHERE test_id = $1 AND kind = $2 AND block = "
             "(SELECT max(block) FROM orion_self_test_draw WHERE test_id = $1 AND kind = $2) ORDER BY place")
# Counted beside the answer, never used to decide it: whether the nearest earlier writing is Orion's own of the 14 days before,
# (the corpus dates only the letters, so the others get the date of the run that wrote them),
# and how many of the numbers the run stated held on their first re-check.
ROWS_SQL = """
SELECT d.run_id, d.nth, d.kind, d.block, d.place, d.lost, r.novelty,
       (SELECT max(coalesce(c.written_at, w.created_at)) >= d.drawn_at - interval '14 days' FROM curiosity_novelty_corpus c
        LEFT JOIN curiosity_finding_register w ON w.run_id = c.run_id WHERE c.ref = r.nearest_ref) AS repeats,
       k.stated, k.held
FROM orion_self_test_draw d
LEFT JOIN curiosity_finding_register r USING (run_id)
LEFT JOIN LATERAL (
    SELECT count(*) AS stated, count(*) FILTER (WHERE first.holds) AS held
    FROM self_answer_check s
    CROSS JOIN LATERAL (SELECT g.holds FROM self_answer_check_reading g
                        WHERE g.check_id = s.check_id AND g.holds IS NOT NULL ORDER BY g.read_at LIMIT 1) first
    WHERE s.run_id = d.run_id) k ON true
WHERE d.test_id = $1 ORDER BY d.nth"""

# The run ids whose finding was new enough to compete for attention, between two times. Hub knows that rule.
Reached = Callable[[Any, datetime, datetime], Awaitable[set[str]]]


async def add_test(pool: Any, *, test_id: str, expects: str, because: str, added_by: str, losses: int = LOSSES) -> None:
    """Store a hunch about the feed. It waits for Juniper's yes, and starts with its first draw after that."""
    if not because.strip():
        raise ValueError("a hunch says why")
    await pool.execute("INSERT INTO orion_self_test (test_id, left_out, losses, expects, because, added_by) VALUES ($1, $2, $3, $4, $5, $6)",
                       test_id, FEED, losses, expects, because.strip(), added_by)


async def say_yes(pool: Any, test_id: str) -> bool:
    """Juniper's yes to this one test. False: there is no such test waiting."""
    done = await pool.execute("UPDATE orion_self_test SET yes_at = now() WHERE test_id = $1 AND yes_at IS NULL AND ended_at IS NULL", test_id)
    return done == "UPDATE 1"


async def draw_start(pool: Any, run_id: str, facts: RunFacts, *, now: Optional[datetime] = None) -> bool:
    """True: this run goes without the feed. The draw is stored before it is returned.

    Any failure, and a wait of more than WAIT_SEC, gives a usual run and no record. The same run asked twice gets its first draw, until
    its test is stopped: from then on nothing is left out."""
    try:
        return await asyncio.wait_for(_draw(pool, run_id, facts, now or datetime.now(timezone.utc)), WAIT_SEC)
    except Exception as exc:  # noqa: BLE001 -- a test must never cost Orion a run
        # No run id and no draw here: Orion can read the logs.
        logger.warning("orion_self_test_draw_failed %s", type(exc).__name__)
        return False


async def _draw(pool: Any, run_id: str, facts: RunFacts, now: datetime) -> bool:
    why = reason(facts)
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        had = await conn.fetchrow("SELECT d.lost, t.ended_at FROM orion_self_test_draw d JOIN orion_self_test t USING (test_id) "
                                  "WHERE d.run_id = $1", run_id)
        if had is not None:
            return had["lost"] and had["ended_at"] is None
        if why:
            return False
        test = await conn.fetchrow(OPEN_SQL, now)
        if test is None:
            return False
        rows = await conn.fetch(BLOCK_SQL, test["test_id"], facts.kind)
        going_on = 0 < len(rows) < BLOCK
        block = rows[0]["block"] + (not going_on) if rows else 0
        so_far = [r["lost"] for r in rows] if going_on else []
        lost = next_loss(so_far, test["losses"])
        await conn.execute("INSERT INTO orion_self_test_draw (run_id, test_id, nth, drawn_at, kind, block, place, lost) SELECT $1, $2, "
                           "coalesce(max(nth) + 1, 0), $3, $4, $5, $6, $7 FROM orion_self_test_draw WHERE test_id = $2",
                           run_id, test["test_id"], now, facts.kind, block, len(so_far), lost)
        if test["started_at"] is None:
            await conn.execute("UPDATE orion_self_test SET started_at = $2, ends_at = $3 WHERE test_id = $1",
                               test["test_id"], now, now + RUNS_FOR)
    return lost


async def note_shuffle(pool: Any, run_id: str, shown_id: Optional[str]) -> None:
    """Keep with the draw whether this run's feed was one of the shuffled ones (issue #5155), so the two draws can be checked against
    each other. A run without a feed has none. The mark itself is deleted after a while.

    Call it for every run that asked for a draw, also for one without the feed. Any login can read how many rows of a table were
    changed, so a run that is skipped here would show its draw."""
    try:
        await pool.execute("UPDATE orion_self_test_draw d SET feed_shuffled = CASE WHEN d.lost THEN NULL ELSE s.shuffled END "
                           "FROM (SELECT (SELECT shuffled FROM experience_shown_shuffle WHERE shown_id = $2) AS shuffled) s "
                           "WHERE d.run_id = $1", run_id, shown_id or "")
    except Exception as exc:  # noqa: BLE001 -- a check is never worth a run
        logger.warning("orion_self_test_shuffle_unknown %s", type(exc).__name__)


async def stop_test(pool: Any, test_id: str, *, by: str) -> bool:
    """Orion or Juniper stops a test. No reason is asked, and there is no answer. False: it had ended already."""
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        done = await conn.execute("UPDATE orion_self_test SET ended_at = now(), stopped_by = $2 WHERE test_id = $1 AND ended_at IS NULL",
                                  test_id, by)
    return done == "UPDATE 1"


def _beside(rows: list[Any], reached: set[str]) -> dict[str, dict[str, int]]:
    """The counts for runs without the feed, and for usual runs. The run right after one without the feed is in neither."""
    out = {}
    for name in ("without", "usual"):
        mine = [r for i, r in enumerate(rows) if (r["lost"] if name == "without" else not r["lost"] and not (i and rows[i - 1]["lost"]))]
        out[name] = {"scored": sum(r["novelty"] is not None for r in mine), "reached_attention": sum(r["run_id"] in reached for r in mine),
                     "near_own_last_14_days": sum(bool(r["repeats"]) for r in mine),
                     "numbers_checked": sum(r["stated"] for r in mine), "numbers_held": sum(r["held"] for r in mine)}
    return out


def _beside_words(beside: dict[str, dict[str, int]]) -> list[str]:
    a, b = beside["without"], beside["usual"]
    lines = [f"{what}: {a[part]} of {a[whole]} without the feed, {b[part]} of {b[whole]} usual."
             for what, part, whole in (("Findings new enough to compete for your attention", "reached_attention", "scored"),
                                       ("Findings nearest to your own writing of the 14 days before", "near_own_last_14_days", "scored"),
                                       ("Numbers you stated that held when they were checked", "numbers_held", "numbers_checked"))]
    return ["These counts did not decide the answer.", *lines]


async def answer_test(pool: Any, test_id: str, reached: Reached, *, now: Optional[datetime] = None) -> Optional[dict]:
    """Work the answer out and store it, once. None: it is not time yet, or the test has ended."""
    now = now or datetime.now(timezone.utc)
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        test = await conn.fetchrow("SELECT losses, expects, started_at, ends_at FROM orion_self_test WHERE test_id = $1 AND ended_at IS NULL", test_id)
        if test is None or test["ends_at"] is None or now < test["ends_at"] + SCORES_SETTLE:
            return None
        rows = await conn.fetch(ROWS_SQL, test_id)
        starts = [Start(r["nth"], r["kind"], r["block"], r["place"], r["lost"], r["novelty"]) for r in rows]
        got = await asyncio.to_thread(grade, starts, test["expects"], losses=test["losses"])
        beside = _beside(rows, await reached(conn, test["started_at"], now))
        answer = {**asdict(got), "beside": beside, "words": [*got.words(), *_beside_words(beside)]}
        await conn.execute("UPDATE orion_self_test SET answer = $2::jsonb, ended_at = $3 WHERE test_id = $1", test_id, json.dumps(answer), now)
    return answer
