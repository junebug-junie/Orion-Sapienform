"""The two tables of the tests on Orion's own mind (services/orion-sql-db/manual_migration_orion_self_test_v1.sql).

The caller is Hub (services/orion-hub/scripts/self_test_desk.py). ``pool`` is an asyncpg pool.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, NamedTuple, Optional

from orion.curiosity.now_section import HEADER as FEED_HEADER
from orion.self_tests.doors import DOORS, elsewhere, moments
from orion.self_tests.draw import BLOCK, FEED, LOSSES, next_loss
from orion.self_tests.grade import Noticed, Start, few_starts, grade
from orion.self_tests.never_touch import RunFacts, reason
from orion.self_tests.says_missing import says_missing

logger = logging.getLogger("orion.self_tests")

RUNS_FOR = timedelta(weeks=8)
FEW_OVER = timedelta(days=14)       # how far back Hub's card looks for whether fewer runs take part than expected
KEEP_TRYING = timedelta(days=3)     # for what the runs wrote. After that the answer is "could not be told"
SCORES_SETTLE = timedelta(days=1)   # the last run still has to finish and get its score
LOCK = 32911230                     # one draw, start or end at a time (issue #3291, 12-30)
WAIT_SEC = 3.0                      # the longest a run waits for each part of its draw. Then it is a usual run
READ_AT_ONCE = 10                   # stored prompts read at once: each is about 100,000 characters

# The one test Juniper and Orion agreed on (issue #3291, 2026-12-30): Orion's own hunch, in their words. It waits for Juniper's yes.
FIRST_TEST = {"test_id": "feed-1", "expects": "down", "because": "My new ideas come mostly from the feed of recent moments.", "added_by": "orion"}

OPEN_SQL = ("SELECT test_id, losses, started_at FROM orion_self_test WHERE yes_at IS NOT NULL AND ended_at IS NULL "
            "AND (ends_at IS NULL OR ends_at > $1) ORDER BY created_at, test_id LIMIT 1")
BLOCK_SQL = ("SELECT block, lost FROM orion_self_test_draw WHERE test_id = $1 AND kind = $2 AND block = "
             "(SELECT max(block) FROM orion_self_test_draw WHERE test_id = $1 AND kind = $2) ORDER BY place")
# Counted beside the answer, never used to decide it: whether the run stored an answer to a lived question (its row carries the run id),
# whether the nearest earlier writing is Orion's own of the 14 days before,
# (only letters carry their own date there. The others are dated by when they were first stored, a few hours after they were written),
# and how many of the numbers the run stated held on their first re-check.
ROWS_SQL = """
SELECT d.run_id, d.nth, d.kind, d.block, d.place, d.lost, r.novelty, r.register AS label,
       (SELECT min(coalesce(c.written_at, c.created_at)) >= d.drawn_at - interval '14 days' FROM curiosity_novelty_corpus c
        WHERE c.ref = r.nearest_ref) AS repeats,
       k.stated, k.held, d.pinned_left_out, d.feed LIKE 'failed%' AS feed_failed,
       EXISTS (SELECT 1 FROM self_concept_history h WHERE h.entry_id = 'self-lived:' || d.run_id) AS lived
FROM orion_self_test_draw d
LEFT JOIN curiosity_finding_register r USING (run_id)
LEFT JOIN LATERAL (
    SELECT count(*) AS stated, count(*) FILTER (WHERE first.holds) AS held
    FROM self_answer_check s
    CROSS JOIN LATERAL (SELECT g.holds FROM self_answer_check_reading g
                        WHERE g.check_id = s.check_id AND g.holds IS NOT NULL ORDER BY g.read_at LIMIT 1) first
    WHERE s.run_id = d.run_id) k ON true
WHERE d.test_id = $1 ORDER BY d.nth"""

# What a run wrote, for says_missing.py. On its own, because an answer needs it and the prompts below are long.
OUTPUTS_SQL = """
SELECT d.run_id, (SELECT string_agg(j.body, chr(10)) FROM journal_entries j WHERE j.source_ref = 'curiosity:' || d.run_id) AS output
FROM orion_self_test_draw d WHERE d.test_id = $1"""

# What a run was given, for the counts of doors.py. The CASE keeps Postgres from reading ``raw`` of the
# other stages (services/orion-hub/scripts/voice_readout.py).
PROMPTS_SQL = """
SELECT d.run_id, d.lost, d.drawn_at,
       (SELECT CASE WHEN s.stage = 'motor_boot' THEN s.raw->>'prompt' END FROM cockpit_turn_sighting s
        WHERE s.correlation_id = d.turn_id AND s.stage = 'motor_boot' ORDER BY s.seq DESC LIMIT 1) AS prompt
FROM orion_self_test_draw d WHERE d.test_id = $1 AND d.nth > $2 AND d.nth <= $3 ORDER BY d.nth DESC"""

# Whether Orion's login can read a draw, asked of Postgres itself. ``hidden``: no column of the draws. ``others``: views it can read that take from them, also
# through other views, and owner's-rights functions it can call that name the table. What such a function puts together at run time is not seen.
# ``gated``: our view is there, can be read, and is still the join with ended tests and nothing more. Ids, not names: Hub's login may lack a schema.
BLIND_SQL = r"""
WITH RECURSIVE t AS (SELECT to_regclass('public.orion_self_test_draw')::oid AS oid),
     ours AS (SELECT c.oid FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'orion_scope' AND c.relname = 'orion_self_test_draw'),
     v AS (SELECT oid FROM t UNION
           SELECT r.ev_class FROM v JOIN pg_depend d ON d.refclassid = 'pg_class'::regclass AND d.refobjid = v.oid AND d.classid = 'pg_rewrite'::regclass
           JOIN pg_rewrite r ON r.oid = d.objid WHERE v.oid NOT IN (SELECT oid FROM ours))
SELECT (SELECT NOT has_table_privilege(o.oid, t.oid, 'SELECT') AND NOT has_any_column_privilege(o.oid, t.oid, 'SELECT') FROM t) AS hidden,
       (SELECT count(*) FROM v WHERE oid NOT IN (SELECT oid FROM t UNION SELECT oid FROM ours)
        AND (has_table_privilege(o.oid, oid, 'SELECT') OR has_any_column_privilege(o.oid, oid, 'SELECT')))
       + (SELECT count(*) FROM pg_proc p WHERE p.prosecdef AND has_function_privilege(o.oid, p.oid, 'EXECUTE')
          AND p.prosrc || coalesce(pg_get_function_sqlbody(p.oid), '') ILIKE '%orion_self_test_draw%') AS others,
       (SELECT has_table_privilege(o.oid, ours.oid, 'SELECT') AND x.def LIKE '%t.test_id = d.test_id AND t.ended_at IS NOT NULL%'
               AND x.def !~* '\m(or|union|where|left|right|full|case|select.*select.*select)\M' FROM ours,
               LATERAL (SELECT regexp_replace(translate(pg_get_viewdef(ours.oid), '()', ''), '\s+', ' ', 'g') AS def) x) AS gated
FROM pg_roles o WHERE o.rolname = 'orion_readonly'"""

# The run ids whose finding was new enough to compete for attention, between two times. Hub knows that rule.
Reached = Callable[[Any, datetime, datetime], Awaitable[set[str]]]


async def add_test(pool: Any, *, test_id: str, expects: str, because: str, added_by: str, losses: int = LOSSES) -> None:
    """Store a hunch about the feed. It waits for Juniper's yes, and starts with its first draw after that."""
    if not because.strip():
        raise ValueError("a hunch says why")
    await pool.execute("INSERT INTO orion_self_test (test_id, left_out, losses, expects, because, added_by) VALUES ($1, $2, $3, $4, $5, $6)",
                       test_id, FEED, losses, expects, because.strip(), added_by)


async def add_first_test(pool: Any) -> None:
    """Store the agreed test once. It is not stored again after it ended, and it draws nothing without Juniper's yes."""
    await pool.execute("INSERT INTO orion_self_test (test_id, left_out, losses, expects, because, added_by) VALUES ($1, $2, $3, $4, $5, $6) "
                       "ON CONFLICT DO NOTHING", FIRST_TEST["test_id"], FEED, LOSSES, FIRST_TEST["expects"], FIRST_TEST["because"],
                       FIRST_TEST["added_by"])


class Draw(NamedTuple):
    """``takes_part``: this run is in the test, so the questions of never_touch.py are left out of its list of lived questions.
    ``lost``: it also goes without the feed."""

    takes_part: bool
    lost: bool


USUAL = Draw(False, False)


async def fewer_than_expected(pool: Any, test_id: str, *, now: Optional[datetime] = None) -> bool:
    """Whether clearly fewer runs took part in the last FEW_OVER than expected. From the number of all starts, never by group. False in the first days."""
    now = now or datetime.now(timezone.utc)
    starts = await pool.fetchval("SELECT count(d.run_id) FROM orion_self_test t LEFT JOIN orion_self_test_draw d ON d.test_id = t.test_id AND d.drawn_at > $2 "
                                 "WHERE t.test_id = $1 AND t.started_at <= $2 AND t.ends_at > $3 AND t.ended_at IS NULL GROUP BY t.test_id", test_id, now - FEW_OVER, now)
    return starts is not None and few_starts(starts, FEW_OVER.days)


async def set_size(pool: Any, test_id: str, size: float) -> bool:
    """Orion's number: the smallest change that counts, in the usual spread. It can be changed until Juniper's yes, and not after it."""
    done = await pool.execute("UPDATE orion_self_test SET size_sd = $2, size_at = now() WHERE test_id = $1 AND yes_at IS NULL AND ended_at IS NULL "
                              "AND size_sd IS DISTINCT FROM $2", test_id, float(size))
    return done == "UPDATE 1"


async def blind_check(conn: Any) -> dict[str, Any]:
    """Whether Orion's login can read a draw, now. ``ok`` False also when it cannot be told."""
    row = await conn.fetchrow(BLIND_SQL)
    got = {"hidden": bool(row and row["hidden"]), "other_views": int(row["others"]) if row else None, "view_waits_for_the_end": bool(row and row["gated"])}
    return {"ok": got["hidden"] and got["other_views"] == 0 and got["view_waits_for_the_end"], "asked_about": "orion_readonly", **got}


def needs(size_sd: Optional[float], blind: dict[str, Any], *, filed: Optional[float] = None, filed_read: bool = True) -> list[str]:
    """What a test still lacks before Juniper can say yes to it. ``filed``: Orion's newest number on the act ledger."""
    out = []
    if not filed_read:
        out.append("Hub could not look on the act ledger, so nobody knows here whether Orion has said " + ("a number." if size_sd is None else "a newer number."))
    elif filed is not None and filed != size_sd:
        out.append(f"Orion said {filed:.2f}, and Hub has not taken it over yet. That takes about a minute. If this stays, it has failed.")
    elif size_sd is None:
        out.append("Orion has not said yet how large a change counts.")
    if not blind["ok"]:
        out.append("Orion's login could read which run drew what, or Hub could not tell. The access file for this test must be applied first.")
    return out


async def say_yes(pool: Any, test_id: str, size: Optional[float]) -> list[str]:
    """Juniper's yes to this one test, with the number she saw. []: stored, with the check that the draws are hidden. Else why not."""
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        test = await conn.fetchrow("SELECT size_sd FROM orion_self_test WHERE test_id = $1 AND yes_at IS NULL AND ended_at IS NULL", test_id)
        if test is None:
            return ["There is no such test waiting for a yes."]
        blind = await blind_check(conn)
        if lacks := needs(test["size_sd"], blind):
            return lacks
        if size is None or abs(size - test["size_sd"]) > 1e-6:
            return [f"Orion's number is now {test['size_sd']:.2f}. Look at the test again before you say yes."]
        await conn.execute("UPDATE orion_self_test SET yes_at = now(), blind_check = $2::jsonb WHERE test_id = $1", test_id, json.dumps(blind))
    return []


async def draw_start(pool: Any, run_id: str, facts: RunFacts, *, pinned: bool = False, now: Optional[datetime] = None) -> Draw:
    """What this run draws. The draw is stored before it is returned. ``pinned``: its list would have shown a question of never_touch.py.

    Any failure, and a wait of more than WAIT_SEC, gives a usual run. It leaves no record, except when the connection is lost or
    too slow while the record is being stored: then nobody knows, and the answer counts a run that had its feed all the same. The same run asked twice gets its
    first draw, until its test is stopped: from then on nothing is left out."""
    drawn = USUAL
    try:
        conn = await pool.acquire(timeout=WAIT_SEC)
        try:
            tx = conn.transaction()
            async with asyncio.timeout(WAIT_SEC):
                await tx.start()
                found = await _draw(conn, run_id, facts, pinned, now or datetime.now(timezone.utc))
            await asyncio.wait_for(tx.commit(), WAIT_SEC)
            drawn = found       # stored: from here on it holds, however slowly the connection goes back
        finally:
            await pool.release(conn, timeout=WAIT_SEC)      # also undoes what was not stored
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 -- a test must never cost Orion a run
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError from exc       # the run itself was stopped. asyncpg also raises this when its connection hangs
        # No run id and no draw here: Orion can read the logs.
        logger.warning("orion_self_test_draw_failed %s", type(exc).__name__)
    return drawn


async def _draw(conn: Any, run_id: str, facts: RunFacts, pinned: bool, now: datetime) -> Draw:
    why = reason(facts)
    await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
    had = await conn.fetchrow("SELECT d.lost, t.ended_at FROM orion_self_test_draw d JOIN orion_self_test t USING (test_id) "
                              "WHERE d.run_id = $1", run_id)
    if had is not None:
        return Draw(True, had["lost"]) if had["ended_at"] is None else USUAL
    if why:
        return USUAL
    test = await conn.fetchrow(OPEN_SQL, now)
    if test is None:
        return USUAL
    rows = await conn.fetch(BLOCK_SQL, test["test_id"], facts.kind)
    going_on = 0 < len(rows) < BLOCK
    block = rows[0]["block"] + (not going_on) if rows else 0
    so_far = [r["lost"] for r in rows] if going_on else []
    lost = next_loss(so_far, test["losses"])
    await conn.execute("INSERT INTO orion_self_test_draw (run_id, test_id, nth, drawn_at, kind, block, place, lost, pinned_left_out) "
                       "SELECT $1, $2, coalesce(max(nth) + 1, 0), $3, $4, $5, $6, $7, $8 FROM orion_self_test_draw WHERE test_id = $2",
                       run_id, test["test_id"], now, facts.kind, block, len(so_far), lost, pinned)
    if test["started_at"] is None:
        await conn.execute("UPDATE orion_self_test SET started_at = $2, ends_at = $3 WHERE test_id = $1",
                           test["test_id"], now, now + RUNS_FOR)
    return Draw(True, lost)


async def note_turn(pool: Any, run_id: str, turn_id: str) -> None:
    """Keep which turn wrote this run's output, so that its prompt can be found after the end. A retry replaces it.

    Every run that takes part gets the same one change. Any login can read how many rows of a table were changed, so a run skipped here
    would show its draw."""
    try:
        await pool.execute("UPDATE orion_self_test_draw SET turn_id = $2 WHERE run_id = $1", run_id, turn_id)
    except Exception as exc:  # noqa: BLE001 -- a count is never worth a run
        logger.warning("orion_self_test_turn_unknown %s", type(exc).__name__)


async def note_feed(pool: Any, run_id: str, feed: str) -> None:
    """What became of the feed in this run: left out by the draw, how many moments came, or why it failed. Orion can read it once the test has ended.

    Every run that takes part gets the same one change, as in `note_turn`."""
    try:
        await pool.execute("UPDATE orion_self_test_draw SET feed = $2 WHERE run_id = $1", run_id, feed[:300])
    except Exception as exc:  # noqa: BLE001 -- a note is never worth a run
        logger.warning("orion_self_test_feed_unnoted %s", type(exc).__name__)


async def tell_answer(pool: Any) -> str:
    """The test whose answer no finished run was told about yet. "": there is none. The answer itself is not read: it goes into no prompt."""
    return await pool.fetchval("SELECT test_id FROM orion_self_test WHERE answer IS NOT NULL AND told_run IS NULL ORDER BY ended_at LIMIT 1") or ""


async def note_told(pool: Any, test_id: str, run_id: str) -> None:
    """This run was told that there is an answer, and has finished. So no later run is told."""
    try:
        await pool.execute("UPDATE orion_self_test SET told_run = $2 WHERE test_id = $1 AND answer IS NOT NULL AND told_run IS NULL", test_id, run_id)
    except Exception as exc:  # noqa: BLE001 -- then a later run is told again
        logger.warning("orion_self_test_told_unknown %s", type(exc).__name__)


async def stop_test(pool: Any, test_id: str, *, by: str) -> bool:
    """Orion or Juniper stops a test. No reason is asked, and there is no answer. False: it had ended already."""
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        done = await conn.execute("UPDATE orion_self_test SET ended_at = now(), stopped_by = $2 WHERE test_id = $1 AND ended_at IS NULL",
                                  test_id, by)
    return done == "UPDATE 1"


async def _read_prompts(pool: Any, test_id: str) -> dict[str, dict]:
    """run id -> where its moments also stood. Not there: not known.

    A run without the feed has no moments of its own to look for. Its moments were held, and came up in the next feed: those that are older
    than the run are looked for in its prompt. If a run outside the test took them first, none are known."""
    out: dict[str, dict] = {}
    later: list = []        # the moments of the next feed in the test
    top = await pool.fetchval("SELECT max(nth) FROM orion_self_test_draw WHERE test_id = $1", test_id)
    while top is not None and top >= 0:
        for r in await pool.fetch(PROMPTS_SQL, test_id, top - READ_AT_ONCE, top):
            prompt = r["prompt"]
            if prompt:
                mine = [m for m in later if m.at <= r["drawn_at"]] if r["lost"] else moments(prompt)
                out[r["run_id"]] = {**await asyncio.to_thread(elsewhere, prompt, mine), "feed": int(any(x.startswith(FEED_HEADER) for x in prompt.splitlines()))}
            if not r["lost"]:
                later = moments(prompt) if prompt else []
        top -= READ_AT_ONCE
    return out


def _beside(rows: list[Any], reached: set[str], texts: dict[str, tuple[Optional[dict], Optional[bool]]]) -> dict[str, dict[str, int]]:
    """The counts for runs without the feed, and for usual runs. The run right after one without the feed is in neither."""
    out = {}
    for name in ("without", "usual"):
        mine = [r for i, r in enumerate(rows) if (r["lost"] if name == "without" else not r["lost"] and not (i and rows[i - 1]["lost"]))]
        out[name] = {"scored": sum(r["novelty"] is not None for r in mine), "reached_attention": sum(r["run_id"] in reached for r in mine),
                     "near_own_last_14_days": sum(bool(r["repeats"]) for r in mine),
                     "numbers_checked": sum(r["stated"] for r in mine), "numbers_held": sum(r["held"] for r in mine),
                     "self_inquiry_runs": sum(r["kind"] == "self_inquiry" for r in mine), "lived_answers": sum(r["lived"] for r in mine),
                     "open_runs": sum(r["kind"] == "investigate" for r in mine), "pinned_left_out": sum(r["pinned_left_out"] for r in mine),
                     "feed_failed": sum(bool(r["feed_failed"]) for r in mine)}
        found = [texts.get(r["run_id"], (None, None)) for r in mine]
        doors = [d for d, _ in found if d is not None]
        out[name] |= {"prompts_read": len(doors), "had_the_feed": sum(d["feed"] for d in doors), "moments_known": sum(d["moments"] > 0 for d in doors),
                      "moments_elsewhere": sum(d["elsewhere"] > 0 for d in doors), **{f"in_{d}": sum(x[d] > 0 for x in doors) for d in DOORS},
                      "outputs_read": sum(m is not None for _, m in found), "says_missing": sum(bool(m) for _, m in found)}
    return out


def _beside_words(beside: dict[str, dict[str, int]]) -> list[str]:
    a, b = beside["without"], beside["usual"]
    lines = [f"{what}: {a[part]} of {a[whole]} without the feed, {b[part]} of {b[whole]} usual."
             for what, part, whole in (("Findings new enough to compete for your attention", "reached_attention", "scored"),
                                       ("Findings nearest to your own writing of the 14 days before", "near_own_last_14_days", "scored"),
                                       ("Numbers you stated that held when they were checked", "numbers_held", "numbers_checked"),
                                       ("Self-inquiry runs that stored an answer to a lived question", "lived_answers", "self_inquiry_runs"),
                                       ("Open curiosity runs whose list would have shown a pinned question, and did not", "pinned_left_out", "open_runs"),
                                       ("Runs where a moment of the feed also stood somewhere else in the prompt, as far as code can find it",
                                        "moments_elsewhere", "moments_known"))]
    if a["had_the_feed"]:
        lines.append(f"{a['had_the_feed']} of {a['prompts_read']} runs that drew to go without the feed had it all the same. They count as they drew.")
    if b["prompts_read"] > b["moments_known"]:
        lines.append(f"In {b['prompts_read'] - b['moments_known']} of {b['prompts_read']} usual runs the feed was empty or could not be read.")
    if b["feed_failed"]:
        lines.append(f"In {b['feed_failed']} usual runs it was a failure. The reasons are listed run by run in dig self-test.")
    return ["These counts did not decide the answer.", *lines]


async def answer_test(pool: Any, test_id: str, reached: Reached, *, now: Optional[datetime] = None) -> Optional[dict]:
    """Work the answer out and store it, once. None: it is not time yet, or the test has ended."""
    now = now or datetime.now(timezone.utc)
    ends = await pool.fetchval("SELECT ends_at FROM orion_self_test WHERE test_id = $1 AND ended_at IS NULL", test_id)
    if ends is None or now < ends + SCORES_SETTLE:
        return None
    said: dict[str, Optional[bool]] = {}
    places: dict[str, dict] = {}
    try:
        for r in await pool.fetch(OUTPUTS_SQL, test_id):
            said[r["run_id"]] = None if r["output"] is None else says_missing(r["output"])
    except Exception as exc:  # noqa: BLE001 -- the next minute tries again
        logger.warning("orion_self_test_outputs_unread %s: %s", type(exc).__name__, str(exc)[:200])
        if now < ends + SCORES_SETTLE + KEEP_TRYING:
            return None
    try:
        places = await _read_prompts(pool, test_id)        # before the lock: it reads many long prompts
    except Exception as exc:  # noqa: BLE001 -- these counts decide nothing, so the answer comes without them and says 0 of 0
        logger.warning("orion_self_test_prompts_unread %s: %s", type(exc).__name__, str(exc)[:200])
    texts = {run_id: (places.get(run_id), said.get(run_id)) for run_id in {*said, *places}}
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", LOCK)
        test = await conn.fetchrow("SELECT losses, expects, size_sd, started_at, ends_at FROM orion_self_test WHERE test_id = $1 AND ended_at IS NULL", test_id)
        if test is None or test["ends_at"] is None or now < test["ends_at"] + SCORES_SETTLE:
            return None
        rows = await conn.fetch(ROWS_SQL, test_id)
        starts = [Start(r["nth"], r["kind"], r["block"], r["place"], r["lost"], r["novelty"], r["label"]) for r in rows]
        beside = _beside(rows, await reached(conn, test["started_at"], now), texts)
        noticed = Noticed(*(beside[name][what] for name in ("without", "usual") for what in ("says_missing", "outputs_read")), sum(r["lost"] for r in rows))
        got = await asyncio.to_thread(grade, starts, test["expects"], test["size_sd"], losses=test["losses"], noticed=noticed)
        answer = {**asdict(got), "beside": beside, "words": [*got.words(), *_beside_words(beside)]}
        await conn.execute("UPDATE orion_self_test SET answer = $2::jsonb, ended_at = $3 WHERE test_id = $1", test_id, json.dumps(answer), now)
        await conn.executemany("UPDATE orion_self_test_draw SET elsewhere = $2::jsonb, says_missing = $3 WHERE run_id = $1",
                               [(r["run_id"], None if d is None else json.dumps(d), m) for r in rows for d, m in [texts.get(r["run_id"], (None, None))]])
    return answer
