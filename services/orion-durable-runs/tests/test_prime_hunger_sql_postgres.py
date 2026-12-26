"""Prime hunger's surprise SQL on REAL Postgres (Orion's review of #4086, questions 1, 6 and 8).

A string assertion on the SQL cannot catch the NULL-logic bug B0 already hit once (NOT (false OR NULL) is NULL, so a
KL row with no surprise_kind key fell out of the skipped count). These tests run HUNGER_SURPRISES_SQL and
HUNGER_SKIPPED_SQL through ExperienceStore.hunger_inputs on real rows, and read the act sources on a database that
lacks the surprise_kind column.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(SERVICE_ROOT / "evals")]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

EXPERIENCE_NOW = REPO_ROOT / "services/orion-sql-db/manual_migration_experience_now_v1.sql"
AS_OF = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
from orion.prime.hunger import SURPRISE_BAR_FLOOR as BAR  # noqa: E402 -- the bar hunger's SQL is given


def with_db(fn):
    from uuid import uuid4

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    import temporal_self_fixture_db as fdb

    async def go():
        schema = "hunger_sql_test_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    await fdb.create_schema(conn)
                    for stmt in fdb.statements(EXPERIENCE_NOW.read_text()):
                        await conn.execute(stmt, prepare=False)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def add_event(conn, event_id: str, kind: str, s: float, payload: dict, minutes_ago: int = 30) -> None:
    at = AS_OF - timedelta(minutes=minutes_ago)
    await conn.execute(
        "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, payload_json, surprise_nats)"
        " VALUES (%s, '2026-12-01', %s, %s, %s::jsonb, %s)", (event_id, at, kind, json.dumps(payload), s))


async def hunger(pool):
    from app.temporal_self_store import ExperienceStore

    return await ExperienceStore(pool).hunger_inputs(
        lo=AS_OF - timedelta(hours=24), as_of=AS_OF, own_kinds=["prime_thought"], bar=BAR,
        outcome_kinds=["prediction_surprise"], juniper_lo=AS_OF - timedelta(days=30))


def test_hunger_sql_picks_outcome_surprisals_over_the_bar_and_counts_what_it_skips():
    async def run(pool):
        async with pool.connection() as conn:
            # Orion's three rows: a KL act close with no surprise_kind key (skipped, counted, never picked) ...
            await add_event(conn, "action_outcome:kl", "action_outcome", 5.0,
                            {"dispatch_kind": "act:make", "target_id": "actions.journal"})
            # ... an outcome surprisal over the bar (picked) ...
            await add_event(conn, "action_outcome:hit", "action_outcome", 4.0,
                            {"dispatch_kind": "act:make", "target_id": "actions.journal", "signal_id": "artifact_produced",
                             "surprise_kind": "surprisal"})
            # ... and Prime's own thought act as a surprisal (never picked, counted as own thought).
            await add_event(conn, "action_outcome:thought", "action_outcome", 4.6,
                            {"dispatch_kind": "act:infer", "target_id": "prime", "surprise_kind": "surprisal"})
            # A choice in a pursuit, as surprising as they come: Orion's own work is not a need (counted as own pursuit).
            await add_event(conn, "action_outcome:pursuit", "action_outcome", 5.5,
                            {"dispatch_kind": "act:infer", "target_id": "orion.pursuit", "signal_id": "artifact_produced",
                             "surprise_kind": "surprisal"})
            await add_event(conn, "action_outcome:pursuit_turn", "action_outcome", 5.6,
                            {"dispatch_kind": "act:make", "target_id": "durable.pursuit", "signal_id": "artifact_produced",
                             "surprise_kind": "surprisal"})
            # An output_used act's use at the floor (Patch 1b): held out until Patch 3, counted as output_used.
            await add_event(conn, "action_outcome:used", "action_outcome", 4.6,
                            {"dispatch_kind": "act:look", "target_id": "hub.retro_watch", "signal_id": "output_used",
                             "surprise_kind": "surprisal"})
            # An act surprisal row that names no signal (Orion's review of #4263, round 3, question 4): held, fails closed.
            await add_event(conn, "action_outcome:nosignal", "action_outcome", 4.6,
                            {"dispatch_kind": "act:make", "target_id": "thought.painting", "surprise_kind": "surprisal"})
            # Edges: a forecast over the bar (a surprisal by its kind), one under it, a cited one, an explicit 'kl',
            # an own kind, and one outside the 24 h window.
            await add_event(conn, "prediction_surprise:1", "prediction_surprise", 3.0, {})
            await add_event(conn, "prediction_surprise:low", "prediction_surprise", 2.0, {})
            await add_event(conn, "prediction_surprise:cited", "prediction_surprise", 3.5, {})
            await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id)"
                               " VALUES ('u1', 'prediction_surprise:cited', 'prime', 'r', 's')")
            await add_event(conn, "reading_turn:kl", "reading_turn", 6.0, {"surprise_kind": "kl"})
            await add_event(conn, "prime_thought:1", "prime_thought", 9.0, {"surprise_kind": "surprisal"})
            await add_event(conn, "action_outcome:old", "action_outcome", 4.0, {"surprise_kind": "surprisal"},
                            minutes_ago=25 * 60)
        rows, skipped, msgs, last = await hunger(pool)
        assert [r["event_id"] for r in rows] == ["action_outcome:hit", "prediction_surprise:1"]
        # not_surprisal: the KL row with no key (the coalesce case) and the explicit 'kl' row; own_thought: one;
        # output_used: the held act use and the act row that names no signal.
        assert skipped == {"not_surprisal": 2, "own_thought": 1, "own_pursuit": 2, "output_used": 2, "sentinel": 0}
        assert msgs == [] and last is None

    with_db(run)


def test_hunger_the_relief_learner_and_the_report_count_the_same_surprises_and_the_same_use():
    """Orion's second review of PR #5924, question 1: one rule for all three (orion/prime/hunger.py), on rows of every sort. A cite that code
    expanded ends nothing; a cite by any organ does, Understanding's too."""
    import importlib.util

    from app.relief_store import SURPRISE_SQL
    from orion.prime.hunger import OUTCOME_SURPRISAL_KINDS

    spec = importlib.util.spec_from_file_location("holdback", REPO_ROOT / "scripts/analysis/prime_picture_holdback.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    act = {"dispatch_kind": "act:make", "target_id": "x", "signal_id": "artifact_produced", "surprise_kind": "surprisal"}

    async def run(pool):
        async with pool.connection() as conn:
            for name, kind, s, payload in [
                    ("nobody", "action_outcome", 4.0, act), ("understanding", "action_outcome", 4.1, act), ("prime", "prediction_surprise", 4.2, {}),
                    ("both", "prediction_surprise", 4.3, {}), ("then_dream", "prediction_surprise", 4.5, {}), ("arc", "prediction_surprise", 4.4, {}), ("dream", "prediction_surprise", BAR, {}),
                    ("no_kl", "action_outcome", 5.0, {**act, "surprise_kind": "kl"}), ("no_own", "action_outcome", 5.1, {**act, "dispatch_kind": "act:infer", "target_id": "prime"}),
                    ("no_used", "action_outcome", 5.2, {**act, "signal_id": "output_used"}), ("no_low", "prediction_surprise", 2.0, {}),
                    ("no_thought", "prime_thought", 5.3, {"surprise_kind": "surprisal"})]:
                await add_event(conn, name, kind, s, payload)
            for i, (event_id, organ, ref) in enumerate([
                    ("understanding", "understanding", "uv_1"), ("prime", "prime", "prime_thought:1"), ("both", "understanding", "uv_1"),
                    ("both", "prime", "prime_thought:2"), ("arc", "chat", "thought_decision:1|arc:a"), ("dream", "dream", "dream:1"),
                    ("then_dream", "understanding", "uv_1"), ("then_dream", "dream", "dream:2")]):
                await conn.execute("INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at) VALUES (%s, %s, %s, %s, 's', %s)",
                                   (f"u{i}", event_id, organ, ref, AS_OF + timedelta(minutes=i)))
            relief = await (await conn.execute(SURPRISE_SQL, {
                "lo": AS_OF - timedelta(hours=24), "hi": AS_OF, "bar": BAR, "own": ["prime_thought"], "sentinel_road": False,
                "registered": ["prediction_surprise", "action_outcome"], "outcome_kinds": sorted(OUTCOME_SURPRISAL_KINDS)})).fetchall()
            [said] = await (await conn.execute(report.hunger_sql(36500))).fetchall()
        rows, *_ = await hunger(pool)
        assert sorted(r["surprise_nats"] for r in rows) == sorted(r["surprise_nats"] for r in relief if r["first_used_at"] is None) == [4.0, 4.4]
        [day] = said["coalesce"]
        assert len(relief) == day["surprises"] == 7
        assert {k: day[k] for k in ("prime", "understanding", "only_understanding", "prime_never", "others", "unused")} == {
            "prime": 1, "understanding": 3, "only_understanding": 1, "prime_never": 2, "others": 1, "unused": 2}

    with_db(run)


def test_act_sources_read_surprise_kind_as_null_when_the_column_is_missing():
    """A database without manual_migration_act_surprise_kind_v1.sql: the act reads go on (surprise_kind read as
    NULL), so one missing column never stops the whole chronicle window."""
    from app.temporal_self_sources import SourceReader

    async def run(pool):
        at = AS_OF - timedelta(minutes=10)
        async with pool.connection() as conn:
            await conn.execute("ALTER TABLE substrate_action_outcomes DROP COLUMN IF EXISTS surprise_kind")
            # grammar_acts as it was before the migration (only the columns the reads use).
            # Drop the fixture copy first: fdb.create_schema now includes grammar_acts (issue #4514 stamp).
            await conn.execute("DROP TABLE IF EXISTS grammar_acts")
            await conn.execute(
                "CREATE TABLE grammar_acts (act_id varchar PRIMARY KEY, trace_id varchar, actor varchar NOT NULL,"
                " verb varchar NOT NULL, object_ref text, correlation_id varchar, opened_at timestamptz,"
                " outcome_value double precision, outcome_note text, surprise_nats double precision,"
                " closed_at timestamptz)")
            await conn.execute("CREATE TABLE IF NOT EXISTS world_pulse_read_seed (seed_id text PRIMARY KEY,"
                               " request_id uuid, title text NOT NULL DEFAULT '', created_at timestamptz DEFAULT now())")
            # One row for each grammar_acts-backed kind: a Prime thought, a reading, an intention closing.
            for act_id, actor, verb, ref in (("act_t", "prime", "infer", "prime_thought:1"),
                                             ("act_r", "hub.world_pulse_read", "look", "https://example.org/a"),
                                             ("act_i", "prime", "make", "intention:c1")):
                await conn.execute(
                    "INSERT INTO grammar_acts (act_id, trace_id, actor, verb, object_ref, opened_at, outcome_value,"
                    " outcome_note, surprise_nats, closed_at) VALUES (%s, 't', %s, %s, %s, %s, 1, 'done', 0.01, %s)",
                    (act_id, actor, verb, ref, at - timedelta(seconds=20), at))
            await conn.execute(
                "INSERT INTO substrate_action_outcomes (id, dispatch_id, dispatch_kind, target_id, observed_at,"
                " created_at, claim_upheld, surprise_nats) VALUES (1, 'act_1', 'act:make', 'actions.journal', %s, %s,"
                " true, 0.2)", (at, at))
        reader = SourceReader(pool, "America/Denver")
        _, events = await reader.read(AS_OF - timedelta(hours=1), AS_OF, ticks=False,
                                      kinds={"action_outcome", "prime_thought", "reading_turn", "intention_close"})
        # Every one of the four rewritten queries ran (a skipped query would leave its kind out) ...
        assert sorted(e.source_kind for e in events) == ["action_outcome", "intention_close", "prime_thought",
                                                         "reading_turn"]
        # ... and each read the missing column as NULL: no surprise_kind key in any payload.
        assert all("surprise_kind" not in e.payload for e in events)
        [e] = [e for e in events if e.source_kind == "action_outcome"]
        assert e.payload["surprise_nats"] == pytest.approx(0.2)
        # Once the column exists, the real value is read.
        async with pool.connection() as conn:
            await conn.execute("ALTER TABLE substrate_action_outcomes ADD COLUMN surprise_kind text")
            await conn.execute("UPDATE substrate_action_outcomes SET surprise_kind = 'surprisal'")
        _, events = await reader.read(AS_OF - timedelta(hours=1), AS_OF, ticks=False, kinds={"action_outcome"})
        assert events[0].payload["surprise_kind"] == "surprisal"

    with_db(run)


def test_a_stored_finding_bet_miss_is_read_by_hunger_and_a_weak_one_is_not():
    """PR #4603 item A.4 on real Postgres: a finding_bet event written through the chronicle's own INSERT (its
    surprise_nats column comes from the payload, stored_payload_surprise) is an outcome surprisal by its payload flag
    alone, with no change to OUTCOME_SURPRISAL_KINDS. A 95% miss is read; a 70% miss and a held bet are not."""
    from app.temporal_self_store import INSERT_EVENT_SQL, event_row
    from orion.curiosity.finding_bet import settle_row
    from orion.temporal_self import sources as S

    def event(run_id: str, p: float, value: float):
        bet = {"run_id": run_id, "placed_at": AS_OF - timedelta(days=3), "stated_p": p, "expected_op": ">",
               "expected_a": 0.4, "expected_b": None}
        graded = settle_row(bet, AS_OF - timedelta(minutes=30), value=value)
        return S.finding_bet({**graded, "run_id": run_id, "why": "named misses run high", "deadline": AS_OF,
                              "expected_text": "> 0.4"})

    async def run(pool):
        miss, weak, held = event("r95", 0.95, 0.2), event("r70", 0.7, 0.2), event("rhit", 0.95, 0.6)
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(INSERT_EVENT_SQL, [event_row(e) for e in (miss, weak, held)])
        rows, skipped, _, _ = await hunger(pool)
        assert [r["event_id"] for r in rows] == [miss.event_id]
        assert rows[0]["surprise_nats"] == pytest.approx(math.log(20))
        assert rows[0]["source_kind"] == "finding_bet"
        assert skipped == {"not_surprisal": 0, "own_thought": 0, "own_pursuit": 0, "output_used": 0, "sentinel": 0}

    with_db(run)


def test_one_miss_about_an_act_feeds_hunger_one_surprise_and_a_miss_about_nothing_else_feeds_its_own():
    """Expecting, part 5: a guess about an act settles as an expectation_result with no surprise, because the act's own close has
    it. The same for a forecast. A guess about anything else has no other row, so its own surprise is read. The rows go through the
    real adapter and the chronicle's own INSERT."""
    from app.temporal_self_store import INSERT_EVENT_SQL, ExperienceStore, event_row
    from orion.prime.hunger import OUTCOME_SURPRISAL_KINDS
    from orion.temporal_self import sources as S

    def guess(eid: str, nats: float, **kw):
        return S.expectation_result({**{
            "expectation_id": eid, "with_picture": True, "result": "did_not_happen", "stated": 0.95, "usual": 0.8, "usual_n": 28, "word": "more",
            "usual_kind": "daily", "weight": -1.0, "surprise_nats": nats, "family": "office_session", "act_id": None, "run_id": "r1",
            "item_text": "someone comes into the office", "claim_ids": ["c1"], "settled_at": AS_OF - timedelta(minutes=20),
            "opened_at": AS_OF - timedelta(hours=5), "deadline": AS_OF - timedelta(hours=1)}, **kw})

    async def run(pool):
        async with pool.connection() as conn:
            await add_event(conn, "action_outcome:a1", "action_outcome", 3.2,
                            {"dispatch_kind": "act:make", "target_id": "actions.journal", "signal_id": "juniper_replied",
                             "surprise_kind": "surprisal"})
            async with conn.cursor() as cur:
                await cur.executemany(INSERT_EVENT_SQL, [event_row(e) for e in (
                    guess("exp_a1", 3.0, act_id="a1"), guess("exp_f1", 3.0, usual_kind="forecast", family="forecast:finding"),
                    guess("exp_o1", 3.0), guess("exp_low", 1.2))])
        rows, skipped, _, _ = await ExperienceStore(pool).hunger_inputs(
            lo=AS_OF - timedelta(hours=24), as_of=AS_OF, own_kinds=["prime_thought"], bar=BAR,
            outcome_kinds=OUTCOME_SURPRISAL_KINDS, juniper_lo=AS_OF - timedelta(days=30))
        assert [r["event_id"] for r in rows] == ["action_outcome:a1", "expectation_result:exp_o1"]
        assert skipped == {"not_surprisal": 0, "own_thought": 0, "own_pursuit": 0, "output_used": 0, "sentinel": 0}

    with_db(run)


def test_the_sql_bar_is_the_floor_constant_not_one_lucky_float():
    """Orion's review of PR #4819, round 2, q1: pin the SQL bar to SURPRISE_BAR_FLOOR. A stored surprise 5e-11 nats
    under ln 10 (between the floor and the bar: another float path to a 90% miss) is read; 1e-9 under (a real chance
    just over 10%) is not. surprise_nats is double precision, so both survive the round trip."""
    from app.temporal_self_store import INSERT_EVENT_SQL, event_row
    from orion.curiosity.finding_bet import settle_row
    from orion.temporal_self import sources as S

    def event(run_id: str, nats: float):
        bet = {"run_id": run_id, "placed_at": AS_OF - timedelta(days=3), "stated_p": 0.9, "expected_op": ">",
               "expected_a": 0.4, "expected_b": None}
        graded = settle_row(bet, AS_OF - timedelta(minutes=30), value=0.2)
        e = S.finding_bet({**graded, "run_id": run_id, "why": "w", "deadline": AS_OF, "expected_text": "> 0.4"})
        return e.model_copy(update={"payload": {**e.payload, "surprise_nats": nats}})

    async def run(pool):
        inside, outside = event("rin", math.log(10) - 5e-11), event("rout", math.log(10) - 1e-9)
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(INSERT_EVENT_SQL, [event_row(e) for e in (inside, outside)])
        rows, _, _, _ = await hunger(pool)
        assert [r["event_id"] for r in rows] == [inside.event_id]
        assert rows[0]["surprise_nats"] == math.log(10) - 5e-11

    with_db(run)


def test_a_ninety_percent_miss_survives_the_real_column_end_to_end():
    """Review of this PR: prediction_turn_self_bet.stated_p is real, so 0.9 is stored as 0.89999998. The whole live
    chain on Postgres: Hub's clause row + orion-prediction's graded row -> the chronicle's finding_bet query ->
    S.finding_bet -> INSERT_EVENT_SQL -> hunger_inputs. A 90% miss must be read. Measured: psycopg reads a real
    column through its shortest text form (0.9), so this chain passes even without the reader's round(p, 6); that
    guard (pinned by orion/prime/tests/test_finding_bet_wakes_prime.py) covers a binary or float8-cast read."""
    from app.temporal_self_sources import SourceReader
    from app.temporal_self_store import INSERT_EVENT_SQL, event_row
    from orion.curiosity.finding_bet import settle_row

    import temporal_self_fixture_db as fdb

    async def run(pool):
        placed_at, settled = AS_OF - timedelta(days=3), AS_OF - timedelta(minutes=30)
        bet = {"run_id": "r90", "placed_at": placed_at, "stated_p": 0.9, "expected_op": ">", "expected_a": 0.4,
               "expected_b": None}
        graded = settle_row(bet, settled, value=0.2)
        async with pool.connection() as conn:
            for name in ("prediction_turn_self_bet", "prediction_turn_self_bet_reference",
                         "prediction_turn_self_bet_finding_idx", "curiosity_finding_bet"):
                sql = (REPO_ROOT / f"services/orion-sql-db/manual_migration_{name}_v1.sql").read_text()
                for stmt in fdb.statements(sql):
                    await conn.execute(stmt, prepare=False)
            await conn.execute(
                "INSERT INTO curiosity_finding_bet (run_id, line, placed_at, status, observable, expected_op,"
                " expected_a, deadline, stated_p, why) VALUES ('r90', 'bet: ...', %s, 'placed', 'SELECT 1', '>', 0.4,"
                " %s, 0.9, 'named misses run high')", (placed_at, AS_OF))
            graded = {**graded, "stated_p": 0.5}   # which column is read: the clause's float8, not the real
            cols = list(graded)
            await conn.execute(f"INSERT INTO prediction_turn_self_bet ({', '.join(cols)})"
                               f" VALUES ({', '.join(['%s'] * len(cols))})", [graded[c] for c in cols])
            stored = await (await conn.execute("SELECT stated_p::float8 AS p FROM prediction_turn_self_bet")).fetchone()
            assert stored["p"] != 0.9   # the 4-byte column holds 0.89999998; only its shortest text form reads 0.9
        _, events = await SourceReader(pool, "America/Denver").read(
            AS_OF - timedelta(hours=1), AS_OF, ticks=False, kinds={"finding_bet"})
        [e] = events
        assert e.payload["stated_p"] == 0.9 and "stated_p_clamped" not in e.payload   # b.clamped read, '{}'
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(INSERT_EVENT_SQL, [event_row(e)])
        rows, _, _, _ = await hunger(pool)
        assert [r["event_id"] for r in rows] == [e.event_id]
        assert rows[0]["surprise_nats"] >= BAR

    with_db(run)
