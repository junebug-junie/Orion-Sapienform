"""The two read-only queries that judge Feeling Patch 2 (PR #5976), on a throwaway Postgres (ORION_ADMISSION_TEST_DSN)."""
from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from psycopg.types.json import Jsonb

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, with_database
from understanding_world import MINUTE, ROOT, add_event, make_tables, now_utc, rows

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
REACH = (ROOT / "scripts/analysis/feeling_attention_reach.sql").read_text()
COMPARE = (ROOT / "scripts/analysis/feeling_understanding_compare.sql").read_text()
FEELING = "node:substrate.feeling"


async def execute(pool, sql, params=()):
    async with pool.connection() as conn:
        await conn.execute(sql, params or None, prepare=False)


def test_reach_names_a_transition_nobody_ever_read_and_counts_wins_over_contests_met():
    async def scenario(pool, saver, store):
        now = now_utc()
        await make_tables(pool)
        for name in ("node_signal_history", "attention_broadcast_log"):
            await execute(pool, (ROOT / f"services/orion-sql-db/manual_migration_{name}_v1.sql").read_text())

        async def reading(at, value):
            await execute(pool, "INSERT INTO substrate_node_signal_history (node_id, observed_at, value, kind) VALUES (%s, %s, %s, 'alarm')",
                          (FEELING, at, value))

        async def contest(name, at, winner, *eligible, chosen=...):
            world = {"winner": winner, "candidates": [{"source_id": s, "eligible": True} for s in eligible]
                     + [{"source_id": "world:play", "eligible": False}]}
            await execute(pool, "INSERT INTO substrate_attention_broadcast_log (log_id, generated_at, projection_json) VALUES (%s, %s, %s)",
                          (name, at, Jsonb({"frame": {"debug": {"world_first": world}},
                                             "attended_node_ids": [c for c in [winner if chosen is ... else chosen] if c]})))

        [none] = await rows(pool, REACH)
        assert (none["kind"], none["transitions"]) == ("all", 0)  # the node never wrote
        start = now - timedelta(hours=10)
        for i in range(210):  # warm after 200 minutes
            await reading(start + i * MINUTE, 0.0)
        warm = start + timedelta(hours=5)
        for name, kind, at in (("before", "onset", start - MINUTE), ("warming", "onset", start + 60 * MINUTE), ("lost", "onset", warm),
                               ("empty", "recovered", warm + 40 * MINUTE), ("took", "recovered", warm + 80 * MINUTE),
                               ("between", "recovered", warm + 120 * MINUTE)):
            await add_event(pool, f"feeling_transition:{name}", "feeling_transition", at=at, payload_json={"kind": kind})
        for at in (40, 80, 120):
            await reading(warm + (at + 0.5) * MINUTE, 1.0)
        await contest("c1", warm + 42 * MINUTE, FEELING, FEELING)
        await contest("c2", warm + 82 * MINUTE, FEELING, FEELING, "world:chat")
        await contest("c2b", warm + 83 * MINUTE, FEELING, FEELING, "world:chat", chosen="world:chat")  # first in the ranking, not chosen
        await contest("c3", warm + 84 * MINUTE, "world:chat", "world:chat", FEELING)
        await contest("c4", warm + 126 * MINUTE, None)  # 5.5 min after the 1.0: the contests were too far apart
        await contest("c5", warm + 121 * MINUTE, FEELING, FEELING, chosen=None)  # first in the ranking, and nothing was chosen
        await contest("c6", warm + 43 * MINUTE, "world:chat", "world:chat")  # feeling did not stand in it
        got = {r["kind"]: r for r in await rows(pool, REACH)}

        def said(kind, *names):
            return tuple(got[kind][n] for n in names)

        misses = ("transitions", "pulsed", "missed_warming", "missed_other")
        assert said("onset", *misses) == (2, 0, 1, 1)
        assert said("recovered", *misses, "met_a_contest", "ranked_first", "won", "won_over_another") == (3, 3, 0, 0, 3, 3, 2, 1)
        assert said("all", *misses, "missed_unknown", "met_a_contest", "won") == (5, 3, 1, 1, 0, 3, 2)
        assert said("all", "contests", "contests_with_a_choice") == (7, 5) and float(got["all"]["contests_an_hour"]) == 0.7

        # A week later the first readings are deleted, so an early miss with few readings before it can not be called warming.
        await reading(now - timedelta(days=6, hours=20), 0.0)
        await add_event(pool, "feeling_transition:early", "feeling_transition", at=now - timedelta(days=6, hours=19), payload_json={"kind": "escalation"})
        [early] = [r for r in await rows(pool, REACH) if r["kind"] == "escalation"]
        assert (early["missed_warming"], early["missed_other"], early["missed_unknown"]) == (0, 0, 1)
    asyncio.run(with_database(scenario))


def test_compare_counts_a_transition_once_and_only_new_graded_claims():
    async def scenario(pool, saver, store):
        now = now_utc()
        await make_tables(pool)
        await execute(pool, "CREATE TABLE IF NOT EXISTS substrate_durable_run_state (workflow text, generated_at timestamptz, detail json)")  # json, as live

        async def ended(name, minute, arm, ids, claims=(), *, seated=0, thrown_out=False, on=True):
            """``claims``: (verdict or None, cites a transition, carried)."""
            at = now + minute * MINUTE
            miss = not claims
            detail = {"miss_id" if miss else "version_id": name}
            if on:
                detail["feeling_transitions"] = {"arm": arm, "in_window": len(ids), "event_ids": ids, "seated": seated}
            await execute(pool, "INSERT INTO substrate_durable_run_state (workflow, generated_at, detail) VALUES ('mind.understanding', %s, %s)",
                          (at, Jsonb(detail)))
            if miss:
                await execute(pool, "INSERT INTO understanding_miss (miss_id, created_at, trigger_kind, trigger_ref, outcome) VALUES (%s, %s, 'chat_turn', 't', 'nothing_changed')", (name, at))
                return
            await execute(pool, "INSERT INTO understanding_version (version_id, created_at, trigger_kind, trigger_ref, model_id, route, elapsed_ms)"
                          " VALUES (%s, %s, 'chat_turn', 't', 'm', 'r', 1)", (name, at))
            verdicts = {}
            for i, (verdict, cites, carried) in enumerate(claims):
                claim = f"{name}-{i}"
                await execute(pool, "INSERT INTO understanding_claim (claim_id, version_id, claim_text, citations_json, carried_from_claim_id, created_at)"
                              " VALUES (%s, %s, 'x', %s, %s, %s)",
                              (claim, name, Jsonb([{"event_id": "e", "source_kind": "feeling_transition" if cites else "chat_turn"}]), "old" if carried else None, at))
                if verdict:
                    verdicts[claim] = {"verdict": verdict}
            await execute(pool, "INSERT INTO understanding_version_grade (grade_event_id, version_id, grade_status, producer_model_id, grade_summary, thrown_out, recorded_at)"
                          " VALUES (%s, %s, 'graded', 'm', %s, %s, %s)", ("g" + name, name, Jsonb({"claims": verdicts}), thrown_out, at))

        ok, bad = ("supported", False, False), ("not_supported", False, False)
        await ended("a", 1, "held_back", ["f1"])  # a miss: f1 is spent here
        await ended("b", 2, "shown", ["f1"], [ok, ok, ok])  # had only f1, so it does not count
        await ended("c", 3, "shown", ["f1", "f2"], [("supported", True, False), bad, ("supported", True, True), (None, False, False)], seated=1)
        await ended("d", 4, "held_back", ["f3"], [ok, ("restatement", False, False)])
        await ended("e", 5, "shown", ["f4"], [ok])  # shown, and the transition got no seat: it stays
        await ended("f", 6, "held_back", [], [bad, bad])  # nothing to hold back
        await ended("g", 7, "shown", ["f5"], [ok], thrown_out=True)
        await ended("h", 8, None, [], [bad], on=False)
        got = {r["arm"]: r for r in await rows(pool, COMPARE)}
        keys = ("runs", "enough", "runs_with_no_seat", "runs_ungraded", "new_claims", "graded", "supported", "graded_other", "citing", "citing_graded",
                "citing_supported")
        assert tuple(got["shown"][k] for k in keys) == (3, False, 2, 1, 5, 3, 2, 1, 1, 1, 1)  # g was thrown out
        assert tuple(got["held_back"][k] for k in keys) == (2, False, 2, 0, 2, 2, 1, 1, 0, 0, 0)
        assert float(got["shown"]["supported_share"]) == 0.667 and float(got["held_back"]["supported_share"]) == 0.5

        assert got["shown"]["runs_unrecorded"] == got["held_back"]["runs_unrecorded"] == 1  # h

        for i in range(35):  # the first 30 of a half and no more, so asking again gives the same answer
            await ended(f"z{i:02}", 10 + i, "held_back", [f"z{i}"], [bad])
        [held] = [r for r in await rows(pool, COMPARE) if r["arm"] == "held_back"]
        assert held["runs"] == 30 and held["enough"] and held["graded_other"] == 29
    asyncio.run(with_database(scenario))


def test_a_feeling_win_reads_the_change_it_names_not_a_newer_one():
    async def scenario(pool, saver, store):
        from app import attention_win_evidence as ev

        now = now_utc()
        await make_tables(pool)
        await add_event(pool, "feeling_transition:tx1", "feeling_transition", at=now - 40 * MINUTE, label="the one that won")
        await add_event(pool, "feeling_transition:tx2", "feeling_transition", at=now - MINUTE, label="a small one, never offered")
        async with pool.connection() as conn:
            assert (await ev.find(conn, FEELING, now, "tx1")).text == "the one that won"
            assert await ev.find(conn, FEELING, now) is None and await ev.find(conn, FEELING, now, "gone") is None

    asyncio.run(with_database(scenario))
