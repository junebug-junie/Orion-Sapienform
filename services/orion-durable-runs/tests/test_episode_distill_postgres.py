"""A split conversation resumed from a real Postgres checkpoint by a new graph (a restarted worker).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI does).
"""
from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from test_admission_runtime_postgres import DSN, with_database  # noqa: E402
from test_admitted_graph import CFG, World  # noqa: E402
from test_episode_distill_graph import LimitedDistiller, _regranting_release, graph, initial  # noqa: E402

pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")


def test_finished_parts_are_read_back_from_postgres_by_a_new_worker():
    async def scenario(pool, _saver, _store):
        world = World()
        world.grant()
        world.release = _regranting_release(world)
        first = LimitedDistiller(world, fits=4, fail_on=[([5, 6, 7, 8], TimeoutError())])
        await graph(world, AsyncPostgresSaver(pool), first).ainvoke(initial(), CFG)
        assert first.asked == [list(range(1, 9)), [1, 2, 3, 4], [5, 6, 7, 8]] and first.persisted == []

        world.now += timedelta(hours=1)
        second = LimitedDistiller(world, fits=4)  # nothing carried over in memory: a new distiller, saver and graph
        result = await graph(world, AsyncPostgresSaver(pool), second).ainvoke(Command(resume={}), CFG)
        assert result["status"] == "completed", result.get("last_error")
        assert second.loads == 0 and second.asked == [[5, 6, 7, 8]]
        assert len(second.persisted[0]["result"].memories) == 8

    asyncio.run(with_database(scenario))


def test_a_split_run_that_fails_says_what_was_lost_in_the_stored_row():
    """Through the real runtime and read back from the store: the detail Orion reads, not the function's return value."""
    from app.episode_distill_graph import request_from_closed_event
    from pool_fixture import InProcessPool
    from test_admission_runtime_postgres import runtime
    from test_episode_distill_graph import CLOSED, LONG_ROWS, SETTINGS
    from test_harness_smoke_postgres import drive_until_terminal
    from orion.memory.episode.distill import turns_from_rows, turns_to_state

    async def scenario(pool, saver, store):
        rt = runtime(pool, saver, store, gpu=await InProcessPool().boot())
        world = World()
        d = LimitedDistiller(world, fits=4, fail_on=[([5, 6, 7, 8], RuntimeError("gateway_error:boom"))] * 50)

        async def load(_brief):
            return {"turns": turns_to_state(turns_from_rows(LONG_ROWS)), "candidate_referents": []}

        async def call(prompt, *, gpu_lease, **kw):
            world.ref = gpu_lease.model_dump   # the pool's real hold
            return await d.call_llm(prompt, gpu_lease=gpu_lease, **kw)

        rt._load_episode, rt.runner._call_memory_distill_llm = load, call
        req = request_from_closed_event(CLOSED, settings=SETTINGS, now=rt.now())
        await rt.submit(req)
        row = await drive_until_terminal(rt, store, req.run_id, rounds=80)
        assert row["terminal"] == "failed"
        [failed] = [e for e in await store.history(req.run_id) if e["event"] == "run.failed"]
        detail = failed["detail"]
        assert "gateway_error:boom" in detail["error"]
        assert {k: detail.get(k) for k in ("parts", "parts_answered", "split_at", "turns_unanswered", "cut_answers")} == {
            "parts": 2, "parts_answered": 1, "split_at": ["t5"], "turns_unanswered": ["t5", "t6", "t7", "t8"], "cut_answers": 1}
        await rt.close()

    asyncio.run(with_database(scenario))
