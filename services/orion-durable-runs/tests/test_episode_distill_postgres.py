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
