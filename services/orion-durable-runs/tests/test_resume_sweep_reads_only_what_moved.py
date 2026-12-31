"""The resume sweep opens unfinished run ids from the short list. It does not list checkpoint threads.

Issue #5219 stopped listing every checkpoint of every thread. Issue #5903 stopped listing threads at all:
after a restart the old walk opened every saved head before the port opened.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT), str(TESTS)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from test_curiosity_graph_resume import _World, _request, _swap_fake_graph  # noqa: E402

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
OPEN_RUNS_SQL = REPO_ROOT / "services/orion-sql-db/manual_migration_durable_runner_open_runs_v1.sql"


def _runner(monkeypatch, saver, world, sweep_saver=None):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    monkeypatch.setenv("ORION_BUS_ENABLED", "false")
    import app.settings as settings_mod
    settings_mod._settings = None
    from app.runner import DurableRunner

    runner = DurableRunner(settings_mod.get_settings(), bus=None, checkpointer=saver, sweep_checkpointer=sweep_saver)
    _swap_fake_graph(runner, world.deps(), saver)
    return runner


def _count_reads(saver) -> list[str]:
    reads: list[str] = []
    real = saver.aget_tuple

    async def counted(config):
        reads.append(config["configurable"]["thread_id"])
        await asyncio.sleep(0)
        return await real(config)

    saver.aget_tuple = counted
    return reads


async def _run(runner, run_id) -> None:
    await runner.start_run(_request(run_id))
    await asyncio.gather(*runner._active.values(), return_exceptions=True)


async def _check_sweeps(runner, reads, world) -> None:
    await _run(runner, "run-stuck")            # its journal fails once: unfinished at that node
    await _run(runner, "run-done")
    reads.clear()
    first = await runner.unfinished_threads()
    assert [(t, n, w) for t, n, _ts, w in first] == [("run-stuck", "journal", "curiosity.investigate")]
    assert first[0][2] is not None             # started_at: the age rule needs a time
    opened = set(reads)
    assert "run-stuck" in opened
    assert "run-done" not in opened            # finished: off the list, checkpoint not opened

    reads.clear()
    assert await runner.unfinished_threads() == first
    counts = await runner.resume_unfinished()
    await asyncio.gather(*runner._active.values(), return_exceptions=True)
    assert runner.last_sweep["unfinished"] == 1 and runner.last_sweep["list_ms"] >= 0
    assert counts["resumed"] == 1 and world.calls.count("turn:1") == 2
    reads.clear()
    assert await runner.unfinished_threads() == []
    assert "run-done" not in set(reads)


def test_a_sweep_reads_each_thread_once_and_again_only_when_it_moves(monkeypatch) -> None:
    async def scenario():
        main, sweep = InMemorySaver(), InMemorySaver()
        sweep.storage, sweep.writes, sweep.blobs = main.storage, main.writes, main.blobs
        world = _World(fail_journal_once=True)
        runner = _runner(monkeypatch, main, world, sweep)
        await _check_sweeps(runner, _count_reads(main), world)
        await main.adelete_thread("run-done")
        assert await runner.unfinished_threads() == []
        assert [row["run_id"] for row in await runner._open_runs.list_unfinished()] == []

    asyncio.run(scenario())


def test_finished_belongs_to_the_checkpoint_not_the_thread(monkeypatch) -> None:
    """A finished row leaves the list. A later start_run of a new id is a new row, not a remembered head."""
    async def scenario():
        saver, world = InMemorySaver(), _World(fail_journal_once=True)
        runner = _runner(monkeypatch, saver, world)
        await _run(runner, "run-stuck")
        assert len(await runner.unfinished_threads()) == 1
        await runner.resume_unfinished()
        await asyncio.gather(*runner._active.values(), return_exceptions=True)
        assert await runner.unfinished_threads() == []
        assert await runner._open_runs.list_unfinished() == []

        world.fail_journal_once = True
        await _run(runner, "run-again")
        a, b = await asyncio.gather(runner.unfinished_threads(), runner.unfinished_threads())
        assert a == b and [t for t, *_ in a] == ["run-again"]

    asyncio.run(scenario())


def test_late_writes_on_a_finished_checkpoint_do_not_bring_it_back(monkeypatch) -> None:
    """A finished run is off the list. Late writes on its checkpoint do not put it back."""
    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await _run(runner, "run-done")
        assert await runner.unfinished_threads() == []
        tup = await saver.aget_tuple({"configurable": {"thread_id": "run-done"}})
        cfg = {"configurable": {"thread_id": "run-done", "checkpoint_ns": "",
                                "checkpoint_id": tup.checkpoint["id"]}}
        spec = runner._spec_for("curiosity.investigate")
        for task_id in ("late-worker", "00000000-0000-0000-0000-000000000000"):
            await saver.aput_writes(cfg, [("status", "running"), (f"branch:to:{spec.nodes[0]}", None)], task_id)
        reads = _count_reads(saver)
        assert await runner.unfinished_threads() == []
        assert "run-done" not in set(reads)

    asyncio.run(scenario())


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_on_postgres_the_sweep_never_lists_every_checkpoint(monkeypatch) -> None:
    pytest.importorskip("langgraph.checkpoint.postgres")
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    import app.main as main_mod

    async def scenario():
        schema = "sweep_test_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=4, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                main = AsyncPostgresSaver(pool)
                await main.setup()
                async with pool.connection() as conn:
                    await conn.execute(OPEN_RUNS_SQL.read_text(), prepare=False)
                sweep = main_mod._sweep_saver(main)

                def listed(*_a, **_k):
                    raise AssertionError("the sweep listed every checkpoint of every thread")

                sweep.alist = main.alist = listed
                world = _World(fail_journal_once=True)
                runner = _runner(monkeypatch, main, world, sweep)
                await runner._open_runs.ensure_ready()
                await _check_sweeps(runner, _count_reads(main), world)
                async with pool.connection() as conn:
                    n = (await (await conn.execute("SELECT count(*) AS n FROM checkpoints")).fetchone())["n"]
                assert n > 4
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')

    asyncio.run(scenario())
