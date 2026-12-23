"""The resume sweep reads one checkpoint per thread, and only for threads that moved since the last sweep.

Live 2026-12-22 (issue #5219): the sweep listed every checkpoint of every thread (125k rows, with blobs and
writes) and decoded them on the event loop. The whole service froze for ~19 s about every 4 minutes.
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
        await asyncio.sleep(0)   # a real read gives way here, so two sweeps at once would both get this far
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
    assert first[0][2] is not None             # the checkpoint's own time: the age rule needs it
    assert sorted(reads) == ["run-done", "run-stuck"]      # one read per thread, not one per checkpoint

    reads.clear()
    assert await runner.unfinished_threads() == first      # still reported from what is remembered
    assert reads == []                                     # and nothing that stood still is read again
    seen = {k: v for k, v in runner._sweep_stats.items() if k != "list_ms"}
    assert seen == {"threads": 2, "moved": 0, "finished_cached": 1, "not_ours": 0, "unfinished": 1}

    counts = await runner.resume_unfinished()
    await asyncio.gather(*runner._active.values(), return_exceptions=True)
    assert runner.last_sweep["unfinished"] == 1 and runner.last_sweep["list_ms"] >= 0
    assert counts["resumed"] == 1 and world.calls.count("turn:1") == 2   # one turn per run, none re-issued
    reads.clear()
    assert await runner.unfinished_threads() == []         # it moved to its end, and the sweep saw that
    assert reads == ["run-stuck"]


def test_a_sweep_reads_each_thread_once_and_again_only_when_it_moves(monkeypatch) -> None:
    async def scenario():
        main, sweep = InMemorySaver(), InMemorySaver()
        sweep.storage, sweep.writes, sweep.blobs = main.storage, main.writes, main.blobs
        world = _World(fail_journal_once=True)
        runner = _runner(monkeypatch, main, world, sweep)
        await _check_sweeps(runner, _count_reads(sweep), world)
        await main.adelete_thread("run-done")              # pruned: forgotten, not kept forever
        await runner.unfinished_threads()
        assert set(runner._sweep_heads) == {"run-stuck"}

    asyncio.run(scenario())


def test_finished_belongs_to_the_checkpoint_not_the_thread(monkeypatch) -> None:
    """A sweep that lists just before a run ends marks the OLD checkpoint finished. A thread that later gets a next
    node again must still be found: "finished" remembered per thread would skip it forever."""
    async def scenario():
        saver, world = InMemorySaver(), _World(fail_journal_once=True)
        runner = _runner(monkeypatch, saver, world)
        await _run(runner, "run-stuck")
        stale = await runner._newest_checkpoints()
        assert len(await runner.unfinished_threads()) == 1
        await runner.resume_unfinished()
        await asyncio.gather(*runner._active.values(), return_exceptions=True)

        async def listed_before_it_ended():
            return stale

        with monkeypatch.context() as m:
            m.setattr(runner, "_newest_checkpoints", listed_before_it_ended)
            assert await runner.unfinished_threads() == []
        assert runner._sweep_heads["run-stuck"].finished

        spec = runner._spec_for("curiosity.investigate")
        await spec.graph.aupdate_state(runner._config("run-stuck"), {"status": "running"}, as_node=spec.nodes[-2])
        reads = _count_reads(saver)
        a, b = await asyncio.gather(runner.unfinished_threads(), runner.unfinished_threads())
        assert a == b and [t for t, *_ in a] == ["run-stuck"]
        # Two callers at once: one checkpoint read for the move, then one aget_state each.
        assert len(reads) == 3

    asyncio.run(scenario())


def test_late_writes_on_a_finished_checkpoint_do_not_bring_it_back(monkeypatch) -> None:
    """Orion, PR #5757 r2 Q1: `aput_writes` adds to an id that already exists, so the sweep never re-reads it. That is
    safe because such a write cannot give the thread a next node: a fresh read of the graph says the same."""
    async def scenario():
        saver, world = InMemorySaver(), _World()
        runner = _runner(monkeypatch, saver, world)
        await _run(runner, "run-done")
        assert await runner.unfinished_threads() == []
        (ns, checkpoint_id), = (await runner._newest_checkpoints()).values()
        cfg = {"configurable": {"thread_id": "run-done", "checkpoint_ns": ns, "checkpoint_id": checkpoint_id}}
        spec = runner._spec_for("curiosity.investigate")
        # A late worker's node writes, and writes under LangGraph's own "no task" id (what a Command leaves).
        for task_id in ("late-worker", "00000000-0000-0000-0000-000000000000"):
            await saver.aput_writes(cfg, [("status", "running"), (f"branch:to:{spec.nodes[0]}", None)], task_id)
        assert (await runner._newest_checkpoints())["run-done"][1] == checkpoint_id
        assert len((await saver.aget_tuple(cfg)).pending_writes) >= 4
        assert (await spec.graph.aget_state(runner._config("run-done"))).next == ()     # nothing remembered here
        assert await runner.unfinished_threads() == []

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
                sweep = main_mod._sweep_saver(main)

                def listed(*_a, **_k):
                    raise AssertionError("the sweep listed every checkpoint of every thread")

                sweep.alist = main.alist = listed
                world = _World(fail_journal_once=True)
                runner = _runner(monkeypatch, main, world, sweep)
                await _check_sweeps(runner, _count_reads(sweep), world)
                async with pool.connection() as conn:
                    n = (await (await conn.execute("SELECT count(*) AS n FROM checkpoints")).fetchone())["n"]
                assert n > 4                               # each thread really had a history to skip
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')

    asyncio.run(scenario())
