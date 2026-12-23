"""The resume sweep reads checkpoints on its own saver, so a slow sweep never blocks a status read.

Live 2026-12-02: LangGraph's AsyncPostgresSaver takes one asyncio.Lock per saver for every call and `alist`
keeps it until the listing ends. The sweep's `alist(None)` over 84.5k checkpoints ran 3-5 min every 120 s, and
every `GET /runs/<id>` (`aget_state`) waited behind it: Hub's 15 s reads timed out (31 short outages in 3 h),
and a granted GPU hold was not heartbeated within its 90 s TTL and was taken back three times.

The sweep no longer lists every checkpoint (issue #5219), but its first pass still reads one per thread. The fake
saver below models that lock: `alist` holds it while it yields, `aget_tuple` holds it for its read.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402


class _LockedSaver(InMemorySaver):
    """InMemorySaver with the Postgres saver's one-lock-per-saver rule. `gate`: when set, `aget_tuple`
    keeps the lock until the gate opens -- a slow read."""

    def __init__(self, *, storage_from: "_LockedSaver | None" = None, gate: asyncio.Event | None = None):
        super().__init__()
        if storage_from is not None:   # a second saver over the same tables (the same pool, live)
            self.storage, self.writes, self.blobs = storage_from.storage, storage_from.writes, storage_from.blobs
        self.lock = asyncio.Lock()
        self.gate = gate
        self.listed = 0
        self.read = 0

    async def alist(self, config, **kwargs):
        async with self.lock:
            self.listed += 1
            async for item in super().alist(config, **kwargs):
                yield item

    async def aget_tuple(self, config):
        async with self.lock:
            self.read += 1
            if self.gate is not None:
                await self.gate.wait()
            return await super().aget_tuple(config)


def _runner(monkeypatch, saver, sweep_saver=None):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    monkeypatch.setenv("ORION_BUS_ENABLED", "false")
    import app.settings as settings_mod
    settings_mod._settings = None
    from app.runner import DurableRunner

    return DurableRunner(settings_mod.get_settings(), bus=None, checkpointer=saver, sweep_checkpointer=sweep_saver)


async def _seed(saver, thread_ids):
    from langgraph.checkpoint.base import empty_checkpoint

    for tid in thread_ids:
        cfg = {"configurable": {"thread_id": tid, "checkpoint_ns": ""}}
        await saver.aput(cfg, empty_checkpoint(), {"source": "input", "step": -1}, {})


def test_a_status_read_finishes_while_the_sweep_is_mid_read(monkeypatch) -> None:
    async def scenario():
        main = _LockedSaver()
        await _seed(main, ["run-a", "run-b"])
        gate = asyncio.Event()
        sweep = _LockedSaver(storage_from=main, gate=gate)
        runner = _runner(monkeypatch, main, sweep)
        listing = asyncio.create_task(runner.unfinished_threads())
        for _ in range(50):          # let the sweep take its lock and stop mid-read
            await asyncio.sleep(0)
        assert sweep.lock.locked() and not listing.done()
        # The status read Hub makes (aget_state -> aget_tuple on the shared saver) does not wait for the sweep.
        tup = await asyncio.wait_for(main.aget_tuple({"configurable": {"thread_id": "run-a"}}), timeout=1.0)
        assert tup is not None
        gate.set()
        await asyncio.wait_for(listing, timeout=5.0)
        return main, sweep

    main, sweep = asyncio.run(scenario())
    assert sweep.listed == 1 and main.listed == 0   # the listing ran on the sweep's saver only,
    assert sweep.read == 2                           # and so did its one read per thread


def test_on_one_shared_saver_the_same_read_waits_for_the_sweep(monkeypatch) -> None:
    """The live failure, reproduced: with no sweep saver the sweep holds the shared lock and the read
    cannot finish until it lets go. Keeps the test above honest (the fake lock really blocks)."""
    async def scenario():
        gate = asyncio.Event()
        main = _LockedSaver(gate=gate)
        await _seed(main, ["run-a", "run-b"])
        runner = _runner(monkeypatch, main)
        listing = asyncio.create_task(runner.unfinished_threads())
        for _ in range(50):
            await asyncio.sleep(0)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(main.aget_tuple({"configurable": {"thread_id": "run-a"}}), timeout=0.2)
        gate.set()
        await asyncio.wait_for(listing, timeout=5.0)

    asyncio.run(scenario())


def test_runs_unfinished_says_it_cannot_say_instead_of_waiting_or_answering_empty(monkeypatch) -> None:
    """Orion, PR #5757 r2 Q4: that read decides whether a restart is safe. A cold sweep that outlasts the limit, or a
    runner that never started, is a 503, never an empty list."""
    from fastapi import HTTPException

    import app.main as main_mod

    async def scenario():
        main = _LockedSaver()
        await _seed(main, ["run-a"])
        gate = asyncio.Event()
        runner = _runner(monkeypatch, main, _LockedSaver(storage_from=main, gate=gate))
        monkeypatch.setattr(main_mod, "runner", runner)
        monkeypatch.setattr(main_mod, "UNFINISHED_WAIT_SEC", 0.05)
        sweep = asyncio.create_task(runner.unfinished_threads())
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as err:
            await main_mod.unfinished()
        assert err.value.status_code == 503 and not sweep.done()      # the sweep itself goes on
        gate.set()
        await asyncio.wait_for(sweep, timeout=5.0)
        assert await main_mod.unfinished() == {"threads": []}
        monkeypatch.setattr(main_mod, "runner", None)
        with pytest.raises(HTTPException) as err:
            await main_mod.unfinished()
        assert err.value.status_code == 503

    asyncio.run(scenario())


def test_health_carries_this_process_boot() -> None:
    """Orion, PR #4268 r3 Q2: /health names the process boot, so Hub can log restart-or-not on each durable_back."""
    import app.main as main_mod

    boot = main_mod._BOOT
    assert len(boot["boot_id"]) == 12 and boot["started_at"].endswith("+00:00")


def test_health_shows_the_checkpoint_pool_counters(monkeypatch) -> None:
    import app.main as main_mod

    class _Pool:
        def get_stats(self):
            return {"pool_max": 8, "pool_size": 8, "pool_available": 0, "requests_waiting": 2,
                    "requests_wait_ms": 41000, "connections_ms": 5}

    monkeypatch.setattr(main_mod, "_checkpointer_cm", _Pool())
    assert main_mod._checkpoint_pool_stats() == {"pool_max": 8, "pool_size": 8, "pool_available": 0,
                                                 "requests_waiting": 2, "requests_wait_ms": 41000}
    monkeypatch.setattr(main_mod, "_checkpointer_cm", None)
    assert main_mod._checkpoint_pool_stats() is None


def test_main_builds_a_separate_saver_on_the_same_pool() -> None:
    pytest.importorskip("langgraph.checkpoint.postgres")
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg_pool import AsyncConnectionPool

    import app.main as main_mod

    async def build():
        pool = AsyncConnectionPool(conninfo="postgresql://unused/unused", open=False)
        saver = AsyncPostgresSaver(pool)
        return saver, main_mod._sweep_saver(saver)

    saver, sweep = asyncio.run(build())
    assert sweep is not saver and type(sweep) is type(saver)
    assert sweep.conn is saver.conn            # same pool, same tables
    assert sweep.lock is not saver.lock        # its own lock: the point of the change
    assert sweep.serde is saver.serde
    assert main_mod._sweep_saver(object()) is None   # a test double without a pool: the runner keeps one saver


def test_each_sweep_logs_its_own_window_of_pool_counters(monkeypatch, caplog) -> None:
    """Orion, PR #4268 r1 Q2: get_stats() counts since start, so its totals never read "calm right now". Each sweep
    logs the counters' GROWTH over its own window: queued/wait_ms deltas > 0 mean a call waited for a connection
    while the sweep ran (starvation); a slow read with both at 0 waited on something else."""
    import logging

    from app.runner import sweep_window

    snaps = iter([
        {"requests_num": 100, "requests_queued": 3, "requests_wait_ms": 900, "pool_size": 8, "pool_available": 6,
         "requests_waiting": 0},
        {"requests_num": 140, "requests_queued": 7, "requests_wait_ms": 41900, "pool_size": 8, "pool_available": 0,
         "requests_waiting": 2},
    ])

    async def scenario():
        main = _LockedSaver()
        await _seed(main, ["run-a"])
        runner = _runner(monkeypatch, main)
        runner._pool_stats = lambda: next(snaps)
        monkeypatch.setattr(runner._settings, "resume_sweep_sec", 0.01)
        stop = asyncio.Event()

        async def resume_then_stop():
            stop.set()
            return {"resumed": 0, "abandoned": 0, "active": 0}

        runner.resume_unfinished = resume_then_stop
        await asyncio.wait_for(runner.sweep_forever(stop), timeout=5.0)

    with caplog.at_level(logging.INFO, logger="orion-durable-runs.runner"):
        asyncio.run(scenario())
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("durable_run_sweep_window"))
    assert "'requests_queued_delta': 4" in line and "'requests_wait_ms_delta': 41000" in line
    assert "'requests_num_delta': 40" in line and "'requests_waiting': 2" in line and "'pool_available': 0" in line
    # No pool yet (or a counter read that failed): only the time, never a made-up zero.
    assert sweep_window(None, None, 2.04) == {"took_s": 2.0}
    assert sweep_window({"requests_wait_ms": 5}, None, 1.0) == {"took_s": 1.0}
    # psycopg_pool's counters are a Counter: the first wait of the process has no "before" key. It still shows.
    first = sweep_window({"requests_num": 5}, {"requests_num": 9, "requests_queued": 2, "requests_wait_ms": 340}, 1.0)
    assert first["requests_queued_delta"] == 2 and first["requests_wait_ms_delta"] == 340


def test_sweep_window_reports_start_state_and_queueing_between_sweeps() -> None:
    """Orion, PR #4268 r4 Q4: live, all 25 queue events fell OUTSIDE the sweep windows, and the line only showed end
    state. It now carries the pool's free connections at the window's start, and the queue growth since the last
    sweep ended."""
    from app.runner import sweep_window

    prev_end = {"requests_queued": 10, "requests_wait_ms": 500, "pool_available": 7}
    before = {"requests_num": 200, "requests_queued": 25, "requests_wait_ms": 1662, "pool_size": 8,
              "pool_available": 2, "requests_waiting": 1}
    after = {"requests_num": 260, "requests_queued": 25, "requests_wait_ms": 1662, "pool_size": 8,
             "pool_available": 7, "requests_waiting": 0}
    out = sweep_window(before, after, 60.0, prev_end)
    assert out["pool_available_start"] == 2 and out["requests_waiting_start"] == 1 and out["pool_available"] == 7
    assert out["requests_queued_between"] == 15 and out["requests_wait_ms_between"] == 1162
    assert out["requests_queued_delta"] == 0
    # The first sweep after start has no previous end: no between numbers, never a made-up zero.
    first = sweep_window(before, after, 60.0)
    assert "requests_queued_between" not in first and first["pool_available_start"] == 2
    # A rebuilt pool restarts its counters: no negative "between" number.
    rebuilt = sweep_window({"requests_queued": 1, "requests_wait_ms": 3}, after, 1.0, prev_end)
    assert "requests_queued_between" not in rebuilt and "requests_wait_ms_between" not in rebuilt
