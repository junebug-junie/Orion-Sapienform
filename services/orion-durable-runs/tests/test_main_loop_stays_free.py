"""The main loop keeps ticking while the self-monitor and the relief learner work (issue #5219), and a stall is logged."""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
import time
from pathlib import Path

import pytest

from app import loop_stall
from app import relief_store as rs


async def _longest_pause(work) -> tuple[float, object]:
    """Run ``work`` beside a ticking loop: (longest pause between ticks, its result)."""
    worst = 0.0
    done = asyncio.Event()

    async def tick():
        nonlocal worst
        while not done.is_set():
            at = time.monotonic()
            await asyncio.sleep(0.01)
            worst = max(worst, time.monotonic() - at - 0.01)

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0.05)
    try:
        result = await work
        await asyncio.sleep(0.05)
    finally:
        done.set()
        await ticker
    return worst, result


@pytest.mark.asyncio
async def test_the_self_monitor_fold_leaves_the_loop_free(monkeypatch):
    async def read_sources(_pool, _now, _days):
        return {"rows": 1}

    def build_state(results, *, now, window_days):
        time.sleep(1.0)
        return ("state", results, now)

    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")   # read once, when app.main is imported
    from app import main as main_mod

    monkeypatch.setattr("app.self_monitor_store.read_sources", read_sources)
    monkeypatch.setattr("orion.self_monitor.collect.build_state", build_state)
    collect = main_mod._build_self_monitor()["collect_self_monitor"]
    pause, state = await _longest_pause(collect("now"))
    assert state == ("state", {"rows": 1}, "now")
    assert pause < 0.5


@pytest.mark.asyncio
async def test_a_backlog_waiting_for_a_body_map_leaves_the_shared_threads_free():
    """33 briefs were written in one minute on 2026-12-09; the shared pool has 32 threads."""
    from app.body_map_pool import for_brief, for_hub

    ready = threading.Event()
    waiting = [asyncio.create_task(for_brief(ready.wait, 20)) for _ in range(40)]
    await asyncio.sleep(0.05)
    try:
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "ran"), timeout=5) == "ran"
        assert await asyncio.wait_for(for_hub(lambda: "map"), timeout=5) == "map"   # nor hold up Hub's round
    finally:
        ready.set()
    assert await asyncio.gather(*waiting) == [True] * 40


def test_both_map_callers_use_their_own_threads():
    """The route and the brief writer: neither may go back to the shared pool."""
    import inspect

    from app import pr_review_brief_graph

    assert "for_brief(deps.map_paths" in inspect.getsource(pr_review_brief_graph)
    main_text = (Path(loop_stall.__file__).parent / "main.py").read_text(encoding="utf-8")
    assert "for_hub(\n        preview_pr" in main_text


class _Cursor:
    """psycopg's shape: the rows are local after execute(), and each one costs time to decode."""

    COST_SEC = 0.0005

    def __init__(self, n: int):
        self._left = [{"i": i} for i in range(n)]

    async def fetchmany(self, size: int) -> list[dict]:
        out, self._left = self._left[:size], self._left[size:]
        time.sleep(self.COST_SEC * len(out))
        return out

    async def fetchall(self) -> list[dict]:
        return await self.fetchmany(len(self._left))


class _Conn:
    def __init__(self, n: int):
        self._n = n

    async def execute(self, _sql, _args):
        return _Cursor(self._n)


@pytest.mark.asyncio
async def test_the_relief_read_leaves_the_loop_free():
    pause, rows = await _longest_pause(rs._rows(_Conn(2000), "SELECT", {}))
    assert [r["i"] for r in rows] == list(range(2000))
    assert pause < 0.5   # all at once is 1.0 s


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [0, 1, 199, 200, 201, 400])
async def test_the_relief_read_returns_every_row_in_order(n):
    assert await rs._rows(_Conn(n), "SELECT", {}) == [{"i": i} for i in range(n)]


async def _watched(hold, caplog) -> list[str]:
    watch = loop_stall.LoopStallWatch(tick_sec=0.02, held_sec=0.2)
    task = asyncio.create_task(watch.run_forever())
    with caplog.at_level(logging.WARNING, logger="orion-durable-runs.loop_stall"):
        await asyncio.sleep(0.05)
        hold(watch)
        await asyncio.sleep(0.1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert watch._on_gc not in gc.callbacks
    return [r.getMessage() for r in caplog.records if "event_loop_stalled" in r.getMessage()]


def _field(line: str, name: str) -> float:
    return float(line.split(f"{name}=")[1].split()[0])


@pytest.mark.asyncio
async def test_a_blocking_call_beside_a_busy_thread_does_not_blame_the_loop(caplog):
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            pass

    busy = threading.Thread(target=spin)
    busy.start()
    try:
        lines = await _watched(lambda _w: time.sleep(0.5), caplog)
    finally:
        stop.set()
        busy.join()
    assert len(lines) == 1
    assert _field(lines[0], "held_sec") >= 0.4
    assert _field(lines[0], "gc_sec") < 0.2
    assert _field(lines[0], "loop_cpu_sec") < 0.2


@pytest.mark.asyncio
async def test_a_calculation_on_the_loop_shows_as_loop_cpu(caplog):
    def compute(_watch):
        until = time.thread_time() + 0.5
        while time.thread_time() < until:
            pass

    lines = await _watched(compute, caplog)
    assert len(lines) == 1
    assert _field(lines[0], "loop_cpu_sec") >= 0.4


@pytest.mark.asyncio
async def test_a_stall_made_of_garbage_collection_says_so(caplog):
    def collect(watch):
        # The interpreter calls the callbacks around a collection; hold one open for half a second.
        watch._on_gc("start", {})
        time.sleep(0.5)
        watch._on_gc("stop", {})

    lines = await _watched(collect, caplog)
    assert len(lines) == 1
    assert _field(lines[0], "gc_sec") >= 0.4


@pytest.mark.asyncio
async def test_a_free_loop_logs_nothing(caplog):
    assert await _watched(lambda _w: None, caplog) == []


@pytest.mark.asyncio
async def test_the_watch_hears_real_collections():
    watch = loop_stall.LoopStallWatch()
    task = asyncio.create_task(watch.run_forever())
    await asyncio.sleep(0)
    heard = []
    assert watch._on_gc in gc.callbacks
    gc.callbacks.append(lambda phase, _i: heard.append(phase))
    try:
        gc.collect()
    finally:
        gc.callbacks.pop()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert heard[:2] == ["start", "stop"]
    assert watch._gc_started is None   # the watch closed the same collection
