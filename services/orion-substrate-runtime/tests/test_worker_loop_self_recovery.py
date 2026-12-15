"""Issue #5004: one call that never returned killed the attention contest for 41 hours.

``_attention_broadcast_loop`` and ``_dynamics_tick_loop`` each awaited
``asyncio.to_thread(...)``. The shared Falkor client had no socket timeout, and
``snapshot()`` holds one lock across its read, so a read that never returned
froze both loops with no log line. These tests hang a call and require the next
one to still run.
"""

from __future__ import annotations

import asyncio
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBSTRATE_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, SUBSTRATE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app.loop_guard import MAX_ABANDONED_THREADS, TickRunner, keep_running
from app.worker import BiometricsSubstrateWorker


def _make_worker(monkeypatch, **env: str) -> BiometricsSubstrateWorker:
    defaults = {
        "ATTENTION_WORLD_FIRST_ENABLED": "false",
        "POSTGRES_URI": "postgresql://unused/unused",
        "ORION_ATTENTION_BROADCAST_ENABLED": "true",
        "ORION_ATTENTION_BROADCAST_INTERVAL_SEC": "0.02",
        "ORION_ATTENTION_BROADCAST_TICK_TIMEOUT_SEC": "0.2",
        "SUBSTRATE_ATTENTION_SELF_MODEL_TICK_ENABLED": "false",
        "SUBSTRATE_DYNAMICS_TICK_INTERVAL_SEC": "0.02",
        "SUBSTRATE_DYNAMICS_TICK_TIMEOUT_SEC": "0.2",
    }
    for key, value in {**defaults, **env}.items():
        monkeypatch.setenv(key, value)
    import app.settings as settings_mod

    monkeypatch.setattr(settings_mod, "_settings", None)
    worker = BiometricsSubstrateWorker.__new__(BiometricsSubstrateWorker)
    worker._settings = settings_mod.get_settings()
    worker._substrate_graph_store = None
    worker._store = MagicMock()
    worker._bus = None
    worker._stop = asyncio.Event()
    worker._pending_attention_schema = None
    worker._pending_system_one_grammar_events = []
    worker._pending_system_one_appraisal_frame = None
    return worker


def _state(label: str) -> SimpleNamespace:
    node = SimpleNamespace(
        node_id=f"node:{label}",
        label=label,
        metadata={"dynamic_pressure": 0.9},
        signals=SimpleNamespace(confidence=0.8),
    )
    return SimpleNamespace(nodes={node.node_id: node}, edges={})


async def _until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


async def _stop_loop(worker, task) -> None:
    worker._stop.set()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _saved_labels(worker) -> list[str]:
    calls = worker._store.save_attention_broadcast_history.call_args_list
    return [call.args[0].selected_description for call in calls]


def test_contest_writes_the_next_row_after_one_call_hangs(monkeypatch):
    worker = _make_worker(monkeypatch)
    release = threading.Event()
    hung_returned = threading.Event()
    calls = 0

    def snapshot():
        nonlocal calls
        calls += 1
        if calls == 1:
            release.wait(30)
            hung_returned.set()
            return _state("from the hung call")
        return _state("from a later call")

    worker._substrate_graph_store = SimpleNamespace(snapshot=snapshot)

    async def scenario():
        task = asyncio.create_task(worker._attention_broadcast_loop())
        try:
            recovered = await _until(lambda: len(_saved_labels(worker)) >= 1)
            # The hung call now returns late. Its old reading must not be stored
            # over the newer row.
            release.set()
            await _until(hung_returned.is_set)
            seen = len(_saved_labels(worker))
            await _until(lambda: len(_saved_labels(worker)) >= seen + 2)
            return recovered
        finally:
            release.set()
            await _stop_loop(worker, task)

    assert asyncio.run(scenario()), "no contest row arrived after one call hung"
    assert set(_saved_labels(worker)) == {"from a later call"}


def test_dynamics_ticks_again_after_one_call_hangs(monkeypatch):
    worker = _make_worker(monkeypatch)
    release = threading.Event()
    calls = []

    def tick():
        calls.append(1)
        if len(calls) == 1:
            release.wait(30)

    worker._dynamics_tick = tick

    async def _no_intent():
        return None

    worker._emit_c_intent = _no_intent

    async def scenario():
        task = asyncio.create_task(worker._dynamics_tick_loop())
        try:
            return await _until(lambda: len(calls) >= 2)
        finally:
            release.set()
            await _stop_loop(worker, task)

    assert asyncio.run(scenario()), "dynamics never ticked again after one call hung"


@pytest.fixture
def silent_server():
    """Accepts connections and never answers: what a wedged FalkorDB looks like."""
    server = socket.create_server(("127.0.0.1", 0))
    held: list[socket.socket] = []

    def accept():
        while True:
            try:
                held.append(server.accept()[0])
            except OSError:
                return

    threading.Thread(target=accept, daemon=True).start()
    yield server.getsockname()[1]
    server.close()
    for conn in held:
        conn.close()


def test_a_silent_graph_database_does_not_hold_the_snapshot_lock(monkeypatch, silent_server):
    worker = _make_worker(
        monkeypatch,
        SUBSTRATE_STORE_BACKEND="falkor",
        FALKORDB_URI=f"redis://127.0.0.1:{silent_server}",
        SUBSTRATE_FALKOR_SOCKET_TIMEOUT_SEC="0.2",
        SUBSTRATE_FALKOR_CONNECT_TIMEOUT_SEC="0.2",
    )
    monkeypatch.setattr("orion.substrate.falkor_store.bootstrap_substrate_reader", lambda *a, **k: None)
    out: dict = {}

    def read_twice():
        store = worker._get_substrate_graph_store(log_label="test")
        store.snapshot()
        store.snapshot()
        out["store"] = store

    thread = threading.Thread(target=read_twice, daemon=True)
    thread.start()
    thread.join(8)
    assert not thread.is_alive(), "a read from a silent graph database never returned"
    assert out["store"].last_hydrate_ok is False
    assert not out["store"]._snapshot_lock.locked()


def test_a_loop_that_ends_early_is_started_again(monkeypatch):
    # Not by dotted path: conftest can reload `app`, leaving two copies.
    monkeypatch.setitem(keep_running.__globals__, "RESTART_DELAY_SEC", 0.01)
    starts = []

    async def scenario():
        stop = asyncio.Event()

        async def loop_fn():
            starts.append(1)
            if len(starts) == 1:
                raise asyncio.CancelledError  # a stray cancel, not a shutdown
            if len(starts) == 2:
                raise RuntimeError("boom")
            if len(starts) == 3:
                return
            await stop.wait()

        task = asyncio.create_task(keep_running("t", loop_fn, stop))
        restarted = await _until(lambda: len(starts) == 4)
        stop.set()
        await asyncio.wait_for(task, 2)
        return restarted

    assert asyncio.run(scenario())
    assert len(starts) == 4


def test_cancelling_the_guard_stops_the_loop_inside_it():
    ended = []

    async def scenario():
        async def loop_fn():
            try:
                await asyncio.sleep(60)
            finally:
                ended.append(1)

        task = asyncio.create_task(keep_running("t", loop_fn, asyncio.Event()))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.wait({task}, timeout=2)
        return task.cancelled()

    assert asyncio.run(scenario())
    assert ended == [1]


def test_hung_ticks_do_not_pile_up_threads_and_free_up_when_they_return():
    release = threading.Event()
    started = []

    def hang():
        started.append(1)
        release.wait(30)

    async def scenario():
        runner = TickRunner("t", 0.05)
        results = [await runner.run(hang) for _ in range(MAX_ABANDONED_THREADS + 2)]
        hung_starts = len(started)
        release.set()
        await asyncio.sleep(0.1)
        return results, hung_starts, await runner.run(lambda: None)

    results, hung_starts, after = asyncio.run(scenario())
    assert not any(results)
    assert hung_starts == MAX_ABANDONED_THREADS
    assert after is True


def test_a_tick_error_reaches_the_loop():
    def fail():
        raise TimeoutError("from inside the tick")

    async def scenario():
        await TickRunner("t", 5).run(fail)

    with pytest.raises(TimeoutError, match="from inside the tick"):
        asyncio.run(scenario())


def test_start_wraps_both_graph_loops_in_the_guard():
    import inspect

    source = inspect.getsource(BiometricsSubstrateWorker.start)
    for loop in ("_dynamics_tick_loop", "_attention_broadcast_loop"):
        assert f"self.{loop}()" not in source
        assert f"self.{loop}, self._stop" in source
