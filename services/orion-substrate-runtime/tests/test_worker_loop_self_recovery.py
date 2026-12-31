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
from unittest.mock import MagicMock, patch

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


def test_cancelling_a_tick_tells_the_thread_it_was_abandoned():
    """A stopping service cannot kill the thread, so the thread must see the flag."""
    started, cancelled = threading.Event(), threading.Event()
    seen: list[bool] = []
    abandoned = TickRunner.run.__globals__["tick_abandoned"]

    def tick():
        started.set()
        cancelled.wait(5)
        seen.append(abandoned())

    async def scenario():
        task = asyncio.create_task(TickRunner("t", 30).run(tick))
        await _until(started.is_set)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        cancelled.set()
        await _until(lambda: bool(seen))

    asyncio.run(scenario())
    assert seen == [True]


def _abandon_during(monkeypatch, worker) -> threading.Event:
    """The returned event is the tick's abandoned flag: set it inside a call to
    mean "the loop gave up while this call was running"."""
    flag = threading.Event()
    monkeypatch.setitem(
        type(worker)._attention_broadcast_tick.__globals__, "tick_abandoned", flag.is_set
    )
    worker._substrate_graph_store = SimpleNamespace(snapshot=lambda: _state("a node"))
    return flag


def test_a_contest_abandoned_while_building_candidates_counts_no_win(monkeypatch):
    worker = _make_worker(monkeypatch, ATTENTION_WORLD_FIRST_ENABLED="true")
    flag = _abandon_during(monkeypatch, worker)
    wins: list = []
    worker._note_world_play_winner = lambda *a, **k: wins.append(a)
    worker._world_first_external_candidates = lambda now: []

    worker._attention_broadcast_tick()
    assert len(wins) == 1, "the normal path must reach the win record"
    assert worker._store.save_attention_broadcast.call_count == 1

    def slow_candidates(now):
        flag.set()
        return []

    worker._world_first_external_candidates = slow_candidates
    worker._attention_broadcast_tick()
    assert len(wins) == 1
    assert worker._store.save_attention_broadcast.call_count == 1


def test_a_contest_abandoned_just_before_the_save_stores_nothing(monkeypatch):
    worker = _make_worker(monkeypatch)
    flag = _abandon_during(monkeypatch, worker)

    def slow_hold(projection, *, now):
        flag.set()
        return False

    worker._apply_cached_world_body_hold = slow_hold
    worker._attention_broadcast_tick()
    assert flag.is_set()
    worker._store.save_attention_broadcast.assert_not_called()


def test_a_contest_abandoned_during_the_save_writes_nothing_after_it(monkeypatch):
    worker = _make_worker(monkeypatch)
    flag = _abandon_during(monkeypatch, worker)
    worker._store.save_attention_broadcast.side_effect = lambda *a, **k: flag.set()
    worker._attention_broadcast_tick()
    worker._store.save_attention_broadcast.assert_called_once()
    worker._store.save_coalition_dwell.assert_not_called()
    worker._store.save_attention_broadcast_history.assert_not_called()


def test_a_contest_abandoned_during_the_history_write_skips_the_self_model(monkeypatch):
    worker = _make_worker(monkeypatch, SUBSTRATE_ATTENTION_SELF_MODEL_TICK_ENABLED="true")
    flag = _abandon_during(monkeypatch, worker)
    worker._attention_self_model_tick = MagicMock()
    worker._attention_broadcast_tick()
    worker._attention_self_model_tick.assert_called_once()

    worker._store.save_attention_broadcast_history.side_effect = lambda *a, **k: flag.set()
    worker._attention_broadcast_tick()
    worker._attention_self_model_tick.assert_called_once()


def test_a_contest_abandoned_during_the_dwell_write_skips_the_history(monkeypatch):
    worker = _make_worker(monkeypatch)
    flag = _abandon_during(monkeypatch, worker)
    worker._store.save_coalition_dwell.side_effect = lambda *a, **k: flag.set()
    worker._attention_broadcast_tick()
    worker._store.save_coalition_dwell.assert_called_once()
    worker._store.save_attention_broadcast_history.assert_not_called()


def _self_model_worker(monkeypatch):
    worker = _make_worker(monkeypatch, SUBSTRATE_ATTENTION_SELF_MODEL_TICK_ENABLED="true")
    worker._attention_self_model_trend_buffer = []
    worker._fetch_heartbeat_h1 = lambda: None
    worker._fresh_prediction_error_and_evidence_by_domain = lambda *a, **k: ({}, {}, {})
    worker._store.get_latest_field_attention_frame.return_value = None
    return worker, _abandon_during(monkeypatch, worker)


def test_a_self_model_abandoned_during_its_read_stores_and_queues_nothing(monkeypatch):
    """Its row would be stamped now, so an old winner would read as the newest."""
    worker, flag = _self_model_worker(monkeypatch)
    worker._attention_broadcast_tick()
    worker._store.save_attention_self_model.assert_called_once()
    assert worker._pending_attention_schema is not None, "the normal path must queue the schema"

    worker._pending_attention_schema = None
    worker._store.get_latest_field_attention_frame.side_effect = lambda: flag.set()
    worker._attention_broadcast_tick()
    assert flag.is_set()
    worker._store.save_attention_self_model.assert_called_once()
    assert worker._pending_attention_schema is None


def test_a_self_model_abandoned_during_its_save_queues_no_schema(monkeypatch):
    worker, flag = _self_model_worker(monkeypatch)
    worker._store.save_attention_self_model.side_effect = lambda *a, **k: flag.set()
    worker._attention_broadcast_tick()
    assert flag.is_set()
    assert worker._pending_attention_schema is None


def test_a_contest_abandoned_during_the_self_model_skips_system_one(monkeypatch):
    worker, flag = _self_model_worker(monkeypatch)
    worker._settings = worker._settings.model_copy(update={"enable_system_one_appraisal": True})
    worker._system_one_appraisal_tick = MagicMock()
    worker._attention_broadcast_tick()
    worker._system_one_appraisal_tick.assert_called_once()

    worker._store.save_attention_self_model.side_effect = lambda *a, **k: flag.set()
    worker._attention_broadcast_tick()
    worker._system_one_appraisal_tick.assert_called_once()


@pytest.mark.parametrize("hangs_in", ["model call", "save", None])
def test_an_abandoned_system_one_call_stores_and_queues_nothing(monkeypatch, hangs_in):
    worker = _make_worker(monkeypatch)
    flag = _abandon_during(monkeypatch, worker)
    worker._store.get_latest_field_attention_frame.return_value = None
    frame = SimpleNamespace(answers={}, frame_id="f", model_id="m", latency_ms=1)

    def call(**kwargs):
        if hangs_in == "model call":
            flag.set()
        return frame

    def save(*args, **kwargs):
        if hangs_in == "save":
            flag.set()

    worker._store.save_system_one_appraisal.side_effect = save
    with (
        patch("orion.substrate.system_one_appraisal.run_system_one_appraisal", call),
        patch(
            "orion.substrate.system_one_appraisal.build_system_one_grammar_events",
            lambda f: ["event"],
        ),
    ):
        worker._system_one_appraisal_tick(broadcast=None)

    assert worker._store.save_system_one_appraisal.call_count == (0 if hangs_in == "model call" else 1)
    queued = hangs_in is None
    assert worker._pending_system_one_grammar_events == (["event"] if queued else [])
    assert (worker._pending_system_one_appraisal_frame is frame) is queued


def test_a_late_contest_row_does_not_replace_a_newer_one(monkeypatch, caplog):
    from datetime import datetime, timedelta, timezone

    import json

    from sqlalchemy import text

    from app.store import BiometricsSubstrateStore

    # SQLite has the same ON CONFLICT ... WHERE; only the JSON wrapper is Postgres-only.
    monkeypatch.setitem(BiometricsSubstrateStore._save_projection.__globals__, "Json", json.dumps)
    store = BiometricsSubstrateStore("sqlite://")
    table = "substrate_attention_broadcast_projection"
    with store._engine.begin() as conn:
        conn.execute(text(
            f"CREATE TABLE {table} (projection_id TEXT PRIMARY KEY, generated_at TEXT,"
            " projection_json TEXT, created_at TEXT)"
        ))
    monkeypatch.setattr(
        store, "_broadcast_json", lambda p, **k: {"label": p.label}
    )

    def save(label, at):
        store.save_attention_broadcast(
            SimpleNamespace(projection_id="p", generated_at=at.isoformat(), label=label)
        )
        with store._engine.connect() as conn:
            return json.loads(conn.execute(text(f"SELECT projection_json FROM {table}")).scalar())["label"]

    now = datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc)
    assert save("first", now) == "first"
    assert save("newer", now + timedelta(seconds=30)) == "newer"
    assert "older_write_skipped" not in caplog.text
    assert save("late", now + timedelta(seconds=10)) == "newer"
    assert "substrate_projection_older_write_skipped" in caplog.text


def test_one_publish_that_never_returns_costs_only_itself(monkeypatch):
    worker = _make_worker(monkeypatch)
    monkeypatch.setitem(
        type(worker)._attention_broadcast_loop.__globals__, "_LOOP_PUBLISH_TIMEOUT_SEC", 0.05
    )
    ran = {"tick": 0, "grammar": 0, "appraisal": 0}

    def tick():
        ran["tick"] += 1

    async def never_returns():
        await asyncio.sleep(60)

    async def grammar():
        ran["grammar"] += 1

    async def appraisal():
        ran["appraisal"] += 1

    worker._attention_broadcast_tick = tick
    worker._publish_pending_attention_schema = never_returns
    worker._publish_pending_system_one_grammar = grammar
    worker._publish_pending_system_one_appraisal = appraisal

    async def scenario():
        task = asyncio.create_task(worker._attention_broadcast_loop())
        try:
            return await _until(lambda: min(ran.values()) >= 2)
        finally:
            await _stop_loop(worker, task)

    assert asyncio.run(scenario()), f"a hung publish stopped the others: {ran}"


def test_an_intent_publish_that_never_returns_does_not_stop_dynamics(monkeypatch):
    worker = _make_worker(monkeypatch)
    monkeypatch.setitem(
        type(worker)._dynamics_tick_loop.__globals__, "_LOOP_PUBLISH_TIMEOUT_SEC", 0.05
    )
    ticks = []
    worker._dynamics_tick = lambda: ticks.append(1)

    async def never_returns():
        await asyncio.sleep(60)

    worker._emit_c_intent = never_returns

    async def scenario():
        task = asyncio.create_task(worker._dynamics_tick_loop())
        try:
            return await _until(lambda: len(ticks) >= 2)
        finally:
            await _stop_loop(worker, task)

    assert asyncio.run(scenario()), "a hung publish stopped the dynamics loop"


def test_the_dynamics_tick_hands_the_engine_its_abandoned_check(monkeypatch):
    worker = _make_worker(monkeypatch)
    worker._substrate_graph_store = MagicMock()
    with patch("orion.substrate.dynamics.SubstrateDynamicsEngine") as engine_cls:
        worker._dynamics_tick()
    expected = type(worker)._dynamics_tick.__globals__["tick_abandoned"]
    assert engine_cls.return_value.tick.call_args.kwargs["should_stop"] is expected


def test_both_postgres_engines_notice_a_vanished_server(monkeypatch):
    from app.store import BiometricsSubstrateStore

    made: list[dict] = []

    def fake_create_engine(uri, **kwargs):
        made.append(kwargs)
        return MagicMock()

    monkeypatch.setitem(
        BiometricsSubstrateStore.__init__.__globals__, "create_engine", fake_create_engine
    )
    monkeypatch.setattr("sqlalchemy.create_engine", fake_create_engine)
    BiometricsSubstrateStore("postgresql://unused/unused")
    worker = _make_worker(monkeypatch)
    worker._sql_engine = None
    assert worker._get_sql_engine() is not None

    assert len(made) == 2
    for kwargs in made:
        args = kwargs["connect_args"]
        assert args["connect_timeout"] == 10
        assert args["keepalives_idle"] == 30
        assert args["tcp_user_timeout"] == 60000


def test_a_timed_out_tick_logs_where_it_hangs_and_who_holds_the_lock(caplog):
    """"It timed out" does not say which call hung (issue #5004, still unknown)."""
    release, held = threading.Event(), threading.Event()
    lock = threading.Lock()

    def the_call_that_really_hung():
        with lock:
            held.set()
            release.wait(30)

    def tick_waiting_for_the_lock():
        with lock:
            pass

    threading.Thread(target=the_call_that_really_hung, name="lock-holder", daemon=True).start()
    assert held.wait(5)
    try:
        assert asyncio.run(TickRunner("t", 0.1).run(tick_waiting_for_the_lock)) is False
    finally:
        release.set()
    message = next(r.getMessage() for r in caplog.records if "t_tick_timed_out" in r.getMessage())
    hung, _, others = message.partition("[other]")
    assert "[hung] t-tick" in hung and "tick_waiting_for_the_lock" in hung
    assert "the_call_that_really_hung" in others


def test_the_stack_reaches_our_own_code_below_a_deep_library_call(caplog):
    """SQLAlchemy and psycopg2 alone fill 12 frames; the tick must still show."""
    release = threading.Event()

    def library(depth):
        return library(depth - 1) if depth else release.wait(30)

    def our_own_tick():
        library(20)

    try:
        assert asyncio.run(TickRunner("t", 0.1).run(our_own_tick)) is False
    finally:
        release.set()
    assert "our_own_tick" in caplog.text


def test_the_wait_between_ticks_is_not_a_stall():
    runner = TickRunner("t", 10, interval_sec=100)
    runner._last_progress -= 110
    assert runner.status()["stalled"] is False
    runner._last_progress -= 20
    assert runner.status()["stalled"] is True


def test_a_round_on_an_old_graph_copy_is_not_progress(monkeypatch):
    """With FalkorDB down the read fails, and a fresh row is stored from the last good copy."""
    worker = _make_worker(monkeypatch)
    receipt = SimpleNamespace(complete=False, stale=True)
    state = _state("a node")
    state.scan_receipt = receipt
    worker._substrate_graph_store = SimpleNamespace(snapshot=lambda: state, last_scan_receipt=receipt)
    for runner in worker._graph_loop_runners():
        _age(runner, 10)
    result = SimpleNamespace(
        stopped_early=False, activation_updates=[], pressure_updates=[],
        dormancy_transitions=[], activation_cas_skips=0,
    )

    def run_both() -> list[bool]:
        with patch("orion.substrate.dynamics.SubstrateDynamicsEngine") as engine_cls:
            engine_cls.return_value.tick.return_value = result
            worker._dynamics_tick()
        worker._attention_broadcast_tick()
        return [loop["stalled"] for loop in worker.graph_loop_status().values()]

    assert run_both() == [True, True]
    assert worker._store.save_attention_broadcast.call_count == 1
    # The history is Orion's record of their own attention: the hole must show.
    worker._store.save_attention_broadcast_history.assert_not_called()
    receipt.complete = True  # still stale: an ordinary write during the round sets that
    assert run_both() == [False, False]
    worker._store.save_attention_broadcast_history.assert_called_once()


def test_a_missing_scan_receipt_is_only_fine_for_a_store_that_never_makes_one(caplog):
    """No receipt from FalkorDB's store means no scan happened, so nothing vouches for the copy."""
    from app.worker import _graph_read_ok, _warn_if_graph_age_unknown

    falkor = SimpleNamespace(last_scan_receipt=None)
    without_receipts = SimpleNamespace()
    assert _graph_read_ok(falkor, None) is False
    assert _graph_read_ok(without_receipts, None) is True
    assert _graph_read_ok(falkor, SimpleNamespace(complete=True)) is True
    assert _graph_read_ok(falkor, SimpleNamespace(complete=False)) is False

    from orion.substrate.store import InMemorySubstrateGraphStore

    _warn_if_graph_age_unknown(falkor)
    _warn_if_graph_age_unknown(InMemorySubstrateGraphStore())
    assert "substrate_graph_copy_age_unknown" not in caplog.text
    _warn_if_graph_age_unknown(without_receipts)
    assert "substrate_graph_copy_age_unknown" in caplog.text


def test_a_late_signal_write_keeps_rows_a_newer_round_queued(monkeypatch):
    from datetime import datetime, timezone

    worker = _make_worker(monkeypatch)
    at = datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc)
    mine, queued_later = ("a", at, 0.1, "alarm", "v1"), ("b", at, 0.2, "alarm", "v1")
    worker._signal_history_pending = [mine]

    def save(rows):
        worker._signal_history_pending = [mine, queued_later]

    worker._store.save_signal_history_samples.side_effect = save
    assert worker._write_signal_history([]) == [mine]
    assert worker._signal_history_pending == [queued_later]


def test_a_restarted_loop_keeps_its_stuck_threads(monkeypatch):
    """A restart must not buy another three hung threads."""
    worker = _make_worker(monkeypatch, ORION_ATTENTION_BROADCAST_TICK_TIMEOUT_SEC="0.05")
    release = threading.Event()
    started = []

    def hang():
        started.append(1)
        release.wait(30)

    worker._attention_broadcast_tick = hang

    async def scenario():
        first = asyncio.create_task(worker._attention_broadcast_loop())
        await _until(lambda: len(started) >= 2)
        first.cancel()  # counts too, also when it lands inside a tick
        await asyncio.gather(first, return_exceptions=True)
        second = asyncio.create_task(worker._attention_broadcast_loop())
        await asyncio.sleep(0.6)
        await _stop_loop(worker, second)

    try:
        asyncio.run(scenario())
        assert len(started) == MAX_ABANDONED_THREADS
    finally:
        release.set()


def test_a_cancelled_tick_counts_as_stuck():
    release, started = threading.Event(), threading.Event()

    def hang():
        started.set()
        release.wait(30)

    async def scenario():
        runner = TickRunner("t", 30)
        task = asyncio.create_task(runner.run(hang))
        await _until(started.is_set)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return runner.status()["stuck_threads"]

    try:
        assert asyncio.run(scenario()) == 1
    finally:
        release.set()


def _age(runner, seconds: float) -> None:
    runner._last_progress -= seconds


def test_only_real_output_counts_as_contest_progress(monkeypatch):
    """Each round "finishes" even when the save is rejected: the tick logs its own errors."""
    worker = _make_worker(monkeypatch)
    worker._substrate_graph_store = SimpleNamespace(snapshot=lambda: _state("a node"))
    runner = worker._graph_loop_runners()[0]

    def stalled() -> bool:
        return worker.graph_loop_status()["attention_contest"]["stalled"]

    assert stalled() is False
    _age(runner, 10)
    assert stalled() is True

    worker._store.save_attention_broadcast.side_effect = RuntimeError("rejected")
    worker._attention_broadcast_tick()
    assert stalled() is True

    worker._store.save_attention_broadcast.side_effect = None
    worker._store.save_attention_broadcast.return_value = False  # a newer row was kept
    worker._attention_broadcast_tick()
    assert stalled() is True

    worker._store.save_attention_broadcast.return_value = True
    worker._attention_broadcast_tick()
    assert stalled() is False


def test_only_a_completed_dynamics_tick_counts_as_progress(monkeypatch):
    worker = _make_worker(monkeypatch)
    worker._substrate_graph_store = MagicMock()
    _age(worker._graph_loop_runners()[1], 10)

    def stalled() -> bool:
        return worker.graph_loop_status()["dynamics"]["stalled"]

    result = SimpleNamespace(
        stopped_early=True, activation_updates=[], pressure_updates=[],
        dormancy_transitions=[], activation_cas_skips=0,
    )
    with patch("orion.substrate.dynamics.SubstrateDynamicsEngine") as engine_cls:
        engine_cls.return_value.tick.side_effect = RuntimeError("boom")
        worker._dynamics_tick()
        assert stalled() is True
        engine_cls.return_value.tick.side_effect = None
        engine_cls.return_value.tick.return_value = result
        worker._dynamics_tick()
        assert stalled() is True
        result.stopped_early = False
        worker._dynamics_tick()
        assert stalled() is False


def test_a_loop_that_is_switched_off_is_not_reported(monkeypatch):
    worker = _make_worker(
        monkeypatch,
        ORION_ATTENTION_BROADCAST_ENABLED="false",
        SUBSTRATE_DYNAMICS_TICK_ENABLED="false",
    )
    assert worker.graph_loop_status() == {}


def test_a_tick_reports_how_long_it_took(caplog):
    caplog.set_level("INFO", logger="orion.substrate.runtime")
    runner = TickRunner("t", 5)
    assert runner.status()["last_tick_sec"] is None
    asyncio.run(runner.run(lambda: time.sleep(0.15)))
    assert 0.1 <= runner.status()["last_tick_sec"] < 5
    assert "t_tick_returned tick_sec=" in caplog.text


@pytest.mark.parametrize("gives_up_in", ["seed read", "reading save", "signal save", None])
def test_an_abandoned_round_writes_no_more_history(monkeypatch, gives_up_in):
    from datetime import datetime, timedelta, timezone

    worker = _make_worker(monkeypatch)
    flag = _abandon_during(monkeypatch, worker)
    now = datetime(2026, 12, 15, 6, 0, tzinfo=timezone.utc)
    node_id = f"{worker._PE_HISTORY_NODE_PREFIX[0]}test_only"
    node = SimpleNamespace(
        node_id=node_id,
        metadata={"prediction_error": 0.4},
        temporal=SimpleNamespace(observed_at=now - timedelta(seconds=5)),
    )

    def gives_up(where, result):
        def call(*args, **kwargs):
            if where == gives_up_in:
                flag.set()
            return result
        return call

    worker._store.fetch_prediction_error_history.side_effect = gives_up("seed read", [])
    worker._store.save_prediction_error_history_samples.side_effect = gives_up("reading save", 1)
    worker._write_signal_history = MagicMock(side_effect=gives_up("signal save", []))
    worker._store.prune_prediction_error_history.return_value = 0
    worker._store.prune_signal_history.return_value = 0

    out = worker._prediction_error_magnitudes(nodes=[node], now=now)

    reached = ["seed read", "reading save", "signal save", None].index(gives_up_in)
    assert worker._store.save_prediction_error_history_samples.call_count == (reached >= 1)
    assert worker._write_signal_history.call_count == (reached >= 2)
    assert worker._store.prune_prediction_error_history.call_count == (reached >= 3)
    assert worker._store.prune_signal_history.call_count == (reached >= 3)
    # A reading counts as recorded only when its save ran, so the next round takes the rest.
    if gives_up_in == "seed read":
        assert not hasattr(worker, "_pe_history_cache"), "a late read replaced the window"
    else:
        assert node_id in worker._pe_history_last_observed
    if gives_up_in is not None:
        assert out is None
