"""The listener counts a message when it arrives, whatever the stores are doing (issue #5940).

Live 2026-12-30: one sqlite prune batch held the shared connection for 4 to 98 s, the
listener waited behind it, and every message of that time was counted late, all at once.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import threading
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.main as main_mod
from app.main import HOLE_CHANNEL, WriteQueue, mirror_bus
from app.rate_rollup import TrafficRollupAccumulator
from app.settings import settings
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import HeartbeatOnly
from orion.core.bus.codec import OrionCodec

STALL_MESSAGES = 60 * 40  # a 60 s stall at the live rate


class _Bus:
    """Delivers one list of messages per subscribe; a list that ends in an error drops the line."""

    def __init__(self, *sessions: list) -> None:
        self._sessions = list(sessions)
        self.codec = OrionCodec()
        self.connect = AsyncMock()
        self.close = AsyncMock()
        self.publish = AsyncMock()

    @asynccontextmanager
    async def subscribe(self, *channels: str, patterns: bool = False):
        self._now = list(self._sessions.pop(0)) if self._sessions else []
        yield self

    async def get_message(self, ignore_subscribe_messages=True, timeout=1.0):
        await asyncio.sleep(0 if self._now else 0.01)
        if not self._now:
            return None
        item = self._now.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _messages(n: int) -> list[dict]:
    env = BaseEnvelope(kind="test.event.v1", source=ServiceRef(name="t"), payload={})
    return [{"type": "pmessage", "channel": b"orion:test", "data": OrionCodec().encode(env)}] * n


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    """Runs mirror_bus() on a fake bus; yields the rollup, the sqlite path and the graph writer."""
    monkeypatch.setattr(settings, "MIRROR_PARQUET_DIR", str(tmp_path / "parquet"))
    monkeypatch.setattr(settings, "MIRROR_SQLITE_PATH", str(tmp_path / "mirror.sqlite"))
    graph = MagicMock()
    monkeypatch.setattr(main_mod, "_build_graph_writer", lambda: graph)
    built: list[TrafficRollupAccumulator] = []

    def _rollup(**kw):
        built.append(TrafficRollupAccumulator(node=kw["node"], catalog_names=kw["catalog_names"]))
        return built[-1]

    monkeypatch.setattr(main_mod, "TrafficRollupAccumulator", _rollup)

    @asynccontextmanager
    async def run(bus):
        with patch("app.main.OrionBusAsync", return_value=bus), patch(
            "app.main.build_heartbeat_chassis", return_value=AsyncMock(spec=HeartbeatOnly)
        ):
            task = asyncio.create_task(mirror_bus())
            try:
                yield
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

    run.graph = graph
    run.counted = lambda: sum(b.message_count for b in built[0]._buckets.values()) if built else 0
    run.dropped = lambda: sum(b.writes_dropped for b in built[0]._buckets.values())
    run.partial = lambda: bool(built[0]._partial_starts)

    def log(channel: str) -> list[str]:
        with sqlite3.connect(tmp_path / "mirror.sqlite") as conn:
            return [r[0] for r in conn.execute("SELECT envelope_json FROM bus_events WHERE channel = ?", (channel,))]

    run.db = tmp_path / "mirror.sqlite"
    run.rows = lambda: len(log("orion:test"))
    run.holes = lambda: [json.loads(row) for row in log(HOLE_CHANNEL)]
    return run


async def _until(predicate, timeout=20.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not predicate():
        assert loop.time() < end, "condition not reached"
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_a_stalled_graph_store_loses_no_count_no_row_and_no_graph_write(mirror) -> None:
    release = threading.Event()
    mirror.graph.record_publish.side_effect = lambda fact: release.wait(30)
    try:
        async with mirror(_Bus(_messages(STALL_MESSAGES))):
            await _until(lambda: mirror.counted() == STALL_MESSAGES)
            assert mirror.graph.record_publish.call_count == 1  # still stuck on the first
            await _until(lambda: mirror.rows() == STALL_MESSAGES)  # one stalled store does not hold the other
            release.set()
            await _until(lambda: mirror.graph.record_publish.call_count == STALL_MESSAGES)
    finally:
        release.set()


def _hold_sqlite(monkeypatch) -> tuple[threading.Event, threading.Event]:
    """One prune statement holds the shared connection until released, the live cause."""
    held, release = threading.Event(), threading.Event()

    async def _slow_prune(conn, **_) -> int:
        await conn.create_function("hold", 0, lambda: held.set() or release.wait(30))
        await conn.execute("SELECT hold()")
        return 0

    monkeypatch.setattr(main_mod, "_prune_old_bus_events", _slow_prune)
    return held, release


@pytest.mark.asyncio
async def test_a_prune_that_holds_the_sqlite_connection_loses_no_count_and_no_row(mirror, monkeypatch) -> None:
    held, release = _hold_sqlite(monkeypatch)
    try:
        async with mirror(_Bus(_messages(STALL_MESSAGES))):
            await _until(lambda: held.is_set() and mirror.counted() == STALL_MESSAGES)
            assert mirror.rows() < STALL_MESSAGES  # counted while the store was stuck
            release.set()
            await _until(lambda: mirror.rows() == STALL_MESSAGES)
    finally:
        release.set()


@pytest.mark.asyncio
async def test_a_dropped_subscription_flags_the_bucket_however_short_the_drop(mirror) -> None:
    bus = _Bus(_messages(3) + [ConnectionError("Connection closed by server.")], _messages(3))
    async with mirror(bus):
        await _until(lambda: mirror.counted() == 3)
        assert not mirror.partial()
        await _until(lambda: mirror.counted() == 6)
        assert mirror.partial()
        await _until(lambda: len(mirror.holes()) == 2)
    dropped = mirror.holes()[1]
    assert dropped["reason"] == "subscription dropped"
    assert dropped["since"] < dropped["until"]


@pytest.mark.asyncio
async def test_waiting_rows_are_saved_on_stop(mirror) -> None:
    async with mirror(_Bus(_messages(200))):
        await _until(lambda: mirror.counted() == 200)
    assert mirror.rows() == 200


@pytest.mark.asyncio
async def test_a_stop_during_a_prune_publishes_the_open_paths_first(mirror, monkeypatch) -> None:
    held, release = _hold_sqlite(monkeypatch)
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_DRAIN_SEC", 0.1)
    drained_while_held: list[bool] = []

    async def _drain(*_) -> None:
        drained_while_held.append(not release.is_set())
        release.set()  # the close can only finish after this

    monkeypatch.setattr(main_mod, "_drain_tracts", _drain)
    try:
        async with mirror(_Bus(_messages(5))):
            await _until(lambda: held.is_set() and mirror.counted() == 5)
            before = asyncio.all_tasks()
    finally:
        release.set()
    assert drained_while_held == [True]
    assert all(t.done() for t in before if t is not asyncio.current_task())  # no writer left running


@pytest.mark.asyncio
async def test_dropped_rows_leave_a_row_that_says_how_many_and_when(mirror, monkeypatch) -> None:
    held, release = _hold_sqlite(monkeypatch)
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_MAX", 10)
    try:
        async with mirror(_Bus(_messages(100))):
            await _until(lambda: held.is_set() and mirror.counted() == 100)
            release.set()
            await _until(lambda: any(h["reason"] == "sqlite queue full" for h in mirror.holes()))
    finally:
        release.set()
    [hole] = [h for h in mirror.holes() if h["reason"] == "sqlite queue full"]
    assert 0 < hole["dropped"] == 100 - mirror.rows()
    assert hole["since"] <= hole["until"]
    # The lasting count, in the five-minute rows: both stores together.
    assert mirror.dropped() == sum(h.get("dropped", 0) for h in mirror.holes())


@pytest.mark.asyncio
async def test_dropped_graph_writes_are_in_the_lasting_count(mirror, monkeypatch) -> None:
    release = threading.Event()
    mirror.graph.record_publish.side_effect = lambda fact: release.wait(30)
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_MAX", 200)
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_DRAIN_SEC", 0)
    try:
        async with mirror(_Bus(_messages(300))):
            await _until(lambda: mirror.counted() == 300)
            # Each commit names the drops since the last one, so more than one row can be needed.
            await _until(lambda: 0 < mirror.dropped() == sum(h.get("dropped", 0) for h in mirror.holes()))
    finally:
        release.set()
    assert mirror.dropped() >= 99


@pytest.mark.asyncio
@pytest.mark.parametrize("waited", [True, False])
async def test_a_silence_is_logged_with_the_age_of_the_message_that_ended_it(mirror, monkeypatch, waited) -> None:
    """An old message waited for a deaf mirror. A fresh one ends a quiet bus."""
    monkeypatch.setattr(settings, "MIRROR_SILENCE_GAP_SEC", 0.3)
    lines: list[str] = []
    monkeypatch.setattr(main_mod.logger, "warning", lambda msg, *a: lines.append(msg.format(*a)))
    bus, feed = _Bus(), _messages(1)

    async def get_message(**_):
        await asyncio.sleep(0.01)
        return feed.pop() if feed else None

    bus.get_message = get_message
    async with mirror(bus):
        await _until(lambda: mirror.counted() == 1)
        waiting = _messages(1)  # stamped now, heard after the silence
        await asyncio.sleep(0.5)
        feed.extend(waiting if waited else _messages(1))
        await _until(lambda: any("heard nothing" in line for line in lines))
    [line] = [line for line in lines if "heard nothing" in line]
    age = float(line.rsplit(" was ", 1)[1].split()[0])
    assert (age > 0.3) is waited, line


@pytest.mark.asyncio
async def test_a_silence_from_a_dropped_subscription_is_not_called_a_quiet_bus(mirror, monkeypatch) -> None:
    monkeypatch.setattr(settings, "MIRROR_SILENCE_GAP_SEC", 0.01)  # the reconnect alone takes longer
    lines: list[str] = []
    monkeypatch.setattr(main_mod.logger, "warning", lambda msg, *a: lines.append(msg.format(*a)))
    async with mirror(_Bus(_messages(1) + [ConnectionError("closed")], _messages(1))):
        await _until(lambda: mirror.counted() == 2)
    [line] = [line for line in lines if "heard nothing" in line]
    assert line.endswith("the subscription had dropped, messages are lost")


def test_a_message_without_a_stamp_has_no_age() -> None:
    now = datetime(2026, 12, 30, 12, 0, 10, tzinfo=timezone.utc)
    assert main_mod._message_age_sec(b'{"created_at": "2026-12-30T12:00:00Z"}', now) == 10.0
    for data in (b'{"kind": "old.style"}', b"not json", b"[1]", None):
        assert main_mod._message_age_sec(data, now) is None


def test_the_silence_gap_is_one_env_key_everywhere() -> None:
    root = Path(main_mod.__file__).resolve().parents[1]
    assert f"MIRROR_SILENCE_GAP_SEC={type(settings).model_fields['MIRROR_SILENCE_GAP_SEC'].default:g}\n" in (
        root / ".env_example"
    ).read_text()
    assert "MIRROR_SILENCE_GAP_SEC: ${MIRROR_SILENCE_GAP_SEC:-" in (root / "docker-compose.yml").read_text()


@pytest.mark.asyncio
async def test_the_silence_gap_reaches_the_rollup(mirror, monkeypatch) -> None:
    monkeypatch.setattr(settings, "MIRROR_SILENCE_GAP_SEC", 12.0)
    seen: list[float] = []
    build = main_mod.TrafficRollupAccumulator
    monkeypatch.setattr(
        main_mod, "TrafficRollupAccumulator", lambda **kw: seen.append(kw["silence_gap_sec"]) or build(**kw)
    )
    async with mirror(_Bus(_messages(1))):
        await _until(lambda: mirror.counted() == 1)
    assert seen == [12.0]


@pytest.mark.asyncio
async def test_a_longer_silence_gap_holds_the_bucket_longer(monkeypatch) -> None:
    # Published sooner, a bucket would go out before the silence that began in it can be known.
    monkeypatch.setattr(settings, "MIRROR_SILENCE_GAP_SEC", 30.0)
    start = 1_763_000_100
    acc, bus = TrafficRollupAccumulator(node="athena", silence_gap_sec=30.0), AsyncMock()
    acc.observe_message("orion:a", start + 290)
    assert await main_mod._flush_traffic_rollup_once(bus, acc, deque(), start + 306) == 0
    assert await main_mod._flush_traffic_rollup_once(bus, acc, deque(), start + 331) == 1
    assert bus.publish.await_args.args[1].payload["partial"] is True


@pytest.mark.asyncio
async def test_a_hole_row_is_never_newer_than_the_messages_still_waiting(mirror, monkeypatch) -> None:
    # A kill right after it is saved loses the waiting rows. The next start dates that hole from the
    # newest row, so a hole row stamped with its write time would hide them.
    held, release = _hold_sqlite(monkeypatch)
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_MAX", 20)
    monkeypatch.setattr(main_mod, "SQLITE_BATCH_MAX", 5)
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_DRAIN_SEC", 0)
    try:
        async with mirror(_Bus(_messages(50))):
            await _until(lambda: held.is_set() and mirror.counted() == 50)
            release.set()
            await _until(lambda: len(mirror.holes()) >= 2)
    finally:
        release.set()
    with sqlite3.connect(mirror.db) as conn:
        log = conn.execute("SELECT timestamp, channel FROM bus_events ORDER BY rowid").fetchall()
    assert [stamp for stamp, _ in log] == sorted(stamp for stamp, _ in log)
    assert {s for s, c in log if c == HOLE_CHANNEL} <= {s for s, c in log if c == "orion:test"}


@pytest.mark.asyncio
async def test_a_reconnect_while_the_queue_is_full_is_still_named(mirror, monkeypatch) -> None:
    held, release = _hold_sqlite(monkeypatch)
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_MAX", 5)
    try:
        async with mirror(_Bus(_messages(30) + [ConnectionError("closed")], _messages(30))):
            await _until(lambda: held.is_set() and mirror.counted() == 60)
            release.set()
            await _until(lambda: len(mirror.holes()) >= 2)
    finally:
        release.set()
    holes = {h["reason"]: h for h in mirror.holes()}
    assert set(holes) >= {"mirror restarted", "subscription dropped", "sqlite queue full"}
    assert holes["sqlite queue full"]["dropped"] == 60 - mirror.rows()


@pytest.mark.asyncio
async def test_a_restart_names_the_hole_since_the_last_saved_row(mirror) -> None:
    async with mirror(_Bus(_messages(3))):
        await _until(lambda: mirror.counted() == 3)
    assert mirror.rows() == 3
    with sqlite3.connect(mirror.db) as conn:
        [[last]] = conn.execute("SELECT max(timestamp) FROM bus_events")
    async with mirror(_Bus(_messages(3))):
        await _until(lambda: mirror.rows() == 6)
    first, second = mirror.holes()
    assert first["since"] is None  # an empty log has no hole before it
    assert (second["reason"], second["since"]) == ("mirror restarted", last)


@pytest.mark.asyncio
async def test_a_failed_commit_is_tried_again_and_saves_each_row_once(mirror, monkeypatch) -> None:
    monkeypatch.setattr(main_mod, "WRITE_RETRY_SEC", 0.02)
    real_schema, warnings = main_mod._ensure_schema, []

    async def _blocked(conn) -> None:  # the last row of a batch fails, so the first ones are already in
        await real_schema(conn)
        await conn.execute("CREATE TABLE blocked (x)")
        await conn.execute(
            "CREATE TRIGGER t AFTER INSERT ON bus_events WHEN EXISTS (SELECT 1 FROM blocked) "
            "AND (SELECT count(*) FROM bus_events) >= 20 BEGIN SELECT RAISE(FAIL, 'locked'); END"
        )
        await conn.execute("INSERT INTO blocked VALUES (1)")
        await conn.commit()

    monkeypatch.setattr(main_mod, "_ensure_schema", _blocked)
    monkeypatch.setattr(main_mod.logger, "warning", lambda msg, *a: warnings.append(msg))
    async with mirror(_Bus(_messages(50))):
        await _until(lambda: mirror.counted() == 50 and len(warnings) >= 3)
        with sqlite3.connect(mirror.db) as conn:
            conn.execute("DELETE FROM blocked")
        await _until(lambda: mirror.rows() >= 50)
    assert mirror.rows() == 50


def test_a_prune_batch_is_small() -> None:
    # 5000 rows held the connection for up to 98 s on the live disk.
    assert inspect.signature(main_mod._prune_old_bus_events).parameters["batch_size"].default <= 500


@pytest.mark.asyncio
async def test_a_full_queue_drops_counts_and_says_so(monkeypatch) -> None:
    monkeypatch.setattr(main_mod, "WRITE_QUEUE_MAX", 2)
    warnings: list[str] = []
    monkeypatch.setattr(main_mod.logger, "warning", lambda msg, *a: warnings.append(msg.format(*a)))
    queue = WriteQueue("graph")
    for i in range(5):
        queue.put(i)
    assert queue.dropped == 3
    monkeypatch.setattr(main_mod, "WRITE_DROP_LOG_INTERVAL_SEC", 0.0)
    written: list[list[int]] = []

    async def write(items: list[int]) -> None:
        written.append(items)

    task = asyncio.create_task(queue.run(write, batch_max=2))
    await queue.drain()
    queue.put(9)  # the next message that fits still reports the rest of the drop
    await queue.drain()
    task.cancel()
    assert written == [[0, 1], [9]]
    assert warnings == [
        "bus_mirror graph queue full: dropped 1 writes, 1 since start",
        "bus_mirror graph queue full: dropped 2 writes, 3 since start",
    ]
