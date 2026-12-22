"""Thought-path wiring: the tract channel is not traffic, and a failed publish comes back."""
from __future__ import annotations

import signal
import time
from collections import deque
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.main import (
    TRACT_BATCH_LIMIT,
    _drain_tracts,
    _publish_one_tract_batch,
    _tract_envelope,
    install_mirror_stop,
    note_mirrored_traffic,
    note_tract_step,
)

PATH_ID = "7d6c1f0e-0000-4000-8000-0000000000c1"
from app.rate_rollup import TrafficRollupAccumulator
from app.tract_recorder import TractRecorder
from orion.core.bus.async_service import OrionBusAsync
from orion.schemas.bus_traffic import BUS_TRACT_BATCH_KIND, BUS_TRACT_CHANNEL

T0 = 1_763_000_100


class _Src:
    def __init__(self, name: str, node: str = "athena") -> None:
        self.name = name
        self.node = node


class _Env:
    def __init__(self, name: str, correlation_id: str) -> None:
        self.source = _Src(name)
        self.correlation_id = correlation_id


class _Decoded:
    def __init__(self, envelope, ok: bool = True) -> None:
        self.envelope = envelope
        self.ok = ok


def test_tract_step_is_recorded_before_the_sqlite_write() -> None:
    """The idle sweep can run while sqlite is busy. The step has to be in first."""
    text = Path(__file__).resolve().parents[1].joinpath("app/main.py").read_text()
    body = text.split("async def _mirror_message", 1)[1].split("\n            # A Redis drop", 1)[0]
    assert body.index("note_tract_step(") < body.index("INSERT INTO bus_events")
    assert body.index("INSERT INTO bus_events") < body.index("note_mirrored_traffic(")


def test_tract_channel_is_not_counted_as_traffic_or_a_path() -> None:
    rollup = TrafficRollupAccumulator(node="athena", started_at_epoch=None)
    rec = TractRecorder(idle_sec=120.0)
    decoded = _Decoded(_Env("orion-bus-mirror", "batch-id"))
    note_tract_step(
        channel=BUS_TRACT_CHANNEL, decoded=decoded, now_epoch=T0, catalog_names=set(), tract_recorder=rec
    )
    note_mirrored_traffic(
        channel=BUS_TRACT_CHANNEL, decoded=decoded, now_epoch=T0, catalog_names=set(), rollup=rollup
    )
    assert rollup.flush_closed(T0 + 300) == []
    assert len(rec) == 0


def test_a_named_publish_is_counted_and_a_hop_opens_a_path() -> None:
    rollup = TrafficRollupAccumulator(node="athena", started_at_epoch=None)
    rec = TractRecorder(idle_sec=120.0)
    first = _Decoded(_Env("hub", "c1"))
    second = _Decoded(_Env("cortex", "c1"))
    note_tract_step(channel="orion:chat", decoded=first, now_epoch=T0, catalog_names=set(), tract_recorder=rec)
    note_mirrored_traffic(channel="orion:chat", decoded=first, now_epoch=T0, catalog_names=set(), rollup=rollup)
    note_tract_step(channel="orion:exec", decoded=second, now_epoch=T0 + 1, catalog_names=set(), tract_recorder=rec)
    note_mirrored_traffic(channel="orion:exec", decoded=second, now_epoch=T0 + 1, catalog_names=set(), rollup=rollup)
    [event] = rollup.flush_closed(T0 + 300)
    assert [(p.organ, p.channel, p.count) for p in event.publishes] == [
        ("cortex", "orion:exec", 1),
        ("hub", "orion:chat", 1),
    ]
    assert event.message_count == 2
    [segment] = rec.flush_shutdown(T0 + 1)
    assert [s.organ for s in segment.steps] == ["hub", "cortex"]


@pytest.mark.asyncio
async def test_failed_publish_restores_the_batch_and_success_counts_self() -> None:
    rollup = TrafficRollupAccumulator(node="athena", started_at_epoch=None)
    rec = TractRecorder(idle_sec=120.0)
    rec.observe(correlation_id=PATH_ID, organ="hub", channel="orion:a", node="athena", now_epoch=T0)
    rec.observe(correlation_id=PATH_ID, organ="mind", channel="orion:b", node="athena", now_epoch=T0 + 1)
    pending = deque(rec.flush_shutdown(T0 + 1))
    bus = MagicMock()
    bus.publish = AsyncMock(side_effect=ConnectionError("bus down"))

    assert await _publish_one_tract_batch(bus, pending, rollup) is False
    assert len(pending) == 1
    assert rollup.flush_closed(T0 + 300) == []

    bus.publish = AsyncMock()
    assert await _publish_one_tract_batch(bus, pending, rollup) is True
    assert len(pending) == 0
    channel, envelope = bus.publish.await_args.args
    assert channel == BUS_TRACT_CHANNEL
    assert envelope.kind == BUS_TRACT_BATCH_KIND
    assert str(envelope.id) != PATH_ID
    assert str(envelope.correlation_id) != PATH_ID
    assert envelope.payload["tracts"][0]["correlation_id"] == PATH_ID
    assert str(envelope.id) == envelope.payload["batch_id"]
    OrionBusAsync(url="redis://unused:6379/0", enabled=True)._validate_payload(BUS_TRACT_CHANNEL, envelope)
    # The count uses wall clock, not the path's old timestamp.
    [event] = rollup.flush_closed(time.time() + 400)
    assert event.self_published == 1
    assert event.message_count == 0


@pytest.mark.asyncio
async def test_shutdown_drain_publishes_a_live_path() -> None:
    rec = TractRecorder(idle_sec=120.0)
    rec.observe(correlation_id="live", organ="hub", channel="orion:a", node="athena", now_epoch=T0)
    rec.observe(correlation_id="live", organ="mind", channel="orion:b", node="athena", now_epoch=T0 + 1)
    bus = MagicMock()
    bus.publish = AsyncMock()
    await _drain_tracts(bus, rec, None, deque())
    assert bus.publish.await_count == 1
    tracts = bus.publish.await_args.args[1].payload["tracts"]
    assert tracts[0]["closed_by"] == "shutdown"
    assert len(tracts[0]["steps"]) <= TRACT_BATCH_LIMIT


def test_stop_signal_cancels_the_mirror_task() -> None:
    loop = MagicMock()
    task = MagicMock()
    task.done.return_value = False
    install_mirror_stop(task, loop)
    sigs = [call.args[0] for call in loop.add_signal_handler.call_args_list]
    assert signal.SIGTERM in sigs
    assert signal.SIGINT in sigs
    handler = loop.add_signal_handler.call_args_list[0].args[1]
    handler()
    task.cancel.assert_called_once()
    task.done.return_value = True
    handler()
    task.cancel.assert_called_once()


def test_tract_envelope_id_is_the_batch_id() -> None:
    from datetime import datetime, timezone

    from orion.schemas.bus_traffic import BusTractBatchV1, BusTractStepV1, BusTractV1

    started = datetime.fromtimestamp(T0, tz=timezone.utc)
    tract = BusTractV1(
        correlation_id="c1",
        segment_started_at=started,
        ended_at=started,
        closed_by="idle",
        steps=[
            BusTractStepV1(organ="hub", channel="orion:a", offset_ms=0),
            BusTractStepV1(organ="mind", channel="orion:b", offset_ms=10),
        ],
        step_count=2,
        organ_count=2,
    )
    batch = BusTractBatchV1(batch_id="7d6c1f0e-0000-4000-8000-0000000000aa", node="athena", tracts=[tract])
    env = _tract_envelope(batch)
    assert str(env.id) == batch.batch_id
    assert str(env.correlation_id) == batch.batch_id
