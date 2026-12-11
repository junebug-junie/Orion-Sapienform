"""Thought-path recorder: a segment exists only after a cross-organ hop."""
from __future__ import annotations

from collections import deque

from app.tract_recorder import (
    TractRecorder,
    enqueue_segments,
    restore_batch,
    take_batch,
)
from orion.schemas.bus_traffic import BUS_TRACT_CHANNEL


def _rec(**kwargs) -> TractRecorder:
    return TractRecorder(idle_sec=120.0, max_steps=200, **kwargs)


def _see(rec: TractRecorder, cid: str, organ: str, channel: str, t: float, node: str = "athena") -> None:
    rec.observe(correlation_id=cid, organ=organ, channel=channel, node=node, now_epoch=t)


def test_one_organ_never_becomes_a_segment() -> None:
    rec = _rec()
    _see(rec, "c1", "hub", "orion:chat", 0.0)
    _see(rec, "c1", "hub", "orion:chat", 10.0)
    assert rec.sweep(130.0) == []
    assert len(rec) == 0


def test_cross_organ_hop_closes_after_idle_with_both_steps() -> None:
    rec = _rec()
    _see(rec, "c1", "hub", "orion:chat", 1_000.0)
    _see(rec, "c1", "cortex", "orion:exec", 1_001.5)
    assert rec.sweep(1_050.0) == []
    [segment] = rec.sweep(1_001.5 + 120.0)
    assert segment.closed_by == "idle"
    assert segment.correlation_id == "c1"
    assert segment.step_count == 2
    assert segment.organ_count == 2
    assert segment.truncated is False
    assert [(s.organ, s.channel, s.offset_ms) for s in segment.steps] == [
        ("hub", "orion:chat", 0),
        ("cortex", "orion:exec", 1500),
    ]


def test_same_organ_channel_change_before_the_hop_is_kept() -> None:
    rec = _rec()
    _see(rec, "c1", "hub", "orion:a", 0.0)
    _see(rec, "c1", "hub", "orion:b", 1.0)
    _see(rec, "c1", "mind", "orion:c", 2.0)
    [segment] = rec.sweep(200.0)
    assert [s.channel for s in segment.steps] == ["orion:a", "orion:b", "orion:c"]
    assert segment.step_count == 3


def test_same_organ_steps_between_first_and_latest_are_counted() -> None:
    rec = _rec()
    _see(rec, "c1", "hub", "orion:a", 0.0)
    _see(rec, "c1", "hub", "orion:b", 1.0)
    _see(rec, "c1", "hub", "orion:c", 2.0)
    _see(rec, "c1", "mind", "orion:d", 3.0)
    [segment] = rec.sweep(200.0)
    assert [s.channel for s in segment.steps] == ["orion:a", "orion:c", "orion:d"]
    assert segment.step_count == 4
    assert segment.truncated is True
    assert segment.organ_count == 2


def test_repeat_of_the_same_pair_does_not_add_a_step() -> None:
    rec = _rec()
    _see(rec, "c1", "hub", "orion:a", 0.0)
    _see(rec, "c1", "mind", "orion:b", 1.0)
    _see(rec, "c1", "mind", "orion:b", 50.0)
    [segment] = rec.sweep(50.0 + 120.0)
    assert segment.step_count == 2
    assert segment.steps[-1].offset_ms == 50_000


def test_quiet_gap_starts_a_new_segment() -> None:
    rec = _rec()
    _see(rec, "c1", "hub", "orion:a", 0.0)
    _see(rec, "c1", "mind", "orion:b", 1.0)
    [first] = rec.sweep(121.0)
    _see(rec, "c1", "hub", "orion:a", 200.0)
    _see(rec, "c1", "exec", "orion:c", 201.0)
    [second] = rec.sweep(201.0 + 120.0)
    assert first.segment_started_at != second.segment_started_at
    assert second.steps[0].organ == "hub"
    assert second.steps[1].organ == "exec"


def test_cap_keeps_the_first_steps_and_the_last() -> None:
    rec = TractRecorder(idle_sec=120.0, max_steps=4)
    _see(rec, "c1", "o0", "ch0", 0.0)
    for i in range(1, 6):
        _see(rec, "c1", f"o{i}", f"ch{i}", float(i))
    [segment] = rec.flush_shutdown(10.0)
    assert segment.truncated is True
    assert segment.step_count == 6
    assert segment.organ_count == 6
    assert [s.organ for s in segment.steps] == ["o0", "o1", "o2", "o5"]
    assert len(segment.steps) == 4


def test_shutdown_flushes_a_live_segment_and_drops_a_single_organ() -> None:
    rec = _rec()
    _see(rec, "live", "hub", "orion:a", 0.0)
    _see(rec, "live", "mind", "orion:b", 1.0)
    _see(rec, "solo", "hub", "orion:a", 1.0)
    closed = rec.flush_shutdown(5.0)
    assert [s.correlation_id for s in closed] == ["live"]
    assert closed[0].closed_by == "shutdown"
    assert rec.sweep(10_000.0) == []


def test_tract_channel_and_missing_id_are_ignored() -> None:
    rec = _rec()
    rec.observe(correlation_id="c1", organ="hub", channel=BUS_TRACT_CHANNEL, node="athena", now_epoch=0.0)
    rec.observe(correlation_id=None, organ="hub", channel="orion:a", node="athena", now_epoch=0.0)
    rec.observe(correlation_id="", organ="hub", channel="orion:a", node="athena", now_epoch=0.0)
    assert len(rec) == 0


def test_full_queue_drops_the_oldest() -> None:
    rec = _rec()
    pending = deque()
    segments = []
    for i in range(3):
        _see(rec, f"c{i}", "hub", "orion:a", float(i))
        _see(rec, f"c{i}", "mind", "orion:b", float(i) + 0.5)
        segments.extend(rec.sweep(float(i) + 0.5 + 120.0))
    assert len(segments) == 3
    dropped = enqueue_segments(pending, segments, maxlen=2)
    assert dropped == 1
    assert [s.correlation_id for s in pending] == ["c1", "c2"]
    batch = take_batch(pending, limit=500)
    assert [s.correlation_id for s in batch] == ["c1", "c2"]
    restore_batch(pending, batch)
    assert [s.correlation_id for s in pending] == ["c1", "c2"]
