from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from orion.core.bus import resilience
from orion.schemas.attention_candidate import ROOM_ARRIVAL_NODE_ID

NOW = datetime.now(timezone.utc).replace(microsecond=0)


def _worker(**kw):
    from app.worker import BiometricsSubstrateWorker

    base = dict(
        room_attention_enabled=True,
        room_events_channel="orion:vision:room:events",
        room_attention_tick_interval_sec=30.0,
        room_camera_up_max_age_sec=180.0,
        room_attention_stream_ids="cam0",
    )
    base.update(kw)
    w = object.__new__(BiometricsSubstrateWorker)
    w._settings = SimpleNamespace(**base)
    w._store = SimpleNamespace()
    w.writes = []
    w._write_signal_node = lambda **node: w.writes.append(node)
    return w


def _payload(eid: str = "ev-room-1"):
    t = NOW.isoformat()
    return {
        "event_id": eid,
        "stream_id": "cam0",
        "appeared_at": t,
        "confirmed_at": t,
        "absent_before_sec": 600.0,
        "correlation_id": "9f1c0e7a-0000-4000-8000-000000000002",
        "evidence_refs": [],
    }


@pytest.fixture
def listener_up(monkeypatch):
    monkeypatch.setattr(resilience, "_SUBSCRIPTION_STATES", {})
    resilience._SUBSCRIPTION_STATES["substrate_room_events_listener"] = resilience.SubscriptionState(
        name="substrate_room_events_listener", channel="orion:vision:room:events", subscribed=True
    )


def test_accept_writes_node(listener_up) -> None:
    w = _worker()
    w._room_state().frame_seen("cam0", NOW.timestamp())
    w._process_room_event(_payload(), now=NOW)
    assert w.writes and w.writes[0]["node_id"] == ROOM_ARRIVAL_NODE_ID
    assert w.writes[0]["reducer_key"] == "room_attention"