from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from orion.schemas.vision import RoomArrivalEventV1
from orion.substrate.room_attention import RoomAttentionState

NOW = datetime(2026, 12, 7, 20, 0, 0, tzinfo=timezone.utc).timestamp()


def _event(eid: str = "ev-1") -> RoomArrivalEventV1:
    t = datetime.fromtimestamp(NOW, tz=timezone.utc)
    return RoomArrivalEventV1(
        event_id=eid,
        stream_id="cam0",
        appeared_at=t - __import__("datetime").timedelta(minutes=2),
        confirmed_at=t,
        absent_before_sec=600.0,
        correlation_id="00000000-0000-4000-8000-000000000001",
    )


def test_accept_holds_and_fades() -> None:
    state = RoomAttentionState()
    assert state.accept(_event(), now_epoch=NOW)
    value, live = state.held_reading(NOW)
    assert value == 1.0 and len(live) == 1
    assert not state.accept(_event(), now_epoch=NOW + 1)


def test_camera_blind_not_visible() -> None:
    state = RoomAttentionState()
    assert not state.room_visible(["cam0"], NOW, max_age_sec=180.0)
    state.frame_seen("cam0", NOW)
    assert state.room_visible(["cam0"], NOW + 10, max_age_sec=180.0)