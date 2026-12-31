from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.vision.room_arrival import room_arrival_gate, room_arrival_event_id


T0 = datetime(2026, 12, 7, 20, 0, 0, tzinfo=timezone.utc)
ABSENT_END = T0 - timedelta(minutes=15)


def test_fires_once_for_a_long_absence_and_sixty_seconds_seen() -> None:
    confirmed = T0 + timedelta(seconds=60)
    v = room_arrival_gate(
        stream_id="cam0",
        from_state="absent",
        to_state="present",
        appeared_at=T0,
        confirmed_at=confirmed,
        last_absent_ended_at=ABSENT_END,
    )
    assert v.fired and v.event_id
    again = room_arrival_gate(
        stream_id="cam0",
        from_state="absent",
        to_state="present",
        appeared_at=T0,
        confirmed_at=confirmed + timedelta(seconds=30),
        last_absent_ended_at=ABSENT_END,
        already_fired_event_ids=[v.event_id],
    )
    assert not again.fired and again.reason == "already_fired"


def test_already_fired_is_stable_id() -> None:
    eid = room_arrival_event_id("cam0", T0)
    assert eid == room_arrival_event_id("cam0", T0)