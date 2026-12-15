from __future__ import annotations

import pytest

from orion.substrate.room_arrival_look_trigger import maybe_publish_room_arrival_look


class _Bus:
    def __init__(self) -> None:
        self.published = []

    async def publish(self, channel, env):
        self.published.append((channel, env))


@pytest.mark.asyncio
async def test_publish_once_per_event() -> None:
    bus = _Bus()
    looked: set[str] = set()

    def mark(eid: str) -> bool:
        if eid in looked:
            return False
        looked.add(eid)
        return True

    e1 = await maybe_publish_room_arrival_look(
        bus,
        channel="orion:vision:room:look:request",
        service_name="substrate",
        service_version="0",
        held_event_ids=["a1"],
        look_requested=looked,
        stream_id="cam0",
        mark_look_requested=mark,
    )
    e2 = await maybe_publish_room_arrival_look(
        bus,
        channel="orion:vision:room:look:request",
        service_name="substrate",
        service_version="0",
        held_event_ids=["a1"],
        look_requested=looked,
        stream_id="cam0",
        mark_look_requested=mark,
    )
    assert e1 == "a1"
    assert e2 is None
    assert len(bus.published) == 1