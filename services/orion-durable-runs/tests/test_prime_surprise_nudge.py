"""The message that a surprise was stored (app/prime_presence.py SurpriseNudge, issue #5156 B5)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

from app.prime_presence import SurpriseNudge
from orion.core.bus.bus_schemas import ServiceRef
from orion.prime.hunger import SURPRISE_BAR_FLOOR
from orion.schemas.presence import TEMPORAL_SURPRISE_CHANNEL, TemporalSurpriseV1

NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)


class Bus:
    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    async def publish(self, channel, env):
        if self.fail:
            raise ConnectionError("down")
        self.sent.append((channel, env))


def event(eid, nats):
    return SimpleNamespace(event_id=eid, payload={} if nats is None else {"surprise_nats": nats})


def run(events, counted, bus):
    reads = []

    async def ids():
        reads.append(1)
        if isinstance(counted, Exception):
            raise counted
        return counted

    async def go():
        n = SurpriseNudge(ids, lambda: bus, lambda: ServiceRef(name="orion-durable-runs"))
        n.committed(events, NOW)
        await asyncio.gather(*n._tasks)
        return n
    return asyncio.run(go()), reads


def test_one_message_for_a_commit_with_only_what_hunger_counts():
    bus, high = Bus(), SURPRISE_BAR_FLOOR + 1
    n, _ = run([event("a", high), event("own", high), event("low", 0.1), event("none", None)], ["a", "low", "older"], bus)
    ((channel, env),) = bus.sent
    assert channel == TEMPORAL_SURPRISE_CHANNEL and TemporalSurpriseV1.model_validate(env.payload).event_ids == ["a"]
    assert n.sent == 1


def test_a_commit_with_no_surprise_reads_nothing_and_sends_nothing():
    bus = Bus()
    _, reads = run([event("low", 0.1), event("none", None)], ["low"], bus)
    assert not reads and not bus.sent


def test_a_failed_read_or_a_dead_bus_never_reaches_the_chronicle():
    for counted, bus in ((RuntimeError("db"), Bus()), (["a"], Bus(fail=True)), (["a"], None)):
        n, _ = run([event("a", SURPRISE_BAR_FLOOR + 1)], counted, bus)
        assert n.sent == 0
