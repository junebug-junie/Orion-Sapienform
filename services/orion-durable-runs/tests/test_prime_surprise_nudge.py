"""The message that a surprise was stored (app/prime_presence.py SurpriseNudge, issue #5156 B5)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

from app.prime_presence import PresenceRecorder, SurpriseNudge, record_reads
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
        if n._task:
            await n._task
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


def test_a_catch_up_of_many_windows_is_one_read_and_an_id_is_sent_once():
    bus, high, reads = Bus(), SURPRISE_BAR_FLOOR + 1, []

    async def ids():
        reads.append(1)
        await asyncio.sleep(0)
        return ["a", "b"]

    async def go():
        n = SurpriseNudge(ids, lambda: bus, lambda: ServiceRef(name="orion-durable-runs"))
        for _ in range(40):
            n.committed([event("a", high)], NOW)
        n.committed([event("b", high)], NOW)
        await n._task
        n.committed([event("a", high)], NOW)     # a chronicle reset commits old rows again
        assert n._task.done() and not n._pending
    asyncio.run(go())
    assert len(reads) == 1 and len(bus.sent) == 1


def test_storing_the_wait_never_holds_primes_read():
    class Hangs:
        def connection(self):
            return self

        async def __aenter__(self):
            await asyncio.sleep(60)

        async def __aexit__(self, *a):
            return False

    async def go():
        t = asyncio.get_running_loop().time()
        await record_reads(Hangs(), ["a"], read_at=NOW, due_at=NOW)
        return asyncio.get_running_loop().time() - t
    assert asyncio.run(go()) < 3


def test_a_saved_presence_this_version_cannot_read_is_an_error_in_health():
    class R:
        async def get(self, key):
            return '{"presence": "new_word"}'
    rec = PresenceRecorder(None, lambda: R())
    assert asyncio.run(rec.look()) == 0 and "does not know" in rec.health()["last_error"]
