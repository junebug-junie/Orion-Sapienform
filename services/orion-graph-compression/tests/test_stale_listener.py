"""The stale listener must attach to the channel and enqueue a valid mark.

OrionBusAsync.subscribe takes channel names and yields a pubsub. The old call
passed the handler as a second argument, so the subscription never attached
(issue #4623). These tests drive the real run_subscription loop and the real
OrionCodec with a real CompressionStalenessMarkV1 envelope. Only Redis is fake.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools

import app.stale_listener as listener
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.core.bus.resilience import run_subscription as _real_run_subscription
from orion.schemas.graph_compression import CompressionStalenessMarkV1

CHANNEL = "orion:graph:compression:stale"


def _wire(payload) -> bytes:
    env = BaseEnvelope(
        kind="graph.compression.stale.v1",
        source=ServiceRef(name="test-producer", version="0"),
        payload=payload,
    )
    return OrionCodec().encode(env)


def _mark(**kw) -> bytes:
    base = {"scope": "episodic", "region_id": "region-1", "reason": "triples_written",
            "source_service": "orion-test", "ts": 1765170000.0}
    base.update(kw)
    return _wire(CompressionStalenessMarkV1(**base).model_dump(mode="json"))


class _PubSub:
    def __init__(self, script):
        self._script = list(script)

    async def get_message(self, ignore_subscribe_messages=True, timeout=1.0):
        if not self._script:
            await asyncio.sleep(0.01)
            return None
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return {"type": "message", "data": item}


class _Bus:
    """Each entry in sessions is one subscribe: an exception or a message script."""

    def __init__(self, *sessions):
        self.codec = OrionCodec()
        self.subscribe_calls = []
        self._sessions = list(sessions)

    def subscribe(self, *channels, patterns=False):
        bus = self

        @contextlib.asynccontextmanager
        async def _cm():
            assert all(isinstance(ch, str) for ch in channels), channels
            bus.subscribe_calls.append(channels)
            session = bus._sessions.pop(0) if bus._sessions else []
            if isinstance(session, BaseException):
                raise session
            yield _PubSub(session)

        return _cm()


class _Store:
    def __init__(self):
        self.calls = []

    def enqueue_stale(self, **kwargs):
        self.calls.append(kwargs)


def _run(monkeypatch, bus, store, want_calls):
    monkeypatch.setattr(
        listener, "run_subscription",
        functools.partial(_real_run_subscription, max_backoff_sec=0.01),
    )

    async def go():
        task = asyncio.create_task(
            listener.run_stale_listener(bus=bus, store=store, channel_stale=CHANNEL))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while len(store.calls) < want_calls:
            assert loop.time() < deadline, store.calls
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # let any extra message land
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())


def test_a_real_mark_envelope_is_enqueued_and_the_handler_is_not_a_channel(monkeypatch):
    store = _Store()
    bus = _Bus([b"not json", _mark()])
    _run(monkeypatch, bus, store, 1)
    assert bus.subscribe_calls == [(CHANNEL,)]
    assert store.calls == [{"scope": "episodic", "region_id": "region-1", "reason": "triples_written"}]


def test_a_dropped_socket_resubscribes_and_the_next_mark_lands(monkeypatch):
    store = _Store()
    bus = _Bus(ConnectionError("socket dropped"), [_mark(scope="substrate", region_id=None)])
    _run(monkeypatch, bus, store, 1)
    assert len(bus.subscribe_calls) == 2
    assert store.calls == [{"scope": "substrate", "region_id": None, "reason": "triples_written"}]


def test_a_mark_missing_required_fields_is_dropped_not_defaulted(monkeypatch):
    store = _Store()
    no_reason = _wire({"scope": "episodic", "source_service": "orion-test", "ts": 1.0})
    no_source = _wire({"scope": "episodic", "reason": "x", "ts": 1.0})
    bus = _Bus([no_reason, no_source, _mark(region_id="region-2")])
    _run(monkeypatch, bus, store, 1)
    assert store.calls == [{"scope": "episodic", "region_id": "region-2", "reason": "triples_written"}]
