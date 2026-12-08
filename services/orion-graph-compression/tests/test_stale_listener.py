"""The stale listener must attach to the channel and enqueue a mark.

OrionBusAsync.subscribe takes channel names and yields a pubsub. The old call
passed the handler as a second argument, so the subscription never attached
(issue #4623).
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager


class _Payload:
    def __init__(self, payload):
        self.payload = payload


class _Decoded:
    def __init__(self, ok, envelope=None):
        self.ok = ok
        self.envelope = envelope


class _Codec:
    def decode(self, data):
        if data == b"bad":
            return _Decoded(False)
        return _Decoded(True, _Payload(json.loads(data)))


class _Bus:
    def __init__(self, messages, *, fail_once: bool = False):
        self.messages = list(messages)
        self.codec = _Codec()
        self.subscribed: list[tuple] = []
        self.fail_once = fail_once
        self._failed = False

    @asynccontextmanager
    async def subscribe(self, *channels, patterns: bool = False):
        assert all(isinstance(ch, str) for ch in channels), channels
        self.subscribed.append(channels)
        if self.fail_once and not self._failed:
            self._failed = True
            raise ConnectionError("socket dropped")
        yield object()

    async def iter_messages(self, _pubsub):
        while self.messages:
            yield self.messages.pop(0)
        await asyncio.Event().wait()


class _Store:
    def __init__(self):
        self.calls = []
        self.ready = asyncio.Event()

    def enqueue_stale(self, **kwargs):
        self.calls.append(kwargs)
        self.ready.set()


def _run(bus, store):
    async def go():
        task = asyncio.create_task(run_stale_listener(
            bus=bus, store=store, channel_stale="orion:graph:compression:stale"))
        await asyncio.wait_for(store.ready.wait(), timeout=2)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    import app.stale_listener as listener
    listener.RECONNECT_SLEEP_S = 0
    from app.stale_listener import run_stale_listener
    asyncio.run(go())


def test_a_stale_mark_is_enqueued_and_the_handler_is_not_a_channel():
    store = _Store()
    body = json.dumps({"scope": "episodic", "region_id": "region-1", "reason": "triples_written"}).encode()
    bus = _Bus([{"data": b"bad"}, {"data": body}])
    _run(bus, store)
    assert bus.subscribed == [("orion:graph:compression:stale",)]
    assert store.calls == [{
        "scope": "episodic",
        "region_id": "region-1",
        "reason": "triples_written",
    }]


def test_a_dropped_socket_resubscribes_and_the_next_mark_lands():
    store = _Store()
    body = json.dumps({"scope": "substrate", "region_id": None, "reason": "explicit_stale_mark"}).encode()
    bus = _Bus([{"data": body}], fail_once=True)
    _run(bus, store)
    assert len(bus.subscribed) == 2
    assert store.calls == [{
        "scope": "substrate",
        "region_id": None,
        "reason": "explicit_stale_mark",
    }]


def test_a_mark_without_a_reason_uses_the_default():
    store = _Store()
    body = json.dumps({"scope": "episodic"}).encode()
    bus = _Bus([{"data": body}])
    _run(bus, store)
    assert store.calls == [{
        "scope": "episodic",
        "region_id": None,
        "reason": "explicit_stale_mark",
    }]
