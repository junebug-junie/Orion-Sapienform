"""The mark on every message of a turn that is not kept, from the first request to the last answer."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage, ChatRequestPayload, Envelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, Hunter, Rabbit
from orion.core.bus.codec import OrionCodec
from orion.core.bus.not_kept import is_marked, keeping_nothing, marked


def env(**more) -> BaseEnvelope:
    return BaseEnvelope(kind="x", source=ServiceRef(name="t"), payload={"text": "WORDS"}, **more)


def a_bus(sent: list) -> OrionBusAsync:
    bus = OrionBusAsync("redis://nowhere", enforce_catalog=False)

    class Redis:
        async def publish(self, channel, data):
            sent.append((channel, OrionCodec().decode(data).envelope))

    bus._redis, bus.track_velocity = Redis(), False
    return bus


@pytest.mark.asyncio
async def test_what_is_sent_in_such_a_turn_is_marked_and_nothing_else_is():
    sent: list = []
    bus, chosen = a_bus(sent), []
    typed = Envelope[ChatRequestPayload](kind="llm.chat.request", source=ServiceRef(name="t"),
                                         payload=ChatRequestPayload(messages=[LLMMessage(content="hi")]))
    await bus.publish("orion:a", env())
    with keeping_nothing(lambda: bool(chosen)):
        await bus.publish("orion:b", env(trace={"trace_id": "1"}))
        chosen.append("the choice was made while the turn ran")
        await bus.publish("orion:c", env(trace={"trace_id": "1"}))
        await asyncio.create_task(bus.publish("orion:d", typed))
        await bus.publish("orion:e", env().model_dump(by_alias=True, mode="json"))
    await bus.publish("orion:f", env())
    assert [(c, is_marked(e.trace)) for c, e in sent] == [
        ("orion:a", False), ("orion:b", False), ("orion:c", True), ("orion:d", True), ("orion:e", True), ("orion:f", False)]
    assert sent[2][1].trace["trace_id"] == "1" and sent[2][1].payload == {"text": "WORDS"}, "it still arrives whole"


@pytest.mark.asyncio
@pytest.mark.parametrize("not_kept", [False, True])
async def test_a_service_answers_and_asks_on_under_the_mark_it_got(not_kept):
    """Rabbit (cortex-exec, the gateway): its own requests, its answer and its error say it too."""
    sent: list = []
    cfg = ChassisConfig(service_name="t", service_version="0", node_name="n", bus_url="redis://nowhere", bus_enabled=False)
    with keeping_nothing(not_kept):
        came = marked(env(reply_to="orion:back"))

    async def handler(e):
        await rabbit.bus.publish("orion:asked", env())
        return env()

    rabbit = Rabbit(cfg, request_channel="orion:in", handler=handler)
    rabbit.bus = a_bus(sent)
    await rabbit._handle_decoded_envelope(channel="orion:in", env=came)
    await rabbit._publish_error(ValueError("WORDS"), when="rabbit.handle", env=came)
    assert [is_marked(e.trace) for _c, e in sent] == [not_kept] * 3
    await rabbit.bus.publish("orion:other", env())
    assert not is_marked(sent[-1][1].trace)


@pytest.mark.asyncio
@pytest.mark.parametrize("at_once", [False, True])
async def test_so_does_a_listener(at_once):
    sent, came = [], []
    cfg = ChassisConfig(service_name="t", service_version="0", node_name="n", bus_url="redis://nowhere", bus_enabled=True)
    with keeping_nothing():
        first = OrionCodec().encode(marked(env()))
    messages = [{"channel": b"orion:in", "data": first}, {"channel": b"orion:in", "data": OrionCodec().encode(env())}]

    async def handler(e):
        came.append(1)
        await hunter.bus.publish("orion:asked", env())
        if len(came) == 2:
            hunter._stop.set()

    hunter = Hunter(cfg, patterns=["orion:in"], handler=handler, concurrent_handlers=at_once)
    hunter.bus = a_bus(sent)

    class Sub:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

    async def iterate(_pubsub, **_k):
        for m in messages:
            yield m
        while not hunter._stop.is_set():
            await asyncio.sleep(0)

    hunter.bus.subscribe = lambda *a, **k: Sub()
    hunter.bus.iter_messages = iterate
    await asyncio.wait_for(hunter._run(), 5)
    assert [is_marked(e.trace) for _c, e in sent] == [True, False]
