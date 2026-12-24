"""Two independent dispatch loops, one per compute lane, same handler code.

Confirmed live 2026-09-07: `run_bus_worker` was a single loop that processed
`orion:harness:run:request` messages one at a time, and both chat turns and
agent-lane turns (curiosity, Mode=Agent+Compute=Agent) published to that same
channel. A single 40-minute agent-lane run left a real chat turn waiting the
entire time. This split gives each lane its own channel and its own loop;
these tests pin (1) the settings default for the new channel, (2) that a
worker only ever reacts to the channel it was given, and (3) the actual
property the incident needed: one lane's slow turn does not delay the other's.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from app import bus_listener
from orion.llm.routes import DEEP_THINKER_FCC_MODEL_LABEL
from app.settings import HarnessGovernorSettings


def test_agent_lane_channel_default_and_distinct_from_chat_channel(monkeypatch) -> None:
    monkeypatch.delenv("CHANNEL_HARNESS_RUN_REQUEST_AGENT", raising=False)
    settings = HarnessGovernorSettings()
    assert settings.channel_harness_run_request_agent == "orion:harness:run:request:agent"
    assert settings.channel_harness_run_request_agent != settings.channel_harness_run_request


class _FakePubSub:
    """One message, then silence. `get_message` blocks out `timeout` on every
    later call so `run_bus_worker`'s loop idles realistically instead of
    busy-spinning, matching the real `redis.asyncio` PubSub contract closely
    enough for this test."""

    def __init__(self, channel: str, queue: "asyncio.Queue[dict] | None") -> None:
        self._channel = channel
        self._queue = queue

    async def get_message(self, ignore_subscribe_messages: bool = True, timeout: float = 0.0) -> dict | None:
        if self._queue is None:
            await asyncio.sleep(timeout)
            return None
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None


class _FakeBus:
    """Stands in for OrionBusAsync: one queue per channel, so a worker
    subscribed to channel A never sees a message queued for channel B."""

    def __init__(self, queues: dict[str, "asyncio.Queue[dict]"]) -> None:
        self._queues = queues
        self.codec = _PassthroughCodec()

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    @asynccontextmanager
    async def subscribe(self, channel: str):
        yield _FakePubSub(channel, self._queues.get(channel))


class _DecodedEnvelope:
    def __init__(self, payload: dict) -> None:
        self.ok = True
        self.error = None
        self.envelope = _Envelope(payload)


class _Envelope:
    def __init__(self, payload: dict) -> None:
        self.payload = payload


class _PassthroughCodec:
    """The messages this test enqueues already carry their intended payload
    directly (no real wire encoding needed) -- only `_handle_bus_message`'s
    caller (`run_bus_worker`) is under test here, not the codec."""

    def decode(self, data):  # noqa: ANN001 - test double
        return _DecodedEnvelope(data)


@pytest.mark.asyncio
async def test_worker_only_reacts_to_its_own_channel(monkeypatch) -> None:
    chat_queue: asyncio.Queue = asyncio.Queue()
    agent_queue: asyncio.Queue = asyncio.Queue()
    bus = _FakeBus({"chat:channel": chat_queue, "agent:channel": agent_queue})
    monkeypatch.setattr(bus_listener, "OrionBusAsync", lambda url: bus)
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)

    seen: list[tuple[str, dict]] = []

    async def _record(_bus, msg, **_kw) -> None:
        seen.append((msg["lane_marker"], msg))

    monkeypatch.setattr(bus_listener, "_handle_bus_message", _record)

    await agent_queue.put({"type": "message", "lane_marker": "agent"})
    stop_event = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.1)
        stop_event.set()

    await asyncio.gather(
        bus_listener.run_bus_worker("chat:channel", stop_event, lane="chat"),
        _stop_soon(),
    )

    assert seen == [], "a message queued for the agent channel must never reach the chat-channel worker"


@pytest.mark.asyncio
async def test_a_slow_agent_lane_turn_does_not_delay_the_chat_lane(monkeypatch) -> None:
    """The actual property the 2026-09-07 incident needed: two independent
    loops, so a long-running agent-lane turn cannot make a chat-lane turn
    wait behind it. Regression test for exactly that failure mode."""
    chat_queue: asyncio.Queue = asyncio.Queue()
    agent_queue: asyncio.Queue = asyncio.Queue()
    bus = _FakeBus({"chat:channel": chat_queue, "agent:channel": agent_queue})
    monkeypatch.setattr(bus_listener, "OrionBusAsync", lambda url: bus)
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)

    order: list[str] = []

    async def _handle(_bus, msg, **_kw) -> None:
        lane = msg["lane_marker"]
        if lane == "agent":
            # Stands in for curiosity's real 20-40 minute turn.
            await asyncio.sleep(0.3)
        order.append(lane)

    monkeypatch.setattr(bus_listener, "_handle_bus_message", _handle)

    await agent_queue.put({"type": "message", "lane_marker": "agent"})
    await asyncio.sleep(0.05)  # let the agent-lane worker pick it up first
    await chat_queue.put({"type": "message", "lane_marker": "chat"})

    stop_event = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.5)
        stop_event.set()

    await asyncio.gather(
        bus_listener.run_bus_worker("chat:channel", stop_event, lane="chat"),
        bus_listener.run_bus_worker("agent:channel", stop_event, lane="agent"),
        _stop_soon(),
    )

    # Chat finishes BEFORE the still-running agent-lane turn, even though the
    # agent-lane message arrived and started being handled first. On the old
    # single shared loop this would be impossible -- chat could not even be
    # read until the agent-lane turn's 0.3s "run" returned.
    assert order == ["chat", "agent"]


@pytest.mark.asyncio
async def test_lane_alone_resolves_the_correct_channel_with_no_explicit_channel(monkeypatch) -> None:
    """The real caller (main.py) never passes `channel` explicitly -- `lane`
    alone must resolve to the matching settings channel, so there is no way
    for the two to be handed a mismatched pair by hand."""
    monkeypatch.setattr(bus_listener.settings, "channel_harness_run_request", "chat:channel")
    monkeypatch.setattr(bus_listener.settings, "channel_harness_run_request_agent", "agent:channel")
    agent_queue: asyncio.Queue = asyncio.Queue()
    bus = _FakeBus({"agent:channel": agent_queue})
    monkeypatch.setattr(bus_listener, "OrionBusAsync", lambda url: bus)
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)

    seen: list[dict] = []

    async def _record(_bus, msg, **_kw) -> None:
        seen.append(msg)

    monkeypatch.setattr(bus_listener, "_handle_bus_message", _record)

    await agent_queue.put({"type": "message", "lane_marker": "agent"})
    stop_event = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.1)
        stop_event.set()

    # No `channel=` at all -- exactly how main.py calls this for real.
    await asyncio.gather(
        bus_listener.run_bus_worker(stop_event=stop_event, lane="agent"),
        _stop_soon(),
    )

    assert seen == [{"type": "message", "lane_marker": "agent"}]


@pytest.mark.asyncio
async def test_an_empty_agent_channel_refuses_to_start_rather_than_defaulting_to_chat(monkeypatch) -> None:
    """A blank CHANNEL_HARNESS_RUN_REQUEST_AGENT must never fall back to the
    chat channel -- that channel is single_consumer in channels.yaml, so a
    second worker silently subscribing to it would double-process every real
    chat turn. Regression test for exactly that `x or default` shape of bug."""
    monkeypatch.setattr(bus_listener.settings, "channel_harness_run_request_agent", "")
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)

    def _boom(url: str) -> None:
        raise AssertionError("must refuse before ever constructing a bus connection")

    monkeypatch.setattr(bus_listener, "OrionBusAsync", _boom)

    # Must return cleanly (not hang, not raise, and never touch the chat channel).
    await bus_listener.run_bus_worker(stop_event=asyncio.Event(), lane="agent")


@pytest.mark.asyncio
async def test_shared_bus_is_used_directly_and_never_closed_by_the_worker(monkeypatch) -> None:
    """main.py passes one connected OrionBusAsync to both lanes' loops so they
    share a command connection; the loop that didn't construct it must not be
    the one that tears it down out from under the other lane."""
    chat_queue: asyncio.Queue = asyncio.Queue()
    shared_bus = _FakeBus({"chat:channel": chat_queue})
    close_calls = 0
    orig_close = shared_bus.close

    async def _counting_close() -> None:
        nonlocal close_calls
        close_calls += 1
        await orig_close()

    shared_bus.close = _counting_close  # type: ignore[assignment]

    def _boom(url: str) -> None:
        raise AssertionError("a shared bus must not be reconstructed internally")

    monkeypatch.setattr(bus_listener, "OrionBusAsync", _boom)
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)
    monkeypatch.setattr(bus_listener, "_handle_bus_message", lambda *_a, **_k: None)

    stop_event = asyncio.Event()
    stop_event.set()  # loop body must exit almost immediately
    await bus_listener.run_bus_worker("chat:channel", stop_event, lane="chat", bus=shared_bus)

    assert close_calls == 0, "the worker does not own this bus and must not close it"


@pytest.mark.asyncio
async def test_admitted_lanes_share_intake_without_serializing_execution(monkeypatch):
    from orion.harness.tests.fixtures import make_thought
    from orion.schemas.cognition.answer_contract import AnswerContract
    from orion.schemas.context_exec import ContextExecPermissionV1
    from orion.schemas.gpu_pool import GpuLeaseRefV1
    from orion.schemas.harness_finalize import HarnessRunRequestV1
    queue = asyncio.Queue()
    bus = _FakeBus({"agent:channel": queue})
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)
    entered = set()
    both = asyncio.Event()
    release = asyncio.Event()
    async def handle(_bus, msg, **_kw):
        entered.add(msg["data"]["correlation_id"])
        if len(entered) == 2:
            both.set()
        await release.wait()
    monkeypatch.setattr(bus_listener, "_handle_bus_message", handle)
    for name, role in (("one", "agent"), ("two", "agent-gpu2")):
        hold = GpuLeaseRefV1(lease_id=name, generation=1, role=role, holder=f"durable-runs:{name}")
        request = HarnessRunRequestV1(correlation_id=name, thought_event=make_thought(), user_message="study",
            permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(), gpu_lease=hold)
        await queue.put({"type": "message", "data": request.model_dump(mode="json")})
    stop = asyncio.Event()
    task = asyncio.create_task(bus_listener.run_bus_worker("agent:channel", stop, lane="agent", bus=bus))
    try:
        await asyncio.wait_for(both.wait(), 1)
        assert entered == {"one", "two"}
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_hold_carrying_turns_are_admitted_and_deduped_like_durable_ones(monkeypatch):
    """Stage 4.4: a turn carrying only a GPU pool hold ref (gpu_lease) runs outside the legacy lock
    -- otherwise it would wait behind unrelated turns while its card sits reserved for it -- and a
    duplicate delivery of the same fenced turn does not start a second motor."""
    from orion.harness.tests.fixtures import make_thought
    from orion.schemas.cognition.answer_contract import AnswerContract
    from orion.schemas.context_exec import ContextExecPermissionV1
    from orion.schemas.gpu_pool import GpuLeaseRefV1
    from orion.schemas.harness_finalize import HarnessRunRequestV1
    queue = asyncio.Queue()
    bus = _FakeBus({"agent:channel": queue})
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)
    entered: list[str] = []
    both = asyncio.Event()
    release = asyncio.Event()

    async def handle(_bus, msg, **_kw):
        entered.append(msg["data"]["correlation_id"])
        if len(set(entered)) == 2:
            both.set()
        await release.wait()
    monkeypatch.setattr(bus_listener, "_handle_bus_message", handle)
    for name in ("one", "one", "two"):  # "one" delivered twice
        ref = GpuLeaseRefV1(lease_id=f"hold-{name}", generation=1, role="agent", holder=f"durable-runs:{name}")
        request = HarnessRunRequestV1(correlation_id=name, thought_event=make_thought(), user_message="study",
            permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(), gpu_lease=ref)
        await queue.put({"type": "message", "data": request.model_dump(mode="json")})
    stop = asyncio.Event()
    task = asyncio.create_task(bus_listener.run_bus_worker("agent:channel", stop, lane="agent", bus=bus))
    try:
        await asyncio.wait_for(both.wait(), 1)
        await asyncio.sleep(0.05)
        assert sorted(entered) == ["one", "two"]
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_deep_thinker_turn_and_a_chat_turn_run_at_the_same_time(monkeypatch) -> None:
    """Issue #5154: both arrive on the chat queue, but they use different machines. Two deep
    thinker turns still take turns: hecate has one slot."""
    queue: asyncio.Queue = asyncio.Queue()
    bus = _FakeBus({"chat:channel": queue})
    monkeypatch.setattr(bus_listener, "OrionBusAsync", lambda url: bus)
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)
    events: list[str] = []

    async def _handle(_bus, msg, **_kw) -> None:
        name = msg["data"]["name"]
        events.append(f"{name} start")
        await asyncio.sleep(0.2 if name.startswith("deep") else 0.02)
        events.append(f"{name} end")

    monkeypatch.setattr(bus_listener, "_handle_bus_message", _handle)
    for name, label in (("deep1", DEEP_THINKER_FCC_MODEL_LABEL), ("deep2", DEEP_THINKER_FCC_MODEL_LABEL),
                        ("chat1", "MODEL_SONNET"), ("chat2", None)):
        await queue.put({"type": "message", "data": {"name": name, "fcc_model_label": label}})

    stop_event = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.7)
        stop_event.set()

    await asyncio.gather(bus_listener.run_bus_worker("chat:channel", stop_event, lane="chat"), _stop_soon())

    assert events.index("chat2 end") < events.index("deep1 end")      # chat never waits for hecate
    assert events.index("deep1 end") < events.index("deep2 start")    # deep turns one at a time
    assert events.index("chat1 end") < events.index("chat2 start")    # chat turns as before
