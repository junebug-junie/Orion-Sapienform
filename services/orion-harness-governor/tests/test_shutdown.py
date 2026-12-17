"""A governor restart cuts running turns at once and tells their callers.

Live 2026-12-17: a pull sat 909 s while the old governor waited on an agent turn. A cut turn that
says nothing is no better: Hub then waits out its own 8300 s timeout for the reply."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import bus_listener, main
from test_interrupted_resumable import _request

SERVICE = Path(__file__).resolve().parents[1]
CORR = "00000000-0000-4000-8000-00000000000"


class _Bus:
    """Hands out request dicts per channel and records what is published."""

    enabled = True

    def __init__(self) -> None:
        self.queues: dict[str, asyncio.Queue] = {}
        self.published: list[tuple[str, dict]] = []
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, error=None, envelope=data))

    def queue(self, channel: str) -> asyncio.Queue:
        return self.queues.setdefault(channel, asyncio.Queue())

    async def connect(self) -> None: ...
    async def close(self) -> None: ...

    async def publish(self, channel, envelope) -> None:
        self.published.append((channel, envelope.payload))

    def replies(self, channel: str) -> list[dict]:
        return [p for c, p in self.published if c == channel]

    @asynccontextmanager
    async def subscribe(self, channel: str):
        queue = self.queue(channel)

        async def get_message(ignore_subscribe_messages=True, timeout=0.0):
            try:
                return await asyncio.wait_for(queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                return None

        yield SimpleNamespace(get_message=get_message)


def _msg(n: int, resume_key: str | None = None) -> dict:
    payload = _request(resume_key).model_copy(update={"correlation_id": f"{CORR}{n}"}).model_dump(mode="json")
    return {"type": "message", "data": SimpleNamespace(
        payload=payload, reply_to=f"reply:{n}", kind="harness.run.request.v1",
        correlation_id=f"{CORR}{n}", causality_chain=[])}


@pytest.fixture
def running(monkeypatch):
    """A handler that starts and never finishes; the event says it started."""
    started = asyncio.Event()

    async def hang(*_a, **_k):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(bus_listener, "handle_harness_run_request", hang)
    monkeypatch.setattr(bus_listener, "_collect_turn_end_review", AsyncMock())
    monkeypatch.setattr(bus_listener.settings, "orion_bus_enabled", True)
    monkeypatch.setattr(bus_listener.settings, "orion_harness_governor_enabled", True)
    return started


async def _stop_with(bus, started, *messages) -> None:
    stop = asyncio.Event()
    worker = asyncio.create_task(bus_listener.run_bus_worker("ch", stop, lane="agent", bus=bus))
    for message in messages:
        await bus.queue("ch").put(message)
    await asyncio.wait_for(started.wait(), 2)
    while bus.queue("ch").qsize():
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    stop.set()
    await asyncio.wait_for(worker, 3)


@pytest.mark.asyncio
async def test_every_cut_turn_gets_one_failed_reply_even_one_still_queued(running):
    bus = _Bus()
    await _stop_with(bus, running, _msg(1, resume_key="run-1"), _msg(2))
    first, second = bus.replies("reply:1"), bus.replies("reply:2")
    assert len(first) == len(second) == 1
    assert first[0]["grounding_status"] == "interrupted_resumable"
    assert second[0]["grounding_status"] == "governor_restart_cut"
    assert {r["compliance_verdict"] for r in first + second} == {"failed"}


@pytest.mark.asyncio
async def test_a_turn_already_answered_gets_no_second_reply(running, monkeypatch):
    bus = _Bus()

    async def answered_then_busy(bus_, request, *, reply_to, correlation_id, causality_chain):
        run = bus_listener.HarnessRunV1(correlation_id=correlation_id, final_text="done", finalize_ran=True,
                                        step_count=1, compliance_verdict="completed", grounding_status="grounded")
        await bus_listener._reply_and_artifact(bus_, run, reply_to=reply_to, corr=correlation_id, causality=[])
        running.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(bus_listener, "handle_harness_run_request", answered_then_busy)
    await _stop_with(bus, running, _msg(1))
    assert [r["final_text"] for r in bus.replies("reply:1")] == ["done"]


@pytest.mark.asyncio
async def test_a_cancel_landing_on_the_reply_publish_sends_no_second_reply(running, monkeypatch):
    # Orion's review, PR #5364: the reply is out, the cancel lands on its await, and the cut-turn
    # pass must still see the turn as answered.
    class _SlowReplyBus(_Bus):
        async def publish(self, channel, envelope) -> None:
            await super().publish(channel, envelope)
            if channel == "reply:1":
                running.set()
                await asyncio.Event().wait()

    bus = _SlowReplyBus()

    async def answer(bus_, request, *, reply_to, correlation_id, causality_chain):
        run = bus_listener.HarnessRunV1(correlation_id=correlation_id, final_text="done", finalize_ran=True,
                                        step_count=1, compliance_verdict="completed", grounding_status="grounded")
        await bus_listener._reply_and_artifact(bus_, run, reply_to=reply_to, corr=correlation_id, causality=[])

    monkeypatch.setattr(bus_listener, "handle_harness_run_request", answer)
    await _stop_with(bus, running, _msg(1))
    assert [r["final_text"] for r in bus.replies("reply:1")] == ["done"]


@pytest.mark.asyncio
async def test_a_cut_reply_claims_no_recall(running):
    bus = _Bus()
    await _stop_with(bus, running, _msg(1))
    (reply,) = bus.replies("reply:1")
    assert not reply.get("recall_debug") and not reply.get("memory_digest")


@pytest.mark.asyncio
async def test_the_service_stops_in_seconds_with_a_turn_in_flight(running, monkeypatch):
    """Through main.lifespan, where the 900 s drain budget used to be passed in."""
    bus = _Bus()

    async def idle(stop):
        await stop.wait()

    monkeypatch.setattr(main, "OrionBusAsync", lambda **_k: bus)
    monkeypatch.setattr(main, "build_rpc_health_publisher",
                        lambda _g: SimpleNamespace(start=lambda: None, stop=AsyncMock()))
    monkeypatch.setattr(main, "build_heartbeat_chassis", AsyncMock)
    for name in ("run_cancel_worker", "run_claude_tools_worker", "run_sandbox_sync_loop"):
        monkeypatch.setattr(main, name, idle)
    monkeypatch.setattr(main.settings, "harness_fcc_chat_warm_pool_enabled", False)
    await bus.queue(main.settings.channel_harness_run_request_agent).put(_msg(1, resume_key="run-1"))
    async with main.lifespan(main.app):
        await asyncio.wait_for(running.wait(), 2)
        stopping = time.monotonic()
    assert time.monotonic() - stopping < 5
    assert len(bus.replies("reply:1")) == 1


def test_docker_kills_a_stuck_governor_within_30_seconds():
    assert "    stop_grace_period: 30s\n" in (SERVICE / "docker-compose.yml").read_text()
