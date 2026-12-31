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
        self.events: list[str] = []   # "unsubscribed:<channel>" and "publish:<channel>", in order
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, error=None, envelope=data))

    def queue(self, channel: str) -> asyncio.Queue:
        return self.queues.setdefault(channel, asyncio.Queue())

    async def connect(self) -> None: ...
    async def close(self) -> None: ...

    async def publish(self, channel, envelope) -> None:
        self.events.append(f"publish:{channel}")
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

        try:
            yield SimpleNamespace(get_message=get_message)
        finally:
            self.events.append(f"unsubscribed:{channel}")   # OrionBusAsync.subscribe's own exit


def _msg(n: int, resume_key: str | None = None) -> dict:
    payload = _request(resume_key).model_copy(update={"correlation_id": f"{CORR}{n}"}).model_dump(mode="json")
    return {"type": "message", "data": SimpleNamespace(
        payload=payload, reply_to=f"reply:{n}", kind="harness.run.request.v1",
        correlation_id=f"{CORR}{n}", causality_chain=[], trace=None)}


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
    assert first[0]["session_continuation"] == {
        "requested_session_id": None,
        "reported_session_id": None,
        "continued": False,
        "resume_requested": None,
        "result_is_error": None,
        "resume_key": "run-1",
        "generation": None,
        "reason": None,
        "resumes": None,
        "plan_session_id": None,
        "drives": None,
        "carry_chars": None,
    }
    assert second[0]["session_continuation"] is None


@pytest.mark.asyncio
async def test_a_turn_already_answered_gets_no_second_reply(running, monkeypatch):
    bus = _Bus()

    async def answered_then_busy(bus_, request, *, reply_to, correlation_id, causality_chain, **_extra):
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

    async def answer(bus_, request, *, reply_to, correlation_id, causality_chain, **_extra):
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


@pytest.mark.asyncio
async def test_the_request_channel_is_left_before_any_cut_reply(running):
    # Orion's review round 2, PR #5364: while the governor still listens on the request channel,
    # Hub's listener count reads "heard" and never resends. The lane's own subscription closes when
    # the stop flag is seen, before the cut replies and before the lifespan's later cleanup.
    bus = _Bus()
    await _stop_with(bus, running, _msg(1))
    assert bus.events.index("unsubscribed:ch") < bus.events.index("publish:reply:1")


@pytest.mark.asyncio
async def test_the_cut_reply_names_the_restart_as_its_stop_reason(running):
    from orion.harness.stop_reason import is_outside_stop

    bus = _Bus()
    await _stop_with(bus, running, _msg(1, resume_key="run-1"), _msg(2))
    for channel in ("reply:1", "reply:2"):
        (reply,) = bus.replies(channel)
        assert reply["stop_reason"] == "cancel:governor_restart" and is_outside_stop(reply["stop_reason"])


@pytest.mark.asyncio
async def test_one_reply_past_the_budget_does_not_hold_back_the_others(running, monkeypatch, caplog):
    class _OneStuckBus(_Bus):
        async def publish(self, channel, envelope) -> None:
            if channel == "reply:1":
                await asyncio.Event().wait()
            await super().publish(channel, envelope)

    monkeypatch.setattr(bus_listener, "CUT_REPLY_BUDGET_SEC", 0.2)
    bus = _OneStuckBus()
    stopping = time.monotonic()
    await _stop_with(bus, running, _msg(1), _msg(2))
    assert time.monotonic() - stopping < 3
    assert len(bus.replies("reply:2")) == 1 and bus.replies("reply:1") == []
    assert f"corrs={CORR}1" in caplog.text


@pytest.mark.asyncio
async def test_the_log_counts_the_cut_turns_answered(running, caplog):
    bus = _Bus()
    await _stop_with(bus, running, _msg(1), _msg(2))
    assert "governor_cut_turns_answered replied=2 of=2" in caplog.text


@pytest.mark.asyncio
async def test_replies_dropped_by_the_outer_stop_wait_are_named(running, monkeypatch, caplog):
    # Orion's review round 3, PR #5364: main.lifespan cancels a lane still replying after 10 s.
    class _StuckBus(_Bus):
        async def publish(self, channel, envelope) -> None:
            if channel.startswith("reply:"):
                await asyncio.Event().wait()
            await super().publish(channel, envelope)

    monkeypatch.setattr(bus_listener, "CUT_REPLY_BUDGET_SEC", 30.0)
    bus = _StuckBus()
    stop = asyncio.Event()
    worker = asyncio.create_task(bus_listener.run_bus_worker("ch", stop, lane="agent", bus=bus))
    await bus.queue("ch").put(_msg(1))
    await asyncio.wait_for(running.wait(), 2)
    stop.set()
    await asyncio.sleep(1.5)   # the lane has left the channel and is stuck on the reply
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    assert f"governor_cut_turn_reply_abandoned turns=1 corrs={CORR}1" in caplog.text


@pytest.mark.asyncio
async def test_a_cut_turn_with_no_one_to_tell_is_logged():
    msg = _msg(1)
    msg["data"].reply_to = None
    msg["data"].payload.pop("reply_channel", None)
    assert await bus_listener._reply_cut_turn(_Bus(), msg) is False


def test_docker_kills_a_stuck_governor_within_30_seconds():
    assert "    stop_grace_period: 30s\n" in (SERVICE / "docker-compose.yml").read_text()


@pytest.mark.asyncio
async def test_the_stored_run_names_the_chat_message_it_answered(monkeypatch):
    """Issue #5655: a durable attempt has its own id, so a failed one could not be found from the message."""
    request = bus_listener.HarnessRunRequestV1.model_construct(correlation_id="attempt-2", chat_correlation_id="m1")
    for given, want in ((request, "m1"), (None, None)):
        bus = _Bus()
        run = bus_listener.HarnessRunV1(correlation_id="attempt-2", final_text="", finalize_ran=False, step_count=0,
                                        compliance_verdict="failed", grounding_status="governor_restart_cut")
        await bus_listener._reply_and_artifact(bus, run, reply_to="reply:1", corr="attempt-2", causality=[], request=given)
        [sent] = bus.replies("reply:1")
        assert (sent["correlation_id"], sent["chat_correlation_id"]) == ("attempt-2", want)
