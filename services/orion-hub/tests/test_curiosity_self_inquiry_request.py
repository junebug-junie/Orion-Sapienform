"""Hub consumer for "reflect on yourself" (2026-10-30 fold of self-study into curiosity).

cortex-orch's self_review workflow publishes a CuriositySelfInquiryRequestV1 on
orion:curiosity:self_inquiry:request; Hub answers with exactly one forced self-inquiry tick
(the same call as POST /api/self-inquiry/run-now). Bad payloads never start a run.
"""

from __future__ import annotations

import asyncio

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.schemas.curiosity_self_inquiry_request import (
    SELF_INQUIRY_REQUEST_KIND,
    CuriositySelfInquiryRequestV1,
)
from scripts.curiosity_self_inquiry_request import handle_self_inquiry_request


class _Bus:
    def __init__(self) -> None:
        self.codec = OrionCodec()


class _Loop:
    def __init__(self, reason=None) -> None:
        self.calls: list[bool] = []
        self._reason = reason
        self.open_run = None

    async def open_self_inquiry_run(self):
        return self.open_run

    async def tick_self_inquiry(self, *, force: bool = False, now=None, force_reasons=None):
        self.calls.append(force)
        self.force_reasons = force_reasons
        return self._reason


def _msg(bus: _Bus, payload: dict) -> dict:
    env = BaseEnvelope(
        kind=SELF_INQUIRY_REQUEST_KIND,
        source=ServiceRef(name="orion-cortex-orch"),
        payload=payload,
    )
    return {"data": bus.codec.encode(env)}


def test_a_valid_request_takes_exactly_one_forced_self_inquiry_tick() -> None:
    bus, loop = _Bus(), _Loop()
    request = CuriositySelfInquiryRequestV1(requested_by="workflow:self_review", correlation_id="c-1")
    reason = asyncio.run(handle_self_inquiry_request(bus, loop, _msg(bus, request.model_dump(mode="json"))))
    assert loop.calls == [True]
    assert reason is None


def test_the_handler_passes_pacing_and_in_conversation_as_forceable_and_reports_the_block() -> None:
    """The real gate behaviour (strain still holds a chat-requested run) is pinned in
    test_curiosity_self_inquiry.py; here: the handler narrows force and returns the block."""
    bus, loop = _Bus(), _Loop(reason="disabled")
    request = CuriositySelfInquiryRequestV1(requested_by="workflow:self_review")
    assert asyncio.run(handle_self_inquiry_request(bus, loop, _msg(bus, request.model_dump(mode="json")))) == "disabled"
    assert loop.calls == [True]
    assert loop.force_reasons == frozenset({"cooldown", "daily_cap", "arousal_engaged"})


def test_the_phrase_typed_again_does_not_start_a_second_run_while_the_first_is_open() -> None:
    """The phrase skips the cooldown and the daily cap, and Hub's lock ends when durable-runs accepts the run."""
    bus, loop = _Bus(), _Loop()
    loop.open_run = "abc123abc123"
    msg = _msg(bus, CuriositySelfInquiryRequestV1(requested_by="workflow:self_review").model_dump(mode="json"))
    assert asyncio.run(handle_self_inquiry_request(bus, loop, msg)) == "already_running" and loop.calls == []
    loop.open_run = None
    assert asyncio.run(handle_self_inquiry_request(bus, loop, msg)) is None and loop.calls == [True]


def test_an_unreadable_run_table_does_not_silence_the_phrase() -> None:
    from types import SimpleNamespace

    from scripts.curiosity_investigation import CuriosityInvestigation

    class _Pool:
        def __init__(self, answer):
            self.answer = answer

        def acquire(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def fetchval(self, sql):
            assert "'self_inquiry'" in sql and "terminal IS NULL" in sql and "updated_at > now() - interval '3 hours'" in sql
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

    def ask(pool):
        return asyncio.run(CuriosityInvestigation.open_self_inquiry_run(SimpleNamespace(_pool_provider=lambda: pool)))

    assert ask(None) is None and ask(_Pool(RuntimeError("down"))) is None and ask(_Pool(None)) is None
    assert ask(_Pool("abc123abc123")) == "abc123abc123"


def test_the_listener_loop_is_cancelled_with_its_children() -> None:
    from contextlib import asynccontextmanager

    from scripts.curiosity_self_inquiry_request import self_inquiry_request_loop

    started = asyncio.Event()

    class _SubBus(_Bus):
        @asynccontextmanager
        async def subscribe(self, channel):
            yield object()

        async def iter_messages(self, pubsub):
            started.set()
            while True:
                await asyncio.sleep(3600)
                yield {}

    async def scenario():
        task = asyncio.create_task(self_inquiry_request_loop(_SubBus(), _Loop()))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert task.cancelled() or task.done()

    asyncio.run(scenario())


def test_an_invalid_payload_starts_nothing() -> None:
    bus, loop = _Bus(), _Loop()
    assert asyncio.run(handle_self_inquiry_request(bus, loop, _msg(bus, {"requested_by": ""}))) == "invalid"
    assert asyncio.run(handle_self_inquiry_request(bus, loop, _msg(bus, {"unexpected": 1}))) == "invalid"
    assert asyncio.run(handle_self_inquiry_request(bus, loop, {"data": b"not an envelope"})) == "invalid"
    assert loop.calls == []
