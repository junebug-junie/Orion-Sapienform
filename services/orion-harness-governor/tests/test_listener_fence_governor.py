"""Acceptance check 2 at the governor: what it opens beside the motor, and what it hands to finalize, for Juniper and for anybody else."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from orion.schemas.listener import ListenerV1, juniper_alone
from test_harness_governor_rpc import _motor_result
from orion.harness.tests.fixtures import make_grounding_capsule, make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1


class _Stop(Exception):
    pass


async def run(monkeypatch, listener):
    from app import bus_listener as bl

    seen = {"beside": []}
    thought = make_thought(grounding_capsule=make_grounding_capsule(memory_digest="MARK-capsule"))
    runner = AsyncMock(run=AsyncMock(side_effect=lambda req, **_k: _motor_result(req.thought_event)))
    monkeypatch.setattr(bl, "HarnessRunner", lambda *a, **k: runner)

    def beside(name):
        async def call(*a, **k):
            seen["beside"].append(name)
        return call

    monkeypatch.setattr(bl, "_write_turn_end_record", beside("turn_end_review"))
    monkeypatch.setattr(bl.feeling_offers, "register", beside("feeling_offer"))
    monkeypatch.setattr(bl.interject, "open_mailbox", lambda *a, **k: seen["beside"].append("interjections"))

    async def finalize(**kwargs):
        seen["finalize"] = kwargs
        raise _Stop

    monkeypatch.setattr(bl, "run_harness_finalize_chain", finalize)
    request = HarnessRunRequestV1(
        correlation_id="c-1", thought_event=thought, user_message="hello", permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
        utterance_origin="juniper", workflow="chat", prime_block="MARK-prime", listener=listener)
    try:
        await bl.handle_harness_run_request(AsyncMock(), request, reply_to="orion:harness:run:result:c-1")
    except _Stop:
        pass
    seen["motor"] = runner.run.await_args
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", [None, juniper_alone()])
async def test_for_juniper_everything_opens(monkeypatch, listener):
    seen = await run(monkeypatch, listener)
    assert set(seen["beside"]) == {"turn_end_review", "feeling_offer", "interjections"}
    assert "MARK-capsule" in str(seen["motor"]) and "MARK-prime" in str(seen["motor"])
    assert seen["finalize"]["allow_tools"] is True and seen["finalize"]["embodiment_relational"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["someone", "several", "unknown", "public"])
async def test_for_anybody_else_nothing_does(monkeypatch, kind):
    seen = await run(monkeypatch, ListenerV1(kind=kind))
    assert seen["beside"] == []
    assert "MARK" not in str(seen["motor"]) and "hello" in str(seen["motor"])
    assert seen["finalize"]["allow_tools"] is False and seen["finalize"]["embodiment_relational"] is False
    assert "MARK" not in str({k: v for k, v in seen["finalize"].items() if k != "bus"})
    assert seen["finalize"]["cortex_client"].__qualname__.startswith("fenced_cortex_client")
