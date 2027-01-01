"""Acceptance check 2 at the governor: what it opens beside the motor, and what it hands to finalize, for Juniper and for anybody else."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from orion.schemas.listener import ListenerV1, juniper_alone
from test_harness_governor_rpc import _motor_result
from orion.harness.finalize import HarnessFinalizeChainResult, emit_turn_outcome_molecule, emit_verdict_molecule
from orion.harness.tests.fixtures import make_appraisal, make_grounding_capsule, make_reflection, make_thought
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.cortex.schemas import PlanExecutionRequest
from orion.schemas.harness_finalize import HarnessRunRequestV1


class _Stop(Exception):
    pass


async def run(monkeypatch, listener, **more):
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
        utterance_origin="juniper", workflow="chat", prime_block="MARK-prime", listener=listener, chat_correlation_id="c-1", **more)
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
@pytest.mark.parametrize("listener", [None, juniper_alone()])
async def test_a_turn_that_is_not_kept_leaves_no_file_beside_the_motor(monkeypatch, listener):
    """"Just me" with "Don't keep": the turn-end record, the mailbox and the offer each hold its words. The rest of it is still hers."""
    seen = await run(monkeypatch, listener, keep_nothing=True)
    assert seen["beside"] == []
    assert "MARK-prime" in str(seen["motor"]) and seen["finalize"]["allow_tools"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("not_kept", [False, True])
async def test_everything_it_sends_for_a_marked_request_is_marked(monkeypatch, not_kept):
    from app import bus_listener as bl
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
    from orion.core.bus.codec import OrionCodec
    from orion.core.bus.not_kept import is_marked, keeping_nothing, marked

    sent = []

    async def work(bus, request, *, reply_to, **_k):
        sent.append(marked(BaseEnvelope(kind="x", source=ServiceRef(name="g"))))

    monkeypatch.setattr(bl, "handle_harness_run_request", work)
    request = HarnessRunRequestV1(correlation_id="c-1", thought_event=make_thought(), user_message="hello",
                                  permissions=ContextExecPermissionV1(), answer_contract=AnswerContract())
    with keeping_nothing(not_kept):
        came = marked(BaseEnvelope(kind="harness.run.request.v1", source=ServiceRef(name="hub"), reply_to="back",
                                   payload=request.model_dump(mode="json")))
    bus = AsyncMock(codec=OrionCodec())
    await bl._handle_bus_message(bus, {"data": OrionCodec().encode(came)})
    assert [is_marked(e.trace) for e in sent] == [not_kept]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["someone", "several", "unknown", "public"])
async def test_for_anybody_else_nothing_does(monkeypatch, kind):
    people = {"someone": ["reddit:somebody"], "several": ["juniper", "reddit:somebody"]}.get(kind, [])
    seen = await run(monkeypatch, ListenerV1(kind=kind, people=people))
    assert seen["beside"] == []
    assert "MARK" not in str(seen["motor"]) and "hello" in str(seen["motor"])
    assert seen["finalize"]["promise_ledger"] is False, "the promise ledger is carried for Juniper"
    assert seen["finalize"]["allow_tools"] is False and seen["finalize"]["embodiment_relational"] is False
    assert "MARK" not in str({k: v for k, v in seen["finalize"].items() if k != "bus"})
    assert seen["finalize"]["cortex_client"].__qualname__.startswith("fenced_cortex_client")


async def to_the_end(monkeypatch, listener, **more):
    """A whole run, with a finalize chain that passes. The reply, the channels it published on, and the closure's arguments."""
    from app import bus_listener as bl

    thought, reflection = make_thought(), make_reflection()
    runner = AsyncMock(run=AsyncMock(side_effect=lambda req, **_k: _motor_result(req.thought_event)))
    monkeypatch.setattr(bl, "HarnessRunner", lambda bus, **k: seen.update(motor_bus=bus) or runner)
    seen: dict = {}

    async def finalize(**kwargs):
        seen["cortex"], seen["bus"] = kwargs["cortex_client"], kwargs["bus"]
        verdict = await emit_verdict_molecule(correlation_id="c-1", reflection=reflection, publish_fn=AsyncMock())
        outcome = await emit_turn_outcome_molecule(
            correlation_id="c-1", thought=thought, substrate_appraisal=make_appraisal(), reflection=reflection, verdict_molecule=verdict,
            draft_text="a draft", final_text="THE REPLY", finalize_changed=False, publish_fn=AsyncMock())
        return HarnessFinalizeChainResult(
            final_text="THE REPLY", substrate_appraisal=make_appraisal(), reflection=reflection, verdict_molecule=verdict,
            outcome_molecule=outcome, finalize_changed=False, quick_lane_skipped_5b=True, verdict_molecule_id="v")

    async def closure(**kwargs):
        seen["closure"] = kwargs
        return AsyncMock()

    monkeypatch.setattr(bl, "run_harness_finalize_chain", finalize)
    monkeypatch.setattr(bl, "emit_post_turn_closure", closure)
    bus = AsyncMock()
    run = await bl.handle_harness_run_request(bus, HarnessRunRequestV1(
        correlation_id="c-1", thought_event=thought, user_message="hello", permissions=ContextExecPermissionV1(), answer_contract=AnswerContract(),
        utterance_origin="juniper", workflow="chat", listener=listener, **more), reply_to="back")
    seen["channels"] = [c.args[0] for c in bus.publish.await_args_list]
    return run, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("listener, applied", [(None, None), (juniper_alone(), None), (ListenerV1(kind="unknown"), "unknown")])
async def test_the_reply_says_who_it_was_fenced_for(monkeypatch, listener, applied):
    run, seen = await to_the_end(monkeypatch, listener)
    assert run.final_text == "THE REPLY" and run.listener_applied == applied
    # What the closure names is carried into Juniper's next turns.
    assert (seen["closure"]["user_message"], seen["closure"]["thought_event"] is None) == (("", True) if applied else ("hello", False))


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", [juniper_alone(), ListenerV1(kind="unknown")])
async def test_of_a_turn_that_is_not_kept_only_the_answer_leaves(monkeypatch, listener):
    from app import bus_listener as bl
    from orion.common_ground.keep_nothing import KeepNothingBus

    _, kept = await to_the_end(monkeypatch, listener)
    assert bl.settings.channel_harness_run_artifact in kept["channels"]
    run, seen = await to_the_end(monkeypatch, listener, keep_nothing=True)
    assert run.final_text == "THE REPLY" and set(seen["channels"]) <= {"back", bl.settings.channel_harness_run_step} and "back" in seen["channels"]
    assert all(isinstance(seen[k], KeepNothingBus) for k in ("motor_bus", "bus"))
    sent = AsyncMock(return_value={})
    monkeypatch.setattr(bl, "HarnessCortexClient", lambda *a, **k: sent)
    _, seen = await to_the_end(monkeypatch, listener, keep_nothing=True)
    plan = PlanExecutionRequest(plan={"verb_name": "x", "label": "x", "description": "", "category": "x", "priority": "normal", "interruptible": True,
                                      "can_interrupt_others": False, "timeout_ms": 1, "max_recursion_depth": 1, "steps": []},
                                args={"request_id": "r"}, context={})
    await seen["cortex"](plan)
    assert sent.await_args.args[0].context["keep_nothing"] is True, "cortex-exec keeps a trace of every plan unless it is told"


def test_a_fenced_turn_has_a_queue_that_an_older_governor_does_not_read():
    from app import bus_listener as bl
    from orion.common_ground.fence import FENCED_RUN_REQUEST_CHANNEL

    channels = {lane: channel() for lane, channel in bl._LANE_DEFAULT_CHANNELS.items()}
    assert channels["fenced"] == FENCED_RUN_REQUEST_CHANNEL and len(set(channels.values())) == len(channels)


@pytest.mark.asyncio
async def test_the_service_reads_all_three_queues():
    """A lane nobody started would leave Hub waiting for somebody who is not there."""
    import inspect

    from app import bus_listener as bl
    from app import main

    source = inspect.getsource(main)
    assert all(f'lane="{lane}"' in source for lane in bl._LANE_DEFAULT_CHANNELS)


def _press(chat="c-1"):
    from app.interject_listener import apply_interject
    from orion.schemas.harness_finalize import HarnessRunInterjectV1

    return apply_interject(HarnessRunInterjectV1(chat_correlation_id=chat, op="keep_nothing", message_id=chat))


@pytest.fixture
def nobody_pressed():
    from app import not_kept_turns

    not_kept_turns._told.clear()
    yield
    not_kept_turns._told.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before", "motor", "never"])
@pytest.mark.parametrize("ends", ["well", "failed"])
async def test_do_not_keep_pressed_while_the_run_works_keeps_its_record_back(monkeypatch, nobody_pressed, when, ends):
    """The reply still goes to Hub. The whole run record (harness_turn_trace) does not, however the run ends."""
    from app import bus_listener as bl

    artifact = bl.settings.channel_harness_run_artifact
    bus, runner = AsyncMock(), AsyncMock()

    async def motor(req, **_k):
        if when == "motor":
            assert _press().accepted
        if ends == "failed":
            raise RuntimeError("the motor broke")
        return _motor_result(req.thought_event)

    async def finalize(**_k):
        raise RuntimeError("not under test")

    runner.run = motor
    monkeypatch.setattr(bl, "HarnessRunner", lambda *_a, **_k: runner)
    monkeypatch.setattr(bl, "run_harness_finalize_chain", finalize)
    if when == "before":
        assert _press().accepted    # Hub's word can be quicker than the run request
    _press("another-turn")
    request = HarnessRunRequestV1(
        correlation_id="c-1", thought_event=make_thought(), user_message="hello", permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(), utterance_origin="juniper", workflow="chat", listener=juniper_alone())
    await bl._handle_envelope(bus, BaseEnvelope(kind="harness.run.request.v1", source=ServiceRef(name="hub"), reply_to="back",
                                                correlation_id="00000000-0000-4000-8000-0000000000c1", payload=request.model_dump(mode="json")))
    channels = [c.args[0] for c in bus.publish.await_args_list]
    assert "back" in channels and (artifact in channels) is (when == "never")


def test_the_governor_forgets_the_oldest_of_many_presses(nobody_pressed):
    from app import not_kept_turns

    for n in range(not_kept_turns._KEPT_IN_MIND + 1):
        not_kept_turns.stop_keeping(f"t-{n}")
    assert not not_kept_turns.was_told("t-0") and not_kept_turns.was_told("t-1") and not not_kept_turns.was_told("")
