"""Governor side of a message Juniper sends while a turn runs: offered, read once, handed back, or refused."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.fcc import interject
from orion.harness.runner import HarnessMotorResult
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunInterjectV1, HarnessRunRequestV1

CHAT = "00000000-0000-4000-8000-0000000000c1"
TURN = "00000000-0000-4000-8000-0000000000a1"


def _put(n=1, chat=CHAT, **more):
    from app.interject_listener import apply_interject

    return apply_interject(HarnessRunInterjectV1(chat_correlation_id=chat, op="put", message_id=f"m{n}", message={
        "id": f"m{n}", "text": f"invented message {n}", "said_at": f"2026-01-01T10:00:0{n}Z", **more}))


def _take_back(n=1):
    from app.interject_listener import apply_interject

    return apply_interject(HarnessRunInterjectV1(chat_correlation_id=CHAT, op="withdraw", message_id=f"m{n}"))


def _request(**more):
    return HarnessRunRequestV1(**{**dict(
        correlation_id=TURN, chat_correlation_id=CHAT, workflow="chat", thought_event=make_thought(), user_message="the first message",
        permissions=ContextExecPermissionV1(), answer_contract=AnswerContract()), **more})


async def _turn(request, during, **motor):
    """One governor turn. `during` is what happens while the motor runs."""
    from app import bus_listener

    async def run(*_a, **_kw):
        during()
        return HarnessMotorResult(**{**dict(draft_text="an answer", grammar_receipts=[], step_count=2), **motor})

    judged = {}

    async def judge(**kw):
        judged.update(kw)
        raise RuntimeError("the judge is not under test")

    with patch.object(bus_listener, "HarnessRunner", return_value=SimpleNamespace(run=run)), \
            patch.object(bus_listener, "run_harness_finalize_chain", judge):
        return await bus_listener.handle_harness_run_request(AsyncMock(), request, reply_to="r"), judged


def _molecule():
    from orion.schemas.harness_finalize import HarnessDraftMoleculeV1

    return HarnessDraftMoleculeV1.model_construct()


@pytest.mark.asyncio
async def test_what_the_turn_read_is_judged_as_her_question_and_handed_back():
    def during():
        assert _put(1, ack="mm, one sec").accepted and _put(2).accepted
        interject.take(CHAT)
        assert _put(3).accepted    # after the last step: nobody reads it

    from orion.schemas.harness_finalize import HarnessEarlierLineV1

    before = HarnessEarlierLineV1(line="I will remind you.", said_at="2026-01-01T09:00:00Z", turn_end="stopped")
    run, judged = await _turn(_request(first_reply="on it", heard_message="the first message", earlier_lines=[before]), during,
                              draft_molecule=_molecule())
    assert judged["first_reply"] == "on it\nmm, one sec", "the judge says of both quick acks if they are settled"
    assert judged["earlier_lines"] == [before] and run.earlier_lines_told == 1
    assert run.heard_message_read is True    # what Hub looks for when she brought other people's words
    assert judged["user_message"] == judged["heard_message"] == "the first message\n\ninvented message 1\n\ninvented message 2"
    assert [(m.id, m.ack) for m in run.interjections] == [("m1", "mm, one sec"), ("m2", None)]
    assert _put(3).reason == "not_started"    # the mailbox is gone with the turn


@pytest.mark.asyncio
async def test_after_the_motor_a_message_is_refused():
    from app import bus_listener

    interject.open_mailbox(TURN, CHAT)
    await bus_listener._heard_during_the_turn(_request(), HarnessMotorResult(draft_text="an answer"))
    assert _put(1).reason == "closed"


@pytest.mark.asyncio
async def test_an_interrupted_durable_turn_offers_it_again_to_the_next_attempt():
    def during():
        _put(1)
        assert len(interject.take(CHAT)) == 1

    run, _ = await _turn(_request(resume_key="run-1"), during, exit_code=-9, grounding_status="fcc_nonzero_exit")
    assert run.grounding_status == "interrupted_resumable" and run.interjections == []
    offered = []
    run, _ = await _turn(_request(correlation_id="00000000-0000-4000-8000-0000000000a2", resume_key="run-1"),
                         lambda: offered.extend(interject.take(CHAT)), draft_molecule=_molecule())
    assert [m["id"] for m in offered] == [m.id for m in run.interjections] == ["m1"]


@pytest.mark.asyncio
async def test_a_turn_that_is_not_her_chat_takes_nothing():
    run, _ = await _turn(_request(workflow="curiosity_investigation"), lambda: None, draft_molecule=_molecule())
    assert run.interjections == [] and _put(1).reason == "not_started"


def test_taken_back_in_time_or_too_late():
    interject.open_mailbox(TURN, CHAT)
    _put(1), _put(2)
    assert _take_back(1).accepted
    assert [m["id"] for m in interject.take(CHAT)] == ["m2"]
    late = _take_back(2)
    assert not late.accepted and late.reason == "too_late"


@pytest.mark.asyncio
async def test_the_listener_answers_on_the_reply_channel():
    from app.interject_listener import handle_interject_message

    codec, bus = OrionCodec(), AsyncMock()
    bus.codec = codec
    env = BaseEnvelope(kind="harness.run.interject.v1", source=ServiceRef(name="test"), reply_to="orion:harness:run:interject:result:x",
                       payload={"chat_correlation_id": CHAT, "op": "put", "message_id": "m1"})
    await handle_interject_message(bus, {"data": codec.encode(env)})
    channel, reply = bus.publish.await_args.args
    assert channel == env.reply_to and reply.correlation_id == env.correlation_id
    assert reply.payload["accepted"] is False and reply.payload["reason"] == "invalid"


@pytest.mark.asyncio
@pytest.mark.parametrize("motor, answered", [
    (dict(compliance_verdict="partial", grounding_status="fcc_timeout", cut_short_reason="fcc_timeout"), []),
    (dict(compliance_verdict="partial", grounding_status="fcc_nonzero_exit", exit_code=1), []),
    (dict(draft_text="", compliance_verdict="failed", grounding_status="fcc_provider_error"), []),
    (dict(compliance_verdict="partial", grounding_status=interject.LATE_CUT_ERROR_CODE), ["m1"]),
    (dict(compliance_verdict="partial", grounding_status="fcc_timeout"), ["m1", "m2"]),    # complete, and hung on exit
    (dict(compliance_verdict="partial", grounding_status="fcc_turn_end_review_ceiling"), ["m1", "m2"]),
])
async def test_only_an_answer_that_came_to_an_end_answers_what_was_read(motor, answered):
    def during():
        _put(1), interject.take(CHAT)
        _put(2), interject.take(CHAT, late=True)

    run, judged = await _turn(_request(), during, **{"draft_molecule": _molecule(), **motor})
    assert [m.id for m in run.interjections] == answered
    if judged:
        assert judged["user_message"].count("invented message") == len(answered)


def test_a_message_too_long_is_refused_for_good():
    interject.open_mailbox(TURN, CHAT)
    assert _put(1, text="x" * (interject.TEXT_MAX_CHARS + 1)).reason == "invalid"


def test_taking_back_from_a_mailbox_that_is_gone_says_so():
    assert _take_back(1).reason == "not_started"


@pytest.mark.asyncio
async def test_a_finished_answer_is_said_also_when_the_process_was_killed_over_a_late_message():
    def during():
        assert _put(1).accepted and len(interject.take(CHAT, late=True)) == 1

    run, judged = await _turn(_request(resume_key="run-1"), during, draft_text="the whole first answer", exit_code=-9,
                              grounding_status=interject.LATE_CUT_ERROR_CODE, draft_molecule=_molecule())
    assert run.grounding_status != "interrupted_resumable" and judged["user_message"] == "the first message"
    assert run.interjections == [], "the late message gets its own turn"
