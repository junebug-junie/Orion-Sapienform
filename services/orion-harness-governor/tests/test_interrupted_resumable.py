"""An externally killed durable turn is reported failed (so it retries and resumes),
never finalized into an answer."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from orion.harness.runner import HarnessMotorResult
from orion.harness.tests.fixtures import make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1


def _request(resume_key):
    return HarnessRunRequestV1(
        correlation_id="00000000-0000-4000-8000-000000000001",
        thought_event=make_thought(),
        user_message="study",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
        resume_key=resume_key,
    )


def _motor(**kw):
    return HarnessMotorResult(draft_text="half a thought that stops mid", grammar_receipts=[], step_count=112, **kw)


async def _run(request, motor):
    from app import bus_listener

    chain = AsyncMock(side_effect=AssertionError("finalize must not run"))
    with patch.object(bus_listener, "HarnessRunner", return_value=AsyncMock(run=AsyncMock(return_value=motor))), \
            patch.object(bus_listener, "run_harness_finalize_chain", chain):
        return await bus_listener.handle_harness_run_request(AsyncMock(), request, reply_to="r")


@pytest.mark.asyncio
async def test_sigkilled_durable_turn_fails_without_finalizing_and_drops_the_draft_from_the_reply():
    run = await _run(_request("run-1"), _motor(exit_code=-9, grounding_status="fcc_nonzero_exit"))
    assert run.final_text is None and run.finalize_ran is False
    assert run.grounding_status == "interrupted_resumable"
    # The draft must not ride the reply: Hub's urgent path would salvage it into
    # "text" and report a half-finished thought as a success.
    assert run.draft_text is None


def test_only_durable_externally_killed_turns_qualify():
    from app.bus_listener import interrupted_for_resume

    killed = _motor(exit_code=-9, grounding_status="fcc_nonzero_exit")
    assert interrupted_for_resume(_request("run-1"), killed) is True
    assert interrupted_for_resume(_request(None), killed) is False  # not a durable turn
    assert interrupted_for_resume(_request("run-1"), _motor(exit_code=0)) is False
    ceiling = _motor(exit_code=-9, grounding_status="fcc_context_ceiling_exceeded")
    assert interrupted_for_resume(_request("run-1"), ceiling) is False  # cut-short path owns it


@pytest.mark.asyncio
async def test_real_frames_through_the_runner_decide_interrupted_vs_motor_verdict():
    """The pair the governor keys on must be what HarnessRunner really emits."""
    from app.bus_listener import interrupted_for_resume
    from orion.harness.runner import HarnessRunner

    async def run_with(frame):
        async def motor(**_kw):
            yield {"type": "step", "step": {"type": "assistant", "message": {"content": [{"type": "text", "text": "partial"}]}}}
            yield frame

        return await HarnessRunner(AsyncMock(), fcc_runner=motor, fcc_timeout_sec=999).run(_request("run-1"))

    killed = await run_with({"type": "error", "error": "claude exited with code -9", "error_code": "fcc_nonzero_exit",
                             "metadata": {"exit_code": -9}, "llm_response": "partial"})
    assert interrupted_for_resume(_request("run-1"), killed) is True

    timed_out = await run_with({"type": "error", "error": "t", "error_code": "fcc_timeout", "llm_response": "partial"})
    assert interrupted_for_resume(_request("run-1"), timed_out) is False


@pytest.mark.asyncio
async def test_the_runner_carries_who_stopped_the_turn_onto_the_motor_result():
    """stop_reason: the cancel's reason when a cancel killed it, else the motor's own code."""
    from orion.harness.runner import HarnessRunner

    async def run_with(frame):
        async def motor(**_kw):
            yield {"type": "step", "step": {"type": "assistant", "message": {"content": [{"type": "text", "text": "partial"}]}}}
            yield frame

        return await HarnessRunner(AsyncMock(), fcc_runner=motor, fcc_timeout_sec=999).run(_request(None))

    cancelled = await run_with({"type": "error", "error": "claude exited with code -9", "error_code": "fcc_nonzero_exit",
                                "metadata": {"exit_code": -9, "cancel_reason": "user_stop"}, "llm_response": ""})
    assert cancelled.stop_reason == "cancel:user_stop" and cancelled.exit_code == -9
    killed = await run_with({"type": "error", "error": "claude exited with code -9", "error_code": "fcc_nonzero_exit",
                             "metadata": {"exit_code": -9}, "llm_response": ""})
    assert killed.stop_reason == "fcc_nonzero_exit"
    stalled = await run_with({"type": "error", "error": "s", "error_code": "fcc_stream_stalled", "llm_response": "x"})
    assert stalled.stop_reason == "fcc_stream_stalled"

    async def finished(**_kw):
        yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0}}

    ok = await HarnessRunner(AsyncMock(), fcc_runner=finished, fcc_timeout_sec=999).run(_request(None))
    assert ok.stop_reason is None


@pytest.mark.asyncio
async def test_the_turn_record_carries_stop_reason():
    # The reply and run_artifact (harness_turn_trace.run_artifact) are this HarnessRunV1.
    run = await _run(_request("run-1"), _motor(exit_code=-9, grounding_status="fcc_nonzero_exit",
                                               stop_reason="cancel:durable_attempt_stopped"))
    assert run.stop_reason == "cancel:durable_attempt_stopped"
    assert run.model_dump(mode="json")["stop_reason"] == "cancel:durable_attempt_stopped"
    no_draft = HarnessMotorResult(draft_text="", grammar_receipts=[], step_count=3, exit_code=-9,
                                  compliance_verdict="failed", grounding_status="fcc_nonzero_exit",
                                  stop_reason="cancel:user_stop")
    assert (await _run(_request(None), no_draft)).stop_reason == "cancel:user_stop"


@pytest.mark.asyncio
async def test_the_turn_record_carries_what_outside_content_the_motor_saw(monkeypatch, tmp_path):
    from orion.harness.working_notes import keep_shown_marks

    """A pursuit's trail is marked from this list. None (nobody knows) and [] (none seen) must stay two different answers."""
    from orion.harness.runner import HarnessRunner

    def motor_with(*tools, plan=None):
        async def motor(**_kw):
            for item in tools:
                name, inp = item if isinstance(item, tuple) else (item, {})
                yield {"type": "step", "step": {"type": "assistant", "raw": {"type": "assistant", "message": {
                    "content": [{"type": "tool_use", "id": f"t-{name}", "name": name, "input": inp}]}}}}
            yield {"type": "final", "llm_response": "done", "metadata": {"exit_code": 0, **({"session_resume": plan} if plan else {})}}
        return motor

    async def seen(*tools, key=None, plan=None):
        motor = motor_with(*tools, plan=plan)
        return (await HarnessRunner(AsyncMock(), fcc_runner=motor, fcc_timeout_sec=999).run(_request(key))).outside_content

    assert await seen("Read") == []
    assert await seen("Read", "WebFetch") == ["WebFetch"]
    assert await seen(("Task", {"run_in_background": True})) == ["Task"]       # a background helper stays marked
    # A durable run has a resume key on its first attempt too. Only a session that was really picked up may hold unseen text.
    assert await seen("Read", key="run-1", plan={"resumed": False, "resumes": 0}) == []
    assert await seen("Read", key="run-1", plan={"resumed": True, "resumes": 1}) == ["resume"]
    assert await seen("Read", key="run-1", plan={"resumed": False, "resumes": 1, "carry_chars": 900}) == ["resume"]
    assert await seen("Read", key="run-1") == ["resume"]        # the motor did not say
    # A prompt that already holds marked words: no tool result shows that this turn read them.
    asked = _request(None).model_copy(update={"user_message": "MARKED TRAIL pursuit_0123456789ab: turn 1 followed outside content"})
    told = await HarnessRunner(AsyncMock(), fcc_runner=motor_with("Read"), fcc_timeout_sec=999).run(asked)
    assert told.outside_content == ["trail:pursuit_0123456789ab"]
    # A dig printed a mark and the turn saw only the end of the output: the dig's own record says so.
    asked = _request(None)
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    keep_shown_marks("MARKED PAGE small-picture@2: why", asked.correlation_id)
    cut = await HarnessRunner(AsyncMock(), fcc_runner=motor_with("Read"), fcc_timeout_sec=999).run(asked)
    assert cut.outside_content == ["page:small-picture@2"]
    for value in (None, [], ["WebFetch"]):
        cut = await _run(_request("run-1"), _motor(exit_code=-9, grounding_status="fcc_nonzero_exit", outside_content=value))
        assert cut.outside_content == value
