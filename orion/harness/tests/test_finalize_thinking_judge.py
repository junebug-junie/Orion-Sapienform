"""Hecate's 5b judge thinks first, under a cap, and is asked once more with thinking off (issue #5154)."""
from __future__ import annotations

import json

import pytest

from orion.harness import finalize
from orion.harness.finalize import (
    FINALIZE_THINKING_JUDGE_MAX_TOKENS,
    build_finalize_reflect_context,
    run_finalize_reflection,
)
from orion.harness.tests.fixtures import make_appraisal, make_repair_overlay, make_thought
from orion.llm.routes import AGENT_ROUTE_FCC_MODEL_LABEL, DEEP_THINKER_FCC_MODEL_LABEL

VERDICT = json.dumps({
    "imperative": "i", "tone": "steady", "strain_refs": [], "alignment_notes": ["ok"],
    "alignment_verdict": "aligned", "strain_unresolved": False,
})


def _reply(content: str, *, reasoning: str = "", finish: str = "stop") -> dict:
    """The exec result shape: the gateway block under steps[].result."""
    return {"status": "success", "final_text": content, "steps": [{"order": 0, "result": {"LLMGatewayService": {
        "content": content, "reasoning_content": reasoning,
        "raw": {"choices": [{"finish_reason": finish, "message": {"content": content, "reasoning_content": reasoning}}]},
    }}}]}


async def _judge(replies: list, label: str | None = DEEP_THINKER_FCC_MODEL_LABEL):
    asked: list[dict] = []

    async def client(request):
        asked.append(request.context)
        reply = replies[len(asked) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    reflection, _, _ = await run_finalize_reflection(
        correlation_id="c", draft_text="draft", thought=make_thought(repair_pressure_level=0.9),
        substrate_appraisal=make_appraisal(surprise_level=0.5), repair_overlay=make_repair_overlay(),
        user_message="m", cortex_client=client, fcc_model_label=label,
    )
    return reflection, asked


@pytest.mark.parametrize(("label", "thinks"), [(DEEP_THINKER_FCC_MODEL_LABEL, True), (None, False),
                                               ("MODEL_SONNET", False), (AGENT_ROUTE_FCC_MODEL_LABEL, False)])
def test_only_hecates_judge_thinks(label, thinks):
    ctx = build_finalize_reflect_context(
        correlation_id="c", draft_text="d", thought=make_thought(), substrate_appraisal=make_appraisal(),
        repair_overlay=make_repair_overlay(), user_message="m", fcc_model_label=label)
    if thinks:
        # The replayed settings. The "disabled" policy would contradict them.
        assert ctx["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
        assert ctx["max_tokens"] == FINALIZE_THINKING_JUDGE_MAX_TOKENS == 4096
        assert "structured_output_thinking_policy" not in ctx
    else:
        assert ctx["chat_template_kwargs"] == {"enable_thinking": False}
        assert "max_tokens" not in ctx


@pytest.mark.asyncio
async def test_a_thought_through_verdict_is_used_as_is():
    reflection, asked = await _judge([_reply(VERDICT, reasoning="let me check")])
    assert len(asked) == 1 and reflection.reflection_source == "substrate_informed_pass"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    _reply("", reasoning=f"Draft verdict: {VERDICT} but wait", finish="length"),  # babbled to the cap
    _reply("", reasoning=VERDICT),                                                # a verdict only in the reasoning
    _reply(VERDICT[:-20], reasoning="r", finish="length"),                        # cut off inside the verdict
    _reply("not json", reasoning="r"),
    # Lapilli: the gateway refuses JSON that ran out of tokens, so exec reports a failed step (executor.gateway_error_step_failure).
    {"status": "fail", "error": "upstream_http_5xx:http_502: structured output was incomplete (finish_reason=length, 90 characters)"},
])
async def test_an_unusable_thinking_answer_is_asked_once_more_without_thinking(bad):
    good = json.dumps({**json.loads(VERDICT), "alignment_verdict": "misaligned"})
    reflection, asked = await _judge([bad, _reply(good)])
    assert [a["chat_template_kwargs"]["enable_thinking"] for a in asked] == [True, False]
    assert asked[1]["llm_route"] == asked[0]["llm_route"]  # still hecate
    assert "max_tokens" not in asked[1]
    assert (reflection.alignment_verdict, reflection.reflection_source) == ("misaligned", "substrate_informed_pass")


@pytest.mark.asyncio
async def test_two_unusable_answers_fail_closed():
    reflection, asked = await _judge([_reply("no"), _reply("no")])
    assert len(asked) == 2
    assert (reflection.alignment_verdict, reflection.reflection_source) == ("misaligned", "degraded_llm_failure_fallback")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    RuntimeError("timed out"),
    {"status": "fail", "error": "shed:host_resting"},
    _reply("[Error: context overflow on route=deep.thinker.v1]"),  # exec reports this as a success
])
async def test_a_failed_call_is_not_retried(failure):
    # A second try would double a 480 s wait, and a resting hecate would refuse it again.
    reflection, asked = await _judge([failure])
    assert len(asked) == 1 and reflection.reflection_source == "degraded_llm_failure_fallback"


@pytest.mark.asyncio
async def test_the_retry_only_gets_the_time_that_is_left(monkeypatch):
    # Hub stops waiting for a turn after a limit that counts one 480 s check.
    monkeypatch.setattr(finalize, "FINALIZE_THINKING_JUDGE_TOTAL_SEC", 0.0)
    reflection, asked = await _judge([_reply("no"), _reply(VERDICT)])
    assert reflection.reflection_source == "degraded_llm_failure_fallback"


@pytest.mark.asyncio
async def test_a_request_that_cannot_be_built_raises(monkeypatch):
    def broken(**_kw):
        raise ValueError("bad verb file")

    monkeypatch.setattr(finalize, "build_finalize_reflect_plan_request", broken)
    with pytest.raises(ValueError, match="bad verb file"):
        await _judge([])


@pytest.mark.asyncio
async def test_other_judges_are_still_asked_once():
    _, asked = await _judge([_reply("no")], label=None)
    assert len(asked) == 1
