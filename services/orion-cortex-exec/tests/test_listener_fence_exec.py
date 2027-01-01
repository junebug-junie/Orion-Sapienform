"""Acceptance check 2 in cortex-exec: what it builds for a plan by itself is built for Juniper, and for nobody else."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock

import pytest

from app import router
from orion.core.bus.bus_schemas import ServiceRef
from orion.core.verbs.registry import registry
from orion.schemas.cortex.schemas import ExecutionPlan, ExecutionStep, PlanExecutionArgs, PlanExecutionRequest, StepExecutionResult
from orion.schemas.listener import ListenerV1, juniper_alone
from orion.schemas.thought import GroundingCapsuleV1

SOMEONE = "person-1b4e28ba-2fa1-5d2b-883f-0016d3cca427"
LISTENERS = [ListenerV1(kind="someone", people=[SOMEONE]), ListenerV1(kind="several", people=["juniper", SOMEONE]),
             ListenerV1(kind="unknown"), ListenerV1(kind="public")]

# Other files in this folder drop ``app`` from sys.modules while they are collected. What the service imports at call time then comes from a
# second copy of it, which the patches here never reached. So each test runs with the copy that this file imported, and only that.
APP = {name: module for name, module in sys.modules.items() if name == "app" or name.startswith("app.")}


@pytest.fixture(autouse=True)
def one_copy_of_the_service(monkeypatch):
    monkeypatch.setattr(registry, "_verbs", {})     # one for the whole process; a second copy may not register its verbs again
    monkeypatch.setattr(router.settings, "chat_pcr_enabled", False)     # conftest.py sets it on the copy that is there when the session starts

    def swap(modules):
        was = {name: sys.modules.pop(name) for name in list(sys.modules) if name == "app" or name.startswith("app.")}
        sys.modules.update(modules)
        return was

    was = swap(APP)
    yield
    APP.update(swap(was))


def mark(name: str) -> str:
    return f"MARK-{name}-END"


def _result(step_name, result):
    return StepExecutionResult(status="success", verb_name="stance_react", step_name=step_name, order=0, result=result, latency_ms=1,
                               node="n", logs=[], error=None)


def run(monkeypatch, listener):
    """(what the model step saw, what came back)"""
    seen = {}

    async def brain(ctx):
        ctx["chat_stance_inputs"] = {"said": mark("brain_context")}

    async def recall(*a, **k):
        a_ctx = next(x for x in [*a, *k.values()] if isinstance(x, dict) and "raw_user_text" in x)
        # One of them is a memory of words that Juniper brought (orion/schemas/carried.py). It comes by recall, as any other.
        a_ctx["memory_digest"] = mark("recall") + " Juniper showed me a comment by reddit:pear_fan, who says " + mark("words_juniper_brought")
        return _result("recall", {"RecallService": {"count": 1}}), {"count": 1}, mark("recall")

    async def model(*a, **k):
        seen["ctx"] = str(next(x for x in [*a, *k.values()] if isinstance(x, dict) and "raw_user_text" in x))
        return _result("llm_stance_react", {"LLMGatewayService": {"content": '{"imperative":"Stay present.","tone":"warm"}'}})

    monkeypatch.setattr(router, "prepare_brain_reply_context", brain)
    monkeypatch.setattr(router, "run_recall_step", recall)
    monkeypatch.setattr(router, "call_step_services", model)
    monkeypatch.setattr(router, "assemble_stance_grounding", AsyncMock(return_value=GroundingCapsuleV1(memory_digest=mark("grounding_capsule"))))
    plan = ExecutionPlan(
        verb_name="stance_react", label="stance_react", description="", category="x", priority="normal", interruptible=True,
        can_interrupt_others=False, timeout_ms=1000, max_recursion_depth=1, metadata={"mode": "brain"},
        steps=[ExecutionStep(verb_name="stance_react", step_name="llm_stance_react", description="", order=0, services=["LLMGatewayService"],
                             requires_memory=True)])
    ctx = {"mode": "brain", "raw_user_text": "how are you?", "mind_coloring": {"m": mark("mind_reading")},
           **({"listener": listener.model_dump(mode="json")} if listener else {})}
    result = asyncio.run(router.PlanRunner().run_plan(
        bus=object(), source=ServiceRef(name="x", version="0", node="n"), correlation_id="c-1", ctx=ctx,
        req=PlanExecutionRequest(plan=plan, args=PlanExecutionArgs(request_id="r1", extra={"mode": "brain", "recall": {"enabled": True}}),
                                 context=ctx)))
    return seen["ctx"] + " CAME BACK: " + str(result.model_dump(mode="json"))


EXECS = {"brain_context", "recall", "grounding_capsule", "mind_reading"}


@pytest.mark.parametrize("listener", [None, juniper_alone()])
def test_for_juniper_every_marker_arrives(monkeypatch, listener):
    text = run(monkeypatch, listener)
    assert {n for n in EXECS if mark(n) in text} == EXECS and mark("words_juniper_brought") in text


@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
def test_for_anybody_else_none_does(monkeypatch, listener):
    text = run(monkeypatch, listener)
    assert not {n for n in EXECS if mark(n) in text} and "how are you?" in text and "pear_fan" not in text
    assert f"'listener_applied': '{listener.kind}'" in text.split(" CAME BACK: ")[1], "orion-thought ends the turn without it"


def test_for_juniper_it_says_nothing_about_a_fence(monkeypatch):
    assert "listener_applied" not in run(monkeypatch, None)


@pytest.mark.parametrize("ctx, channels", [
    ({}, 2), ({"listener": {"kind": "unknown"}}, 1), ({"keep_nothing": True}, 0), ({"keep_nothing": "false"}, 2)])
def test_what_is_kept_of_a_plan(monkeypatch, ctx, channels):
    """The trace holds the prompt and the answer. The second record is embedded, and comes back by recall in Juniper's turns."""
    from types import SimpleNamespace

    from app import main
    from orion.core.bus.bus_schemas import BaseEnvelope
    from orion.schemas.cortex.schemas import PlanExecutionResult

    sent = []

    async def publish(channel, envelope):
        sent.append(channel)

    monkeypatch.setattr(main, "svc", SimpleNamespace(bus=SimpleNamespace(publish=publish)))
    result = PlanExecutionResult(
        verb_name="chat_general", request_id="r", status="success", blocked=False, steps=[], final_text="THE ANSWER", mode="brain",
        metadata={"reasoning_trace": {"content": "THE THOUGHT"}})
    env = BaseEnvelope(kind="x", source=ServiceRef(name="x", version="0", node="n"), payload={})
    monkeypatch.setattr(main, "is_autopilot_verb", lambda verb: False)
    asyncio.run(main._publish_cognition_trace_for_plan_result(corr_id="00000000-0000-4000-8000-000000000001", env=env, res=result, ctx=ctx))
    assert len(sent) == channels


@pytest.mark.parametrize("ctx, copied", [
    ({}, True), ({"listener": {"kind": "juniper", "people": ["juniper"]}}, True), ({"listener_applied": "unknown"}, False), ({"keep_nothing": True}, False)])
def test_the_gateway_is_told_to_send_no_copy_on(monkeypatch, ctx, copied):
    """orion-llm-gateway publishes the prompt and the answer again, for the spark reader and for the vector store."""
    from app import executor
    from orion.core.bus.bus_schemas import ChatResultPayload

    asked = AsyncMock(return_value=ChatResultPayload(content="final"))
    monkeypatch.setattr(executor.LLMGatewayClient, "chat", asked)
    step = ExecutionStep(verb_name="stance_react", step_name="llm_stance_react", description="", order=0, services=["LLMGatewayService"],
                         prompt_template="hello")
    asyncio.run(executor.call_step_services(AsyncMock(), source=ServiceRef(name="x", version="0", node="n"), step=step,
                                            ctx={"raw_user_text": "hi", "messages": [{"role": "user", "content": "hi"}], **ctx}, correlation_id="c-1"))
    options = asked.await_args.kwargs["req"].options
    assert [options.get(k) is True for k in ("skip_spark_candidate_publish", "skip_embedding_publish")] == [not copied] * 2


def test_a_log_line_holds_no_words_of_a_turn_that_is_not_kept(caplog):
    from app import current_turn_llm_signals as signals
    from orion.core.bus.not_kept import keeping_nothing

    caplog.set_level("DEBUG")
    for kept in (True, False):
        caplog.clear()
        with keeping_nothing(not kept):
            assert ("quillfeather" in router._rejected_preview({"structured_rejection_preview": "a quillfeather"})) is kept
            signals._filter_candidates([{"phrase": "quillfeather", "type": "concept"}, {"phrase": "Quillfeather", "type": "person"}])
        assert ("quillfeather" in caplog.text.lower()) is kept


@pytest.mark.asyncio
async def test_an_unreadable_answer_of_the_small_model_is_not_logged_either(caplog, monkeypatch):
    from app import current_turn_llm_signals as signals
    from orion.core.bus.not_kept import keeping_nothing

    monkeypatch.setattr(signals, "_BUS", object())
    monkeypatch.setattr(signals, "_llm_call", AsyncMock(return_value="no form at all, about a quillfeather"))
    for kept in (True, False):
        caplog.clear()
        with keeping_nothing(not kept):
            await signals.populate_current_turn_llm_signals({"user_message": "hello"})
        assert "malformed_output" in caplog.text and ("quillfeather" in caplog.text) is kept
