"""What a camera showed Prime goes back to orion-mind and not into the published trace of the run (orion:cognition:trace is stored in a table)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app import main
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.prime.look_verb import SKILL
from orion.schemas.cortex.schemas import PlanExecutionResult, StepExecutionResult


def test_the_published_trace_holds_the_status_and_not_the_words(monkeypatch):
    sent = []

    async def publish(channel, envelope):
        sent.append((channel, envelope.model_dump_json()))
    monkeypatch.setattr(main, "svc", SimpleNamespace(bus=SimpleNamespace(publish=publish)))
    look = {"look_id": "look_" + "a" * 16, "status": "answered", "answer": "SECRET WORDS", "reason": None, "picture_at": "2026-12-25T12:00:00Z"}
    result = {SKILL: {"ok": True, "metadata": {"skill_name": SKILL, "skill_result": {"status": "answered", "look": look}}}}
    step = StepExecutionResult(status="success", verb_name=SKILL, step_name="look", order=0, latency_ms=1, node="n", result=result)
    res = PlanExecutionResult(verb_name=SKILL, request_id="r", status="success", steps=[step], final_text="The look ended: answered.")
    env = BaseEnvelope(kind="cortex.exec.request", source=ServiceRef(name="orion-mind"), payload={})
    asyncio.run(main._publish_cognition_trace_for_plan_result(corr_id="11111111-1111-4111-8111-111111111111", env=env, res=res))
    traces = [body for channel, body in sent if channel == main.settings.channel_cognition_trace_pub]
    assert len(traces) == 1 and look["look_id"] in traces[0]
    assert not [channel for channel, body in sent if "SECRET WORDS" in body]
    assert res.steps[0].result[SKILL]["metadata"]["skill_result"]["look"]["answer"] == "SECRET WORDS"     # the reply still has them


def test_the_words_of_a_wonder_call_stay_out_of_what_is_published(monkeypatch):
    """A second reading holds a position and a rival is one half of wonders test 2: neither may reach a trace Orion can read."""
    sent = []

    async def publish(channel, envelope):
        sent.append(envelope.model_dump_json())
    monkeypatch.setattr(main, "svc", SimpleNamespace(bus=SimpleNamespace(publish=publish)))
    step = StepExecutionResult(status="success", verb_name="wonder_move", step_name="llm_wonder_move", order=0, latency_ms=1, node="n",
                               result={"LLMGatewayService": {"content": "HOLD: SECRET WORDS"}})
    res = PlanExecutionResult(verb_name="wonder_move", request_id="r", status="success", steps=[step], final_text="HOLD: SECRET WORDS")
    env = BaseEnvelope(kind="cortex.exec.request", source=ServiceRef(name="orion-hub"), payload={})
    asyncio.run(main._publish_cognition_trace_for_plan_result(corr_id="11111111-1111-4111-8111-111111111111", env=env, res=res))
    assert sent and not [body for body in sent if "SECRET WORDS" in body]
