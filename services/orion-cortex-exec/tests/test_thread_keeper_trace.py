"""An answer of the thread keeper is made of chat words. It goes back to the keeper, and no copy goes to the trace tables or the vector store."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app import main
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.verbs.models import VerbResultV1
from orion.schemas.cortex.schemas import PlanExecutionResult, StepExecutionResult


@pytest.mark.parametrize("verb, private", [("chat_thread_keep", True), ("self_study", False)])
def test_no_chat_word_is_published_beside_the_reply(monkeypatch, verb, private):
    sent = []

    async def publish(channel, envelope):
        sent.append((channel, envelope.model_dump_json()))

    monkeypatch.setattr(main, "svc", SimpleNamespace(bus=SimpleNamespace(publish=publish)))
    step = StepExecutionResult(status="success", verb_name=verb, step_name="keep", order=0, latency_ms=1, node="n", result={"LLMGatewayService": {"content": "SECRET WORDS"}})
    res = PlanExecutionResult(verb_name=verb, request_id="r", status="success", steps=[step], final_text="SECRET WORDS", reasoning_content="SECRET WORDS")
    env = BaseEnvelope(kind="cortex.exec.request", source=ServiceRef(name="t"), payload={})
    asyncio.run(main._publish_cognition_trace_for_plan_result(corr_id="11111111-1111-4111-8111-111111111111", env=env, res=res))
    channels = [channel for channel, _ in sent]
    if private:
        assert channels == [main.settings.channel_cognition_trace_pub] and "SECRET" not in sent[0][1] and "chat_thread_keep:redacted" in sent[0][1]
    else:      # the same result of another verb is published on both, or this test would see nothing
        assert channels == [main.settings.channel_cognition_trace_pub, main.settings.channel_metacog_trace_pub] and all("SECRET WORDS" in body for _, body in sent)
    assert res.final_text == "SECRET WORDS"      # the reply still has them


@pytest.mark.parametrize("verb, private", [("chat_thread_keep", True), ("self_study", False)])
def test_the_result_goes_to_the_one_who_asked_and_not_to_the_shared_channel(monkeypatch, verb, private):
    sent = []

    async def publish(channel, envelope):
        sent.append((channel, envelope.model_dump_json()))

    async def run(*_a, **_k):
        return VerbResultV1(verb="legacy.plan", ok=True, request_id="r", output={"result": {
            "verb_name": verb, "request_id": "r", "status": "success", "steps": [], "mode": "brain", "final_text": "SECRET WORDS"}})

    monkeypatch.setattr(main, "svc", SimpleNamespace(bus=SimpleNamespace(publish=publish)))
    monkeypatch.setattr(main, "verb_runtime", SimpleNamespace(handle_request=run))
    asyncio.run(main.handle_verb_request(BaseEnvelope(
        kind="verb.request", source=ServiceRef(name="t"), correlation_id="11111111-1111-4111-8111-111111111111", reply_to="orion:verb:result:mine:r",
        payload={"trigger": "legacy.plan", "request_id": "r", "payload": {"plan": {"verb_name": verb, "steps": []}, "args": {"request_id": "r"}, "context": {}}})))
    with_words = {channel for channel, body in sent if "SECRET WORDS" in body}
    assert "orion:verb:result:mine:r" in with_words and ("orion:verb:result" in with_words) is not private
    assert not private or with_words == {"orion:verb:result:mine:r"}
