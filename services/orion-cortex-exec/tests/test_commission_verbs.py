"""The two verbs of work Prime commissions (issue #5159, step 7b): what they send to the gateway, and what they refuse to send."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from app.executor import METADATA_PROMPT_VERBS, call_step_services
from orion.cognition.plan_loader import build_plan_for_verb
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
from orion.curiosity.replica.evals.run_review_eval import live_body


def _run(verb: str, metadata: dict):
    """The verb's own plan step, with what services/orion-durable-runs/app/runner.py verb_payload sends for it."""
    [step] = build_plan_for_verb(verb, mode="brain").steps
    ctx = {"mode": "brain", "verb": verb, "messages": [{"role": "user", "content": verb}], "raw_user_text": verb, "metadata": metadata,
           "options": {"max_tokens": 1200, "policy_dispatch_only": True, "chat_template_kwargs": {"enable_thinking": False},
                       "llm_route": "metacog_background", "execution_lane": "background", "llm_lane": "chat", "skip_brain_reply_context": True}}
    with patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(return_value=ChatResponsePayload(content="{}"))) as chat:
        got = asyncio.run(call_step_services(bus=AsyncMock(), source=ServiceRef(name="test", node="test", version="1.0"), step=step, ctx=ctx,
                                             correlation_id=str(uuid4())))
    return got, chat


def test_the_review_eval_makes_the_call_the_verb_makes():
    got, chat = _run("review_finding", {"commission_prompt": "Judge this.\nTHE FINDING: a and b"})
    assert got.status == "success"
    sent, body = chat.await_args.kwargs["req"], live_body("Judge this.\nTHE FINDING: a and b")
    assert [(m.role, m.content) for m in sent.messages] == [(m["role"], m["content"]) for m in body["messages"]]
    assert {k: sent.options[k] for k in ("temperature", "max_tokens", "stream", "chat_template_kwargs")} == {k: v for k, v in body.items() if k != "messages"}
    assert sent.route == "metacog_background"


@pytest.mark.parametrize("verb", sorted(METADATA_PROMPT_VERBS))
@pytest.mark.parametrize("metadata", [{}, {"commission_prompt": ""}, {"commission_prompt": " \n"}])
def test_a_prompt_that_did_not_arrive_is_never_sent(verb, metadata):
    got, chat = _run(verb, metadata)
    assert got.status == "fail" and "commission_prompt_missing" in str(got.error or got.logs)
    chat.assert_not_awaited()
