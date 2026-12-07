"""Background callers that moved onto cortex keep the messages they wrote.

The verb template would replace the system turn and add a guardrail. That moves
classify logprobs and topic-foundry JSON. caller_messages_verbatim skips both.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.executor import (
    _CALLER_GATEWAY_OPTION_KEYS,
    _gateway_read_timeout_sec,
    _verbatim_caller_messages,
    brain_reply_context_skipped,
    call_step_services,
)
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
from orion.schemas.cortex.schemas import ExecutionStep


def test_verbatim_messages_keep_system_and_user_and_skip_the_guardrail() -> None:
    messages = _verbatim_caller_messages(
        [
            {"role": "system", "content": "SYSTEM_PROMPT_KEEP"},
            {"role": "user", "content": "USER_PROMPT_KEEP"},
        ]
    )
    assert messages[0]["content"] == "SYSTEM_PROMPT_KEEP"
    assert messages[1]["content"] == "USER_PROMPT_KEEP"
    assert all("do not claim prior work" not in str(m.get("content") or "").lower() for m in messages)


def test_caller_timeout_wins_over_the_45s_floor() -> None:
    assert _gateway_read_timeout_sec({"gateway_read_timeout_sec": 8.0}, 180.0) == 8.0
    assert _gateway_read_timeout_sec({"options": {"gateway_read_timeout_sec": 8}}, 180.0) == 8.0
    assert _gateway_read_timeout_sec({}, 180.0) == 175.0


def test_logprob_and_spark_skip_keys_are_forwarded() -> None:
    for key in ("return_logprobs", "logprobs_top_k", "logprob_summary_only", "skip_spark_candidate_publish"):
        assert key in _CALLER_GATEWAY_OPTION_KEYS


def test_new_verbs_skip_identity_injection() -> None:
    for verb in ("memory_turn_classify", "topic_foundry_extract"):
        assert brain_reply_context_skipped(verb, {"mode": "brain"}) is True


def test_verbatim_hop_sends_caller_messages_logprobs_and_timeout() -> None:
    step = ExecutionStep(
        step_name="llm_memory_turn_classify",
        verb_name="memory_turn_classify",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="THIS TEMPLATE MUST NOT REPLACE THE CALLER",
    )
    source = ServiceRef(name="test", node="test", version="1.0")
    ctx = {
        "mode": "brain",
        "messages": [
            {"role": "system", "content": "SYSTEM_PROMPT_KEEP"},
            {"role": "user", "content": "USER_PROMPT_KEEP"},
        ],
        "caller_messages_verbatim": True,
        "llm_route": "metacog_background",
        "return_logprobs": True,
        "logprobs_top_k": 8,
        "logprob_summary_only": False,
        "skip_spark_candidate_publish": True,
        "gateway_read_timeout_sec": 8.0,
        "max_tokens": 24,
        "temperature": 0.0,
        "options": {"caller_messages_verbatim": True},
    }
    with patch(
        "app.executor.LLMGatewayClient.chat",
        new=AsyncMock(return_value=ChatResponsePayload(content="NOVEL: NO")),
    ) as llm_chat:
        result = asyncio.run(
            call_step_services(
                bus=AsyncMock(),
                source=source,
                step=step,
                ctx=ctx,
                correlation_id=str(uuid4()),
            )
        )

    assert result.status == "success"
    sent = llm_chat.await_args.kwargs["req"]
    assert sent.route == "metacog_background"
    assert sent.messages[0].content == "SYSTEM_PROMPT_KEEP"
    assert sent.messages[1].content == "USER_PROMPT_KEEP"
    assert sent.options["return_logprobs"] is True
    assert sent.options["logprobs_top_k"] == 8
    assert sent.options["logprob_summary_only"] is False
    assert sent.options["skip_spark_candidate_publish"] is True
    assert sent.options["gateway_read_timeout_sec"] == 8.0
    assert sent.options["max_tokens"] == 24
    assert sent.options["temperature"] == 0.0
    assert "THIS TEMPLATE MUST NOT REPLACE" not in sent.messages[0].content
