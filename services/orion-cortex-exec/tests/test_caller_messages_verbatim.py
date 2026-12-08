"""Background callers that moved onto cortex keep the messages they wrote.

The verb template would replace the system turn and add a guardrail. That moves
classify logprobs and topic-foundry JSON. caller_messages_verbatim skips both.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.executor import (
    _CALLER_GATEWAY_OPTION_KEYS,
    _gateway_read_timeout_sec,
    _resolve_llm_chat_max_tokens,
    _verbatim_caller_messages,
    _wants_json_output,
    brain_reply_context_skipped,
    call_step_services,
)
from app.llm_lane import resolve_llm_lane_for_step
from app.settings import settings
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


def test_verbatim_options_max_tokens_win_and_other_verbs_keep_their_cap() -> None:
    step = ExecutionStep(
        step_name="llm_memory_turn_classify",
        verb_name="memory_turn_classify",
        services=["LLMGatewayService"],
        order=0,
    )
    got, _, source = _resolve_llm_chat_max_tokens(
        step,
        {"options": {"caller_messages_verbatim": True, "max_tokens": 24}},
    )
    assert got == 24
    assert source == "options.max_tokens"
    got_default, _, source_default = _resolve_llm_chat_max_tokens(
        step,
        {"options": {"max_tokens": 24}},
    )
    assert got_default == int(settings.llm_chat_max_tokens_default)
    assert source_default == "settings.llm_chat_max_tokens_default"


def test_verbatim_options_return_json_is_seen_and_other_verbs_are_not() -> None:
    assert _wants_json_output({"options": {"caller_messages_verbatim": True, "return_json": True}}) is True
    assert _wants_json_output({"options": {"return_json": True}}) is False
    assert _wants_json_output({"return_json": True}) is True


def test_new_verbs_stamp_background_even_on_a_chat_container() -> None:
    for verb in ("memory_turn_classify", "topic_foundry_extract"):
        lane = resolve_llm_lane_for_step(
            step=SimpleNamespace(verb_name=verb),
            ctx={"mode": "brain", "options": {}},
            settings=SimpleNamespace(exec_lane="chat"),
        )
        assert lane["llm_lane"] == "background"
        assert lane["priority"] == "low"


def test_verbatim_hop_sends_caller_messages_logprobs_and_timeout() -> None:
    step = ExecutionStep(
        step_name="llm_memory_turn_classify",
        verb_name="memory_turn_classify",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="THIS TEMPLATE MUST NOT REPLACE THE CALLER",
    )
    source = ServiceRef(name="test", node="test", version="1.0")
    # Shape orch actually delivers: caller keys live under options, not ctx top level.
    ctx = {
        "mode": "brain",
        "verb": "memory_turn_classify",
        "messages": [
            {"role": "system", "content": "SYSTEM_PROMPT_KEEP"},
            {"role": "user", "content": "USER_PROMPT_KEEP"},
        ],
        "options": {
            "caller_messages_verbatim": True,
            "llm_route": "metacog_background",
            "execution_lane": "background",
            "return_logprobs": True,
            "logprobs_top_k": 8,
            "logprob_summary_only": False,
            "skip_spark_candidate_publish": True,
            "gateway_read_timeout_sec": 8.0,
            "max_tokens": 24,
            "temperature": 0.0,
        },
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
    assert sent.options["llm_lane"] == "background"
    assert sent.options["priority"] == "low"
    assert "THIS TEMPLATE MUST NOT REPLACE" not in sent.messages[0].content


def test_foundry_shaped_options_keep_temperature_json_and_token_cap() -> None:
    step = ExecutionStep(
        step_name="llm_topic_foundry_extract",
        verb_name="topic_foundry_extract",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="THIS TEMPLATE MUST NOT REPLACE THE CALLER",
    )
    source = ServiceRef(name="test", node="test", version="1.0")
    ctx = {
        "mode": "brain",
        "verb": "topic_foundry_extract",
        "messages": [
            {"role": "system", "content": "SYSTEM_PROMPT_KEEP"},
            {"role": "user", "content": "USER_PROMPT_KEEP"},
        ],
        "options": {
            "caller_messages_verbatim": True,
            "llm_route": "quick_background",
            "execution_lane": "background",
            "temperature": 0,
            "return_json": True,
            "max_tokens": 200,
            "gateway_read_timeout_sec": 60,
        },
    }
    with patch(
        "app.executor.LLMGatewayClient.chat",
        new=AsyncMock(return_value=ChatResponsePayload(content='{"ok": true}')),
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
    assert sent.route == "quick_background"
    assert sent.options["temperature"] == 0.0
    assert sent.options["return_json"] is True
    assert sent.options["max_tokens"] == 200
    assert sent.options["gateway_read_timeout_sec"] == 60.0
    assert sent.options["llm_lane"] == "background"
    assert sent.messages[0].content == "SYSTEM_PROMPT_KEEP"
