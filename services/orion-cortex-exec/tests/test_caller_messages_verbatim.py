"""Background callers that moved onto cortex keep the messages they wrote.

The verb template would replace the system turn and add a guardrail. That moves
classify logprobs and topic-foundry JSON. caller_messages_verbatim skips both.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.executor import (
    VERBATIM_ONLY_VERBS,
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


def test_lease_turn_id_is_forwarded_to_the_gateway() -> None:
    # Issue #4740: topic foundry names its run's act for the GPU lease through cortex.
    assert "gateway_lease_turn_id" in _CALLER_GATEWAY_OPTION_KEYS


def test_new_verbs_skip_identity_injection() -> None:
    for verb in ("memory_turn_classify", "topic_foundry_extract", "vision_council_interpret", "chat_thread_keep"):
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
    for verb in ("memory_turn_classify", "topic_foundry_extract", "vision_council_interpret"):
        lane = resolve_llm_lane_for_step(
            step=SimpleNamespace(verb_name=verb),
            ctx={"mode": "brain", "options": {}},
            settings=SimpleNamespace(exec_lane="chat"),
        )
        assert lane["llm_lane"] == "background"
        assert lane["priority"] == "low"


def test_the_thread_keeper_is_in_every_list_but_the_one_that_changes_its_model() -> None:
    """On llm_lane=background the gateway sends every call to metacog_background. The model there failed the keeper's trial."""
    from app.llm_lane import _BACKGROUND_VERBS

    assert "chat_thread_keep" in VERBATIM_ONLY_VERBS and "chat_thread_keep" not in _BACKGROUND_VERBS
    reply = ChatResponsePayload(content='{"moves": []}', raw={"model": "the-one-that-answered", "choices": [{"finish_reason": "stop"}]}, meta={"pool_wait_ms": 7})
    step = ExecutionStep(step_name="llm_chat_thread_keep", verb_name="chat_thread_keep", services=["LLMGatewayService"], order=0, prompt_template="STUB")
    options = {"caller_messages_verbatim": True, "llm_route": "memory_distill", "llm_lane": "agent", "execution_lane": "background", "return_json": True,
               "max_tokens": 1200, "temperature": 0.1, "gateway_read_timeout_sec": 20.0, "gateway_pool_wait_sec": 900.0, "chat_template_kwargs": {"enable_thinking": False}}
    result, llm_chat = _run_hop(step, {"mode": "brain", "verb": "chat_thread_keep", "messages": [{"role": "user", "content": "THE PROMPT"}], "options": options}, reply)
    sent = llm_chat.await_args.kwargs["req"]
    assert sent.route == "memory_distill" and sent.options["llm_lane"] == "agent" and [m.content for m in sent.messages] == ["THE PROMPT"]
    assert sent.options["gateway_pool_wait_sec"] == 900.0 and sent.options["max_tokens"] == 1200 and sent.options["chat_template_kwargs"] == {"enable_thinking": False}
    block = result.result["LLMGatewayService"]      # the caller reads who answered, and how long the seat took, out of the step
    assert result.status == "success" and block["raw"]["model"] == "the-one-that-answered" and block["meta"]["pool_wait_ms"] == 7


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


def _run_hop(step, ctx, reply):
    with patch(
        "app.executor.LLMGatewayClient.chat",
        new=AsyncMock(return_value=reply),
    ) as llm_chat:
        result = asyncio.run(
            call_step_services(
                bus=AsyncMock(),
                source=ServiceRef(name="test", node="test", version="1.0"),
                step=step,
                ctx=ctx,
                correlation_id=str(uuid4()),
            )
        )
    return result, llm_chat


def test_verbatim_only_verb_without_the_flag_never_reaches_the_gateway() -> None:
    """Orion round 2, Q4: a lost flag must fail the hop, not send the stub prompt."""
    for verb in sorted(VERBATIM_ONLY_VERBS):
        step = ExecutionStep(
            step_name=f"llm_{verb}",
            verb_name=verb,
            services=["LLMGatewayService"],
            order=0,
            prompt_template="STUB PROMPT WITH NO TURN",
        )
        ctx = {
            "mode": "brain",
            "verb": verb,
            "messages": [{"role": "user", "content": "USER_PROMPT_KEEP"}],
            "options": {"llm_route": "quick_background", "return_logprobs": True},
        }
        result, llm_chat = _run_hop(step, ctx, ChatResponsePayload(content="NOVEL: NO"))
        assert result.status == "fail", verb
        assert "verbatim_flag_missing" in str(result.error or result.logs), verb
        llm_chat.assert_not_awaited()


def test_verbatim_only_verbs_are_exactly_the_stub_templates() -> None:
    """Every stub .j2 is guarded, and every guarded verb has a stub .j2."""
    import yaml

    root = Path(__file__).resolve().parents[3] / "orion" / "cognition"
    stubs = set()
    for verb_file in (root / "verbs").glob("*.yaml"):
        data = yaml.safe_load(verb_file.read_text()) or {}
        template = data.get("prompt_template")
        if not template:
            continue
        path = root / "prompts" / template
        if path.exists() and "Unused when options.caller_messages_verbatim" in path.read_text():
            stubs.add(data.get("name"))
    assert stubs == set(VERBATIM_ONLY_VERBS)


def test_shed_refusal_survives_exec_and_the_orch_result_shape() -> None:
    """Orion round 2, Q3: the real exec failure path, wrapped the way orch replies.

    The gateway answers a shed refusal with empty content and raw.error. Exec
    fails the step but keeps that block on steps[].result.LLMGatewayService.
    The foundry adapter must still find shed:cabinet_hot there.
    """
    from orion.cognition.cortex_payload_extract import gateway_chat_fields_from_cortex_payload
    from orion.core.bus.bus_schemas import ChatResultPayload
    from orion.gpu_pool.shed_backoff import gateway_shed_refusal
    from orion.schemas.cortex.contracts import CortexClientResult

    step = ExecutionStep(
        step_name="llm_topic_foundry_extract",
        verb_name="topic_foundry_extract",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="unused",
    )
    ctx = {
        "mode": "brain",
        "verb": "topic_foundry_extract",
        "messages": [
            {"role": "system", "content": "SYSTEM_PROMPT_KEEP"},
            {"role": "user", "content": "USER_PROMPT_KEEP"},
        ],
        "options": {"caller_messages_verbatim": True, "llm_route": "quick_background", "return_json": True},
    }
    refusal = ChatResponsePayload(
        content="",
        raw={
            "error": "gpu_pool_unavailable",
            "details": {"reason": "shed:cabinet_hot", "retry_after_sec": 45.0},
        },
    )
    step_result, _ = _run_hop(step, ctx, refusal)
    assert step_result.status == "fail"

    reply = CortexClientResult(
        ok=False,
        mode="brain",
        verb="topic_foundry_extract",
        status="fail",
        final_text=None,
        steps=[step_result],
        error={"message": step_result.error},
    ).model_dump(mode="json")
    fields = gateway_chat_fields_from_cortex_payload(reply)
    assert fields["content"] == ""
    shed = gateway_shed_refusal(ChatResultPayload(content=None, raw=fields["raw"]))
    assert shed == ("shed:cabinet_hot", 45.0)
