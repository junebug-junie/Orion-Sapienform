import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.executor import call_step_services
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
from orion.schemas.cortex.schemas import ExecutionStep


def _base_ctx(mode: str = "brain") -> dict:
    return {
        "mode": mode,
        "messages": [{"role": "user", "content": "hello"}],
        "raw_user_text": "hello",
        "session_id": "s-test",
    }


def test_harness_finalize_reflect_empty_context_falls_back_to_agent_route() -> None:
    """The verb defaults to agent when finalize omitted its owner stamp."""
    step = ExecutionStep(
        step_name="llm_harness_finalize_reflect",
        verb_name="harness_finalize_reflect",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="{{ raw_user_text }}",
    )
    source = ServiceRef(name="test", node="test", version="1.0")

    with patch(
        "app.executor.LLMGatewayClient.chat",
        new=AsyncMock(return_value=ChatResponsePayload(content='{"verdict":"aligned"}')),
    ) as llm_chat:
        result = asyncio.run(
            call_step_services(
                bus=MagicMock(),
                source=source,
                step=step,
                ctx=_base_ctx(),
                correlation_id=str(uuid4()),
            )
        )

    assert result.status == "success"
    sent_req = llm_chat.await_args.kwargs["req"]
    assert sent_req.route == "agent"
    assert sent_req.options["verb"] == "harness_finalize_reflect"


def test_orion_response_repair_empty_context_falls_back_to_agent_route() -> None:
    """The verb defaults to agent when finalize omitted its owner stamp."""
    step = ExecutionStep(
        step_name="llm_orion_response_repair",
        verb_name="orion_response_repair",
        services=["LLMGatewayService"],
        order=0,
        prompt_template="{{ raw_user_text }}",
    )
    source = ServiceRef(name="test", node="test", version="1.0")

    with patch(
        "app.executor.LLMGatewayClient.chat",
        new=AsyncMock(return_value=ChatResponsePayload(content="final voice")),
    ) as llm_chat:
        result = asyncio.run(
            call_step_services(
                bus=MagicMock(),
                source=source,
                step=step,
                ctx=_base_ctx(),
                correlation_id=str(uuid4()),
            )
        )

    assert result.status == "success"
    sent_req = llm_chat.await_args.kwargs["req"]
    assert sent_req.route == "agent"
    assert sent_req.options["verb"] == "orion_response_repair"
