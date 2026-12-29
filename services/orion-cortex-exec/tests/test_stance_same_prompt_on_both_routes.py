"""The route by itself changes nothing in the prompt cortex-exec sends for a stance (check 0c of
docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md): the text sent to the gateway is compared, not the context.

Both routes get the same context here. So this proves that naming the fast route does not change the rendering. It does NOT
prove that a live thin turn has the context of a full turn, and it has not: it comes without Mind colouring and without the
intent head start (services/orion-thought/app/bus_listener.py), and its recall leaves lived memory out (app/pcr_chat_memory.py)."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from app.executor import call_step_services
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
from orion.schemas.cortex.schemas import ExecutionStep

STANCE = Path(__file__).resolve().parents[3] / "orion" / "cognition" / "prompts" / "stance_react.j2"
TURN = "I will send the photo in a minute."


def _request_for(route, **more):
    step = ExecutionStep(step_name="llm_stance_react", verb_name="stance_react", services=["LLMGatewayService"],
                         order=0, prompt_template=STANCE.read_text(encoding="utf-8"))
    ctx = {"mode": "brain", "session_id": "s-1", "user_message": TURN, "raw_user_text": TURN,
           "stance_inputs": {"user_message": TURN}, "association": {"attended_node_ids": ["hub:turn"]},
           "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False},
           **({"llm_route": route} if route else {}), **more}
    with patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(
        return_value=ChatResponsePayload(content='{"disposition":"proceed"}'))) as chat:
        asyncio.run(call_step_services(bus=MagicMock(), source=ServiceRef(name="test"), step=step, ctx=ctx,
                                       correlation_id="c-1"))
    return chat.await_args.kwargs["req"]


def _sent(route):
    req = _request_for(route)
    return req.route, [m.model_dump() for m in req.messages], {k: req.options.get(k) for k in (
        "temperature", "max_tokens", "response_format", "chat_template_kwargs")}


def test_the_fast_lane_is_sent_the_same_words_and_the_same_settings():
    (slow_route, *normal), (fast_route, *fast) = _sent(None), _sent("thin_turn")
    assert (slow_route, fast_route) == ("chat", "thin_turn")    # else both ran on one lane and this proves nothing
    assert TURN in str(normal[0]) and '"defer"' in str(normal[0])
    assert fast == normal


def test_the_gateway_drops_a_thin_stance_when_hub_no_longer_waits_for_it():
    """orion-thought names the limit (build_stance_react_context). Else a dead call waits in front of the full turn's."""
    assert _request_for("thin_turn", gateway_read_timeout_sec=60.0).options["gateway_read_timeout_sec"] == 60.0
    assert _request_for(None).options["gateway_read_timeout_sec"] > 60.0
