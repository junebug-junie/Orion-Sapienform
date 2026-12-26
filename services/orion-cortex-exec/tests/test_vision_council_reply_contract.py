"""What cortex-exec really hands back for vision_council_interpret (PR #5966, Orion's Q7).

The council's own tests cannot import this service, so they read a stored reply:
orion/cognition/tests/fixtures/vision_council_cortex_replies.json. This test runs the real
plan (verb YAML, plan runner, step executor, router text assembly) with only the gateway
faked, wraps it the way cortex-orch replies, and fails when the stored reply no longer
matches. The two cases where cortex-orch never reaches exec's answer come from
services/orion-cortex-orch/tests/test_vision_council_orch_refusals.py. Regenerate after a
deliberate change:

    UPDATE_VISION_COUNCIL_REPLIES=1 python -m pytest tests/test_vision_council_reply_contract.py
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.router import PlanRunner, _structured_output_expected
from orion.cognition.plan_loader import build_plan_for_verb
from orion.core.bus.bus_schemas import ChatResultPayload, ServiceRef
from orion.schemas.cortex.contracts import CortexClientResult
from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

VERB = "vision_council_interpret"
FIXTURE = Path(__file__).resolve().parents[3] / "orion/cognition/tests/fixtures/vision_council_cortex_replies.json"
MODEL = "/models/gguf/served-model.gguf"
# What the council sends. Its own test (services/orion-vision-council/tests/test_llm_cortex_request.py)
# fails when it sends anything else, so this file is written by hand, not by the update run.
REQUEST_OPTIONS = json.loads(FIXTURE.with_name("vision_council_cortex_request_options.json").read_text())
COUNCIL_BUDGET_SEC = REQUEST_OPTIONS["gateway_read_timeout_sec"]


def _completion(text: str, finish_reason: str) -> dict:
    return {
        "content": text,
        "model_used": MODEL,
        "raw": {"model": MODEL, "choices": [{"finish_reason": finish_reason, "message": {"content": text}}]},
    }


GATEWAY = {
    "served": _completion('{"scene_summary": "a desk"}', "stop"),
    "truncated": _completion('{"scene_summary": "a de', "length"),
    "shed": {
        "content": "",
        "raw": {"error": "gpu_pool_unavailable", "details": {"reason": "shed:cabinet_hot", "retry_after_sec": 45.0}},
    },
    "exec_timeout": TimeoutError("RPC timeout"),
}


def _reply(case: str) -> tuple[dict, dict]:
    messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "PROMPT"}]
    options = dict(REQUEST_OPTIONS)
    extra = {"mode": "brain", "options": options, "messages": messages, "recall": {"enabled": False}}
    answer = GATEWAY[case]
    chat = (
        AsyncMock(side_effect=answer)
        if isinstance(answer, Exception)
        else AsyncMock(return_value=ChatResultPayload.model_validate(answer))
    )
    with patch("app.executor.LLMGatewayClient.chat", new=chat):
        res = asyncio.run(
            PlanRunner().run_plan(
                AsyncMock(),
                source=ServiceRef(name="test", node="test", version="1.0"),
                req=PlanExecutionRequest(
                    plan=build_plan_for_verb(VERB, mode="brain"),
                    args=PlanExecutionArgs(request_id="r", extra=extra),
                    context={"messages": messages},
                ),
                correlation_id="00000000-0000-0000-0000-000000000001",
                ctx={"mode": "brain", "verb": VERB, "messages": messages, "options": options,
                     "recall": {"enabled": False}},
            )
        )
    # The fields cortex-orch copies onto its reply (services/orion-cortex-orch/app/main.py).
    reply = CortexClientResult(
        ok=res.status == "success",
        mode="brain",
        verb=VERB,
        status=res.status,
        final_text=res.final_text,
        memory_used=False,
        recall_debug={},
        steps=res.steps,
        error={"message": res.error} if res.error else None,
        metadata=res.metadata or {},
    ).model_dump(mode="json")
    keep = {k: reply[k] for k in ("ok", "verb", "status", "final_text", "error")}
    keep["steps"] = [{k: s[k] for k in ("status", "step_name", "result", "error")} for s in reply["steps"]]
    return keep, chat.await_args.kwargs


@pytest.mark.parametrize("case", sorted(GATEWAY))
def test_the_stored_reply_is_what_exec_returns(case: str) -> None:
    reply, _ = _reply(case)
    if os.environ.get("UPDATE_VISION_COUNCIL_REPLIES"):
        assert not os.environ.get("CI"), "CI compares the stored replies, it never rewrites them"
        stored = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
        stored[case] = reply
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
    assert json.loads(FIXTURE.read_text())[case] == reply


def test_the_call_keeps_its_route_and_exec_outlives_the_gateway_budget() -> None:
    _, sent = _reply("served")
    assert sent["req"].route == "metacog_perception"
    # Read by services/orion-llm-gateway/tests/test_lane_priority_ceiling.py: the gateway can still
    # move a call off the route exec named, by lane.
    assert sent["req"].options["llm_lane"] == "chat"
    assert sent["req"].options["allow_chat_fallback"] is False
    # Exec's own default is 512, and 9 in 10 scenes are longer than that (llm_call_usage, 12-18 to 12-25).
    assert sent["req"].options["max_tokens"] == REQUEST_OPTIONS["max_tokens"] == 2048
    assert sent["req"].options["gateway_read_timeout_sec"] == COUNCIL_BUDGET_SEC
    assert sent["timeout_sec"] > COUNCIL_BUDGET_SEC


def test_exec_never_repairs_this_verbs_json() -> None:
    """The council grades what the model wrote. Exec's JSON repair is for listed verbs only."""
    assert _structured_output_expected(VERB) is False
