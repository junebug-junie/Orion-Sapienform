"""A structured verb that ends with nothing usable names the real cause (PR #6052).

Live 2026-12-22..29: the gateway answered journal.compose with raw.error="context_overflow" and an
"[Error: ...]" text. The step read as success, the text was refused as non-JSON, and every failed
walkway_grade act said "empty_runtime_terminal_output".
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.router import PlanRunner, _empty_structured_output_reason
from orion.core.bus.bus_schemas import ServiceRef
from orion.schemas.cortex.schemas import (
    ExecutionPlan,
    ExecutionStep,
    PlanExecutionArgs,
    PlanExecutionRequest,
    StepExecutionResult,
)

MESSAGE = "request (33107 tokens) exceeds the available context size (32768 tokens), try increasing it"
# The shape orion-llm-gateway's _context_overflow_result() returns (app/llm_backend.py).
OVERFLOW_REPLY = {
    "content": f"[Error: context overflow on circe-worker-fast: {MESSAGE}]",
    "raw": {"error": "context_overflow", "details": {"status_code": 400, "message": MESSAGE}},
}


def _run(monkeypatch, reply: dict):
    step = ExecutionStep(verb_name="journal.compose", step_name="draft_journal_entry", order=0,
                         services=["LLMGatewayService"])
    plan = ExecutionPlan(
        verb_name="journal.compose", label="x", description="", category="x", priority="normal",
        interruptible=True, can_interrupt_others=False, timeout_ms=1000, max_recursion_depth=1,
        steps=[step], metadata={"execution_depth": "0", "mode": "brain"},
    )
    result = StepExecutionResult(
        status="success", verb_name="journal.compose", step_name="draft_journal_entry", order=0,
        result={"LLMGatewayService": reply}, latency_ms=1, node="n", logs=[], error=None,
    )
    monkeypatch.setattr("app.router.call_step_services", AsyncMock(return_value=result))
    req = PlanExecutionRequest(
        plan=plan,
        args=PlanExecutionArgs(request_id="r", extra={"mode": "brain", "recall": {"enabled": False}}),
        context={"mode": "brain"},
    )
    return asyncio.run(PlanRunner().run_plan(
        MagicMock(), source=ServiceRef(name="x", version="0", node="n"), req=req,
        correlation_id="c-overflow", ctx={"mode": "brain"},
    ))


@pytest.mark.parametrize("reply, error", [
    (OVERFLOW_REPLY, f"context_overflow: {MESSAGE}"),
    ({"content": "I wrote prose, not JSON.", "raw": {"choices": [{"finish_reason": "stop"}]}},
     "structured_output_unparseable:finish_reason=stop"),
])
def test_an_unusable_structured_reply_names_its_cause(monkeypatch, reply, error):
    out = _run(monkeypatch, reply)
    assert out.status == "fail" and not out.final_text
    assert out.error == error


def _step(name: str, reply: dict) -> StepExecutionResult:
    return StepExecutionResult(status="success", verb_name="journal.compose", step_name=name, order=0,
                               result={"LLMGatewayService": reply}, latency_ms=1, node="n", logs=[], error=None)


@pytest.mark.parametrize("replies", [
    # the model answered in prose and raw still carries an error from another try
    [{"content": "I wrote prose, not JSON.", "raw": {"error": "context_overflow"}}],
    # an earlier call overflowed; the last one answered in prose
    [OVERFLOW_REPLY, {"content": "I wrote prose, not JSON.", "raw": {}}],
])
def test_a_stale_gateway_error_is_not_named_as_the_cause(replies):
    steps = [_step(f"s{i}", reply) for i, reply in enumerate(replies)]
    diag = {"structured_output_rejected": True, "provider_finish_reason": "stop"}
    assert _empty_structured_output_reason(steps, diag) == "structured_output_unparseable:finish_reason=stop"


def test_a_usable_structured_reply_has_no_error(monkeypatch):
    out = _run(monkeypatch, {"content": '{"mode":"digest","title":null,"body":"ok"}', "raw": {}})
    assert out.status == "success" and out.error is None
