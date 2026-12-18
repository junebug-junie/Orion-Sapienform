"""The governor span wraps the motor, and only the trace id is kept for finalize."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import logging

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.harness.cortex_client import HarnessCortexClient
from orion.harness.runner import HarnessMotorResult, build_coalition_snapshot, build_draft_molecule
from orion.harness.tests.fixtures import make_repair_overlay, make_thought
from orion.schemas.cognition.answer_contract import AnswerContract
from orion.schemas.context_exec import ContextExecPermissionV1
from orion.schemas.harness_finalize import HarnessRunRequestV1, HarnessRunV1


def _request() -> HarnessRunRequestV1:
    return HarnessRunRequestV1(
        correlation_id="c-span",
        thought_event=make_thought(),
        user_message="hello",
        permissions=ContextExecPermissionV1(),
        answer_contract=AnswerContract(),
    )


def _motor(thought) -> HarnessMotorResult:
    molecule = build_draft_molecule(
        correlation_id="c-span",
        thought=thought,
        draft_text="draft",
        grammar_receipts=[],
        coalition_snapshot=build_coalition_snapshot(thought),
        repair_overlay=make_repair_overlay(),
    )
    return HarnessMotorResult(
        draft_text="draft",
        grammar_receipts=[],
        step_count=1,
        exit_code=None,
        draft_molecule=molecule,
    )


@pytest.mark.asyncio
async def test_motor_runs_inside_the_child_span_and_finalize_keeps_the_trace_id(caplog) -> None:
    import asyncio

    from app import bus_listener

    req = _request().model_copy(update={"reply_budget_sec": 0.01})
    seen: dict = {}
    made: list[HarnessCortexClient] = []

    @contextmanager
    def _span(*, trace_id, parent_span_id, correlation_id=None):
        seen["ids"] = (trace_id, parent_span_id)
        seen["correlation_id"] = correlation_id
        seen["open"] = True
        try:
            yield (trace_id, parent_span_id)
        finally:
            seen["open"] = False

    async def _run(*_args, **_kwargs):
        seen["ran_while_open"] = seen.get("open")
        await asyncio.sleep(0.05)
        return _motor(req.thought_event)

    def _factory(*args, **kwargs):
        client = HarnessCortexClient(*args, **kwargs)
        made.append(client)
        return client

    finalize = AsyncMock()
    tid = "ab" * 16
    sid = "cd" * 8
    with caplog.at_level(logging.INFO, logger="orion-harness-governor.bus"), \
            patch.object(bus_listener, "motor_span", _span), \
            patch.object(bus_listener, "HarnessRunner", return_value=AsyncMock(run=_run)), \
            patch.object(bus_listener, "HarnessCortexClient", side_effect=_factory), \
            patch.object(bus_listener, "load_turn_aliases", AsyncMock(return_value=([], None))), \
            patch.object(bus_listener, "_write_turn_end_record", AsyncMock()), \
            patch.object(bus_listener, "run_harness_finalize_chain", finalize):
        await bus_listener.handle_harness_run_request(
            AsyncMock(),
            req,
            reply_to="orion:harness:run:result:c-span",
            otel_trace_id=tid,
            otel_span_id=sid,
        )
    assert seen["ids"] == (tid, sid)
    assert seen["correlation_id"] == "c-span"
    assert seen["ran_while_open"] is True
    assert any(
        rec.message == f"harness_motor_span corr=c-span otel_trace_id={tid} otel_span_id={sid}"
        for rec in caplog.records
    )
    assert made[0].otel_trace_id == tid
    finalize.assert_not_awaited()


@pytest.mark.asyncio
async def test_bus_message_passes_the_two_ids_and_drops_the_rest() -> None:
    from app import bus_listener

    req = _request()
    seen: dict = {}

    async def _capture(*_args, **kwargs):
        seen.update(kwargs)
        return HarnessRunV1(
            correlation_id=req.correlation_id,
            final_text=None,
            finalize_ran=False,
            step_count=0,
            compliance_verdict="failed",
            grounding_status="captured",
        )

    env = BaseEnvelope(
        kind="harness.run.request.v1",
        source=ServiceRef(name="orion-hub"),
        correlation_id=uuid4(),
        reply_to="orion:harness:run:result:c-span",
        payload=req.model_dump(mode="json"),
        trace={
            "otel_trace_id": "ab" * 16,
            "otel_span_id": "cd" * 8,
            "degraded": True,
        },
    )

    class _Bus:
        class codec:
            @staticmethod
            def decode(_raw):
                return SimpleNamespace(ok=True, envelope=env)

    with patch.object(bus_listener, "handle_harness_run_request", _capture):
        await bus_listener._handle_bus_message(_Bus(), {"data": b"x"})
    assert seen["otel_trace_id"] == "ab" * 16
    assert seen["otel_span_id"] == "cd" * 8
    assert "degraded" not in seen
