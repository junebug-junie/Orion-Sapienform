"""Finalize carries the chat trace id and nothing else from the envelope."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from orion.harness.cortex_client import HarnessCortexClient
from orion.schemas.cortex.schemas import ExecutionPlan, PlanExecutionRequest


class _Bus:
    def __init__(self) -> None:
        self.env = None

    class codec:
        @staticmethod
        def decode(_msg):
            return SimpleNamespace(
                ok=True,
                envelope=SimpleNamespace(kind="cortex.exec.result", payload={"result": {"ok": True}}),
            )

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
        self.env = env
        return {"data": b"x"}


def _request() -> PlanExecutionRequest:
    return PlanExecutionRequest(plan=ExecutionPlan(verb_name="harness_finalize_reflect", steps=[]))


def test_execute_plan_sets_only_the_trace_id() -> None:
    bus = _Bus()
    client = HarnessCortexClient(
        bus,
        request_channel="orion:cortex:exec:request",
        result_prefix="orion:cortex:exec:result",
        otel_trace_id="AB" * 16,
    )

    async def _run():
        return await client.execute_plan(
            _request(), correlation_id="00000000-0000-4000-8000-000000000301"
        )

    assert asyncio.run(_run()) == {"ok": True}
    assert bus.env.trace == {"otel_trace_id": "ab" * 16}
    assert "otel_span_id" not in bus.env.trace


def test_execute_plan_omits_an_invalid_trace_id() -> None:
    bus = _Bus()
    client = HarnessCortexClient(
        bus,
        request_channel="orion:cortex:exec:request",
        result_prefix="orion:cortex:exec:result",
    )
    client.otel_trace_id = "not-a-trace"

    async def _run():
        await client.execute_plan(
            _request(), correlation_id="00000000-0000-4000-8000-000000000301"
        )

    asyncio.run(_run())
    assert bus.env.trace == {}
