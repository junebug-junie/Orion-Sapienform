"""A line said on autopilot is not stored, embedded or read back as Orion's reasoning."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import main
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.cortex.schemas import PlanExecutionResult

CORR = "11111111-1111-4111-8111-111111111111"


@pytest.mark.parametrize("verb, reasons", [("quick_ack", False), ("quick_mutter", False), ("chat_general", True)])
def test_neither_the_trace_table_nor_the_recent_traces_take_it(monkeypatch, verb, reasons):
    bus, kept = SimpleNamespace(publish=AsyncMock()), []
    monkeypatch.setattr(main, "svc", SimpleNamespace(bus=bus))
    monkeypatch.setattr(main, "get_trace_cache", lambda: SimpleNamespace(append=kept.append))
    env = BaseEnvelope(kind="cortex.exec.request", source=ServiceRef(name="t"), correlation_id=CORR, payload={})
    res = PlanExecutionResult(verb_name=verb, request_id="r", status="success", final_text="Mm, one sec.")
    asyncio.run(main._publish_cognition_trace_for_plan_result(corr_id=CORR, env=env, res=res))
    kinds = [call.args[1].kind for call in bus.publish.await_args_list]
    assert "cognition.trace" in kinds and (len(kinds) == 2) is reasons
    trace = bus.publish.await_args_list[0].args[1]
    asyncio.run(main.handle_trace(BaseEnvelope(
        kind="cognition.trace", source=ServiceRef(name="t"), correlation_id=CORR, payload=trace.payload.model_dump(mode="json"))))
    assert bool(kept) is reasons
