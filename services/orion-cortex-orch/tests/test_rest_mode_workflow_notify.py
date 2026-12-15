"""A workflow the GPU pool refused because Orion rests is told as that. Any other failure stays one, also in a rest."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

REFUSED = "cortex_exec_missing_final_text step=x error=gpu_pool_unavailable:shed:host_resting"


@pytest.mark.parametrize("ok,text,error,kind,severity", [
    (False, "Workflow failed before completion.", REFUSED, "orion.workflow.resting", "info"),
    (False, REFUSED, "", "orion.workflow.resting", "info"),
    (False, "x", "github: 502", "orion.workflow.failed", "warning"),
    (False, "x", "gpu_pool_unavailable:deadline", "orion.workflow.failed", "warning"),
    (True, "x", "", "orion.workflow.completed", "info")])
def test_notice(monkeypatch, ok, text, error, kind, severity):
    from app import workflow_runtime as wr
    from orion.core.bus.bus_schemas import ServiceRef

    sent = []
    monkeypatch.setattr(wr, "NotifyClient", lambda **kw: SimpleNamespace(
        send=lambda n: sent.append(n) or SimpleNamespace(ok=True)))
    asyncio.run(wr._emit_workflow_notify(
        source=ServiceRef(name="orion-cortex-orch"), req=SimpleNamespace(context=SimpleNamespace(session_id="s")),
        workflow_id="w", workflow_name="Nightly", correlation_id="c", ok=ok, final_text=text, notify_on="completion",
        recipient_group="juniper_primary", execution_source="scheduler", error=error))
    [n] = sent
    assert (n.event_kind, n.severity) == (kind, severity)
