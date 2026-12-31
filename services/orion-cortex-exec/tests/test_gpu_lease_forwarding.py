"""A durable run's GPU pool hold ref survives the existing Cortex Exec -> Gateway seam."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.executor import call_step_services
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
from orion.schemas.cortex.schemas import ExecutionStep


def _run_finalize_step(ctx, *, step_timeout_ms: int = 60000):
    step = ExecutionStep(step_name="llm_harness_finalize_reflect", verb_name="harness_finalize_reflect",
                         services=["LLMGatewayService"], order=0, prompt_template="{{ raw_user_text }}",
                         timeout_ms=step_timeout_ms)
    base = {"mode": "brain", "session_id": "study-session", "raw_user_text": "Evaluate this study result.",
            "messages": [{"role": "user", "content": "Evaluate this study result."}]}
    with patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(
        return_value=ChatResponsePayload(content='{"verdict":"aligned"}')
    )) as chat:
        result = asyncio.run(call_step_services(bus=MagicMock(), source=ServiceRef(name="test"),
                            step=step, ctx={**base, **ctx}, correlation_id=str(uuid4())))
    assert result.status == "success"
    return chat.await_args.kwargs["req"], chat.await_args.kwargs["timeout_sec"]


@pytest.mark.parametrize("location", ["options", "context"])
@pytest.mark.parametrize("override,expected_route", [(None, "agent"), ("agent", "agent"), ("chat", "chat"),
                                                     ("AGENT", "agent"), ("not-a-route", "agent")])
def test_gpu_pool_hold_ref_reaches_gateway_as_options_gpu_lease(location, override, expected_route):
    """Stage 4.4: the run's hold ref rides to the gateway (which attaches the call to the hold). With
    no explicit route the call names the hold's work-class route, never the role ("agent-gpu2")."""
    ref = {"lease_id": "hold-1", "generation": 3, "role": "agent-gpu2", "holder": "durable-runs:run-1"}
    ctx = {"llm_route": override}
    if location == "options":
        ctx["options"] = {"gpu_lease": ref}
    else:
        ctx["gpu_lease"] = ref
    req, _ = _run_finalize_step(ctx)
    assert req.route == expected_route
    assert req.options["gpu_lease"] == ref
    assert "resource_lease" not in req.options


def test_a_legacy_resource_lease_is_not_forwarded_and_does_not_pick_the_route():
    """Stage 4.6: the durable token is gone. A stray one in ctx or options is neither forwarded to the
    gateway nor validated, and never overrides the route (the hold ref alone decides)."""
    token = {"lease_id": "legacy", "lane": "metacog", "backend_key": "http://worker:8000"}
    ref = {"lease_id": "hold-1", "generation": 3, "role": "agent", "holder": "durable-runs:run-1"}
    req, _ = _run_finalize_step({"resource_lease": token, "options": {"resource_lease": token, "gpu_lease": ref}})
    assert req.route == "agent"
    assert req.options["gpu_lease"] == ref and "resource_lease" not in req.options


def test_a_callers_lease_turn_id_reaches_the_gateway_options():
    """Issue #4740: topic foundry names its run's act for the GPU lease in CortexClientRequest.options;
    the gateway stamps it on the lease. It must survive this seam unchanged."""
    req, _ = _run_finalize_step({"options": {"gateway_lease_turn_id": "run-act-1"}})
    assert req.options["gateway_lease_turn_id"] == "run-act-1"
    req_empty, _ = _run_finalize_step({})
    assert "gateway_lease_turn_id" not in req_empty.options


@pytest.mark.parametrize("location", ["options", "context"])
def test_callers_seat_wait_reaches_gateway_and_extends_rpc_timeout(location):
    """Step 7a (issue #5159 / #4162): gateway_pool_wait_sec reaches the gateway and extends the
    LLMGatewayClient bus RPC timeout so cortex-exec does not give up while queued for a seat."""
    ctx = {"options": {"gateway_read_timeout_sec": 60.0}}
    if location == "options":
        ctx["options"]["gateway_pool_wait_sec"] = 600.0
    else:
        ctx["gateway_pool_wait_sec"] = 600.0
    req, rpc_timeout = _run_finalize_step(ctx, step_timeout_ms=60000)
    assert req.options["gateway_pool_wait_sec"] == 600.0
    assert req.options["gateway_read_timeout_sec"] == 60.0
    assert rpc_timeout == pytest.approx(60.0 + 600.0 + 15.0)


def test_seat_wait_omitted_leaves_options_and_timeout_unchanged():
    req, rpc_timeout = _run_finalize_step({}, step_timeout_ms=60000)
    assert "gpu_lease" not in req.options
    assert "gateway_pool_wait_sec" not in req.options
    assert rpc_timeout == pytest.approx(60.0)


@pytest.mark.parametrize("bad_wait", [0, -10, False, True, "bad", float("nan"), float("inf")])
def test_invalid_seat_wait_is_omitted_cleanly(bad_wait):
    req, rpc_timeout = _run_finalize_step({"options": {"gateway_pool_wait_sec": bad_wait}}, step_timeout_ms=60000)
    assert "gateway_pool_wait_sec" not in req.options
    assert rpc_timeout == pytest.approx(60.0)


def test_seat_wait_above_cap_is_clamped_to_900s():
    req, rpc_timeout = _run_finalize_step(
        {"options": {"gateway_pool_wait_sec": 2400.0, "gateway_read_timeout_sec": 45.0}},
        step_timeout_ms=60000,
    )
    assert req.options["gateway_pool_wait_sec"] == 900.0
    assert rpc_timeout == pytest.approx(60.0 + 900.0 + 15.0)


def test_plan_execution_request_typed_hold_and_seat_wait_flow_through_build_exec_ctx():
    from app.exec_ctx import build_exec_ctx
    from orion.schemas.cortex.exec import CortexExecRequestPayload
    from orion.schemas.cortex.schemas import ExecutionPlan, PlanExecutionArgs
    from orion.schemas.gpu_pool import GpuLeaseRefV1

    hold = GpuLeaseRefV1(lease_id="hold-typed-1", generation=2, role="agent-gpu1", holder="durable-runs:inv-1")
    step = ExecutionStep(step_name="llm_harness_finalize_reflect", verb_name="harness_finalize_reflect",
                         services=["LLMGatewayService"], order=0, prompt_template="{{ raw_user_text }}",
                         timeout_ms=60000)
    exec_req = CortexExecRequestPayload(
        plan=ExecutionPlan(verb_name="harness_finalize_reflect", steps=[step]),
        args=PlanExecutionArgs(request_id="req-1", extra={"mode": "brain", "options": {"gateway_read_timeout_sec": 50.0}}),
        context={"raw_user_text": "hello", "messages": [{"role": "user", "content": "hello"}]},
        gpu_lease=hold,
        gateway_pool_wait_sec=300.0,
    )
    ctx = build_exec_ctx(
        payload_context=exec_req.context,
        req=exec_req,
        trace_id="trace-1",
        parent_event_id=None,
        corr_id="corr-1",
    )
    req, rpc_timeout = _run_finalize_step(ctx, step_timeout_ms=60000)
    assert req.route == "agent"
    assert req.options["gpu_lease"] == hold.model_dump(mode="json")
    assert req.options["gateway_pool_wait_sec"] == 300.0
    assert rpc_timeout == pytest.approx(60.0 + 300.0 + 15.0)
