"""Cortex GPU pool hold and seat-wait pass-through across orch -> exec -> gateway (Step 7a, issue #5159 / #4162)."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from orion.core.bus.bus_schemas import ChatResponsePayload, LLMMessage, ServiceRef
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest
from orion.schemas.cortex.exec import CortexExecRequestPayload
from orion.schemas.gpu_pool import GpuLeaseRefV1

REPO_ROOT = Path(__file__).resolve().parents[3]


def _client_req(*, options=None, gpu_lease=None, gateway_pool_wait_sec=None) -> CortexClientRequest:
    return CortexClientRequest(
        mode="brain",
        verb="chat_general",
        options=options or {},
        context=CortexClientContext(
            messages=[LLMMessage(role="user", content="check the hold path")],
            raw_user_text="check the hold path",
            user_message="check the hold path",
            session_id="sess-hold-test",
        ),
        gpu_lease=gpu_lease,
        gateway_pool_wait_sec=gateway_pool_wait_sec,
    )


def test_orch_forwards_typed_hold_and_seat_wait_without_mutating_caller_options():
    from app.orchestrator import build_plan_request

    hold = GpuLeaseRefV1(lease_id="hold-orch-1", generation=4, role="agent-gpu2", holder="durable-runs:inv-42")
    caller_options = {"llm_route": "agent", "gateway_read_timeout_sec": 60.0}
    req = _client_req(options=caller_options, gpu_lease=hold, gateway_pool_wait_sec=450.0)

    plan_req = build_plan_request(req, correlation_id="corr-hold-1")

    assert plan_req.gpu_lease == hold
    assert plan_req.gateway_pool_wait_sec == 450.0
    assert plan_req.args.extra["options"]["gpu_lease"] == hold.model_dump(mode="json")
    assert plan_req.args.extra["options"]["gateway_pool_wait_sec"] == 450.0
    assert "gpu_lease" not in caller_options
    assert "gateway_pool_wait_sec" not in caller_options


def test_orch_forwards_legacy_options_hold_and_seat_wait_to_typed_plan_fields():
    from app.orchestrator import build_plan_request

    hold_dict = {"lease_id": "hold-opt-1", "generation": 2, "role": "agent", "holder": "durable-runs:compactor"}
    req = _client_req(options={"gpu_lease": hold_dict, "gateway_pool_wait_sec": 300})

    plan_req = build_plan_request(req, correlation_id="corr-hold-2")

    assert plan_req.gpu_lease == GpuLeaseRefV1.model_validate(hold_dict)
    assert plan_req.gateway_pool_wait_sec == 300.0
    assert plan_req.args.extra["options"]["gpu_lease"] == hold_dict
    assert plan_req.args.extra["options"]["gateway_pool_wait_sec"] == 300.0


def test_orch_omits_hold_and_seat_wait_when_not_set():
    from app.orchestrator import build_plan_request

    req = _client_req(options={"llm_route": "chat"})
    plan_req = build_plan_request(req, correlation_id="corr-plain-1")

    assert plan_req.gpu_lease is None
    assert plan_req.gateway_pool_wait_sec is None
    assert "gpu_lease" not in plan_req.args.extra["options"]
    assert "gateway_pool_wait_sec" not in plan_req.args.extra["options"]


def test_orch_verb_rpc_timeout_extends_for_seat_wait_and_stays_unchanged_without_it():
    from app.orchestrator import effective_verb_rpc_timeout_sec

    plain = _client_req(options={"timeout_sec": 60.0})
    assert effective_verb_rpc_timeout_sec(plain) == pytest.approx(60.0)

    waiting = _client_req(options={"timeout_sec": 60.0, "gateway_read_timeout_sec": 60.0}, gateway_pool_wait_sec=600.0)
    assert effective_verb_rpc_timeout_sec(waiting) == pytest.approx(60.0 + 600.0 + 30.0)

    default_max = _client_req(options={"gateway_read_timeout_sec": 60.0}, gateway_pool_wait_sec=900.0)
    assert effective_verb_rpc_timeout_sec(default_max) == pytest.approx(60.0 + 900.0 + 30.0)


def test_orch_plan_floor_outlives_a_long_step_gateway_rpc_under_seat_wait():
    """A 600 s step under a 900 s seat wait: exec waits 600+900+15; orch must wait longer."""
    from app.orchestrator import build_plan_request, effective_verb_rpc_timeout_sec, plan_rpc_timeout_floor_sec

    req = _client_req(gateway_pool_wait_sec=900.0)
    plan_request = build_plan_request(req, "corr-floor")
    for step in plan_request.plan.steps:
        step.timeout_ms = 600000
    floor = plan_rpc_timeout_floor_sec(plan_request)
    exec_step_rpc = 600.0 + 900.0 + 15.0
    assert floor is not None and floor > exec_step_rpc
    assert floor > effective_verb_rpc_timeout_sec(req)

    plain = build_plan_request(_client_req(), "corr-plain")
    assert plan_rpc_timeout_floor_sec(plain) is None


def test_the_thread_keeper_waits_longer_than_orch_does():
    """Otherwise it gives up on an answer that is on its way."""
    import re

    from app.orchestrator import build_plan_request, effective_verb_rpc_timeout_sec, plan_rpc_timeout_floor_sec

    source = (REPO_ROOT / "services/orion-memory-consolidation/app/chat_threads.py").read_text(encoding="utf-8")
    margin = float(re.search(r"^RPC_MARGIN_SEC = ([\d.]+)", source, re.M).group(1))
    req = _client_req(options={"gateway_read_timeout_sec": 20.0}, gateway_pool_wait_sec=900.0).model_copy(update={"verb": "chat_thread_keep"})
    orch = max(effective_verb_rpc_timeout_sec(req), plan_rpc_timeout_floor_sec(build_plan_request(req, "corr-threads")))
    assert 900 + 20 + margin >= orch + 15


def test_orch_plan_floor_sums_multi_step_budgets_under_seat_wait():
    """A plan with a non-LLM step plus two LLM steps gets a floor above the sum of step waits."""
    from app.orchestrator import build_plan_request, plan_rpc_timeout_floor_sec
    from orion.schemas.cortex.schemas import ExecutionStep

    req = _client_req(options={"gateway_read_timeout_sec": 60.0}, gateway_pool_wait_sec=300.0)
    plan_request = build_plan_request(req, "corr-multi")
    plan_request.plan.steps = [
        ExecutionStep(
            verb_name="multi",
            step_name="recall",
            order=0,
            services=["RecallService"],
            timeout_ms=30000,
        ),
        ExecutionStep(
            verb_name="multi",
            step_name="draft",
            order=1,
            services=["MetacogDraftService"],
            timeout_ms=60000,
        ),
        ExecutionStep(
            verb_name="multi",
            step_name="final",
            order=2,
            services=["LLMGatewayService"],
            timeout_ms=120000,
        ),
    ]
    floor = plan_rpc_timeout_floor_sec(plan_request)
    expected_exec_sum = 30.0 + (60.0 + 300.0 + 15.0) + (120.0 + 300.0 + 15.0)
    assert floor == pytest.approx(expected_exec_sum + 15.0)

    # Under an existing GPU hold, seat_wait is budgeted ONCE for the plan (not per LLM step).
    hold = GpuLeaseRefV1(lease_id="hold-multi-1", generation=1, role="agent", holder="durable-runs:inv-1")
    held_req = _client_req(
        options={"gateway_read_timeout_sec": 60.0},
        gpu_lease=hold,
        gateway_pool_wait_sec=300.0,
    )
    held_plan = build_plan_request(held_req, "corr-multi-held")
    held_plan.plan.steps = plan_request.plan.steps
    held_floor = plan_rpc_timeout_floor_sec(held_plan)
    expected_held = 30.0 + (60.0 + 15.0) + (120.0 + 15.0) + 300.0 + 15.0
    assert held_floor == pytest.approx(expected_held)


def test_end_to_end_contract_orch_to_exec_to_gateway_parsers():
    """Caller CortexClientRequest -> orch build_plan_request -> JSON wire -> CortexExecRequestPayload
    -> cortex-exec build_exec_ctx + call_step_services -> gateway gpu_lease_from_options & caller_pool_wait_sec."""
    import sys

    from app.orchestrator import build_plan_request

    exec_root = str(REPO_ROOT / "services" / "orion-cortex-exec")
    gw_root = str(REPO_ROOT / "services" / "orion-llm-gateway")

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    hold = GpuLeaseRefV1(lease_id="hold-e2e-1", generation=7, role="agent-gpu2", holder="durable-runs:e2e")
    req = _client_req(
        options={"gateway_read_timeout_sec": 55.0},
        gpu_lease=hold,
        gateway_pool_wait_sec=420.0,
    )
    plan_req = build_plan_request(req, correlation_id="corr-e2e-1")
    wire_json = plan_req.model_dump(mode="json")
    exec_payload = CortexExecRequestPayload.model_validate(wire_json)

    # Load cortex-exec helpers in isolation (exec and orch both use top-level package name 'app').
    saved_app = {k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")}
    for k in list(saved_app):
        sys.modules.pop(k, None)
    sys.path.insert(0, exec_root)
    try:
        from app.exec_ctx import build_exec_ctx
        from app.executor import call_step_services

        ctx = build_exec_ctx(
            payload_context=exec_payload.context,
            req=exec_payload,
            trace_id="trace-e2e",
            parent_event_id=None,
            corr_id="corr-e2e-1",
        )
        llm_step = next(s for s in exec_payload.plan.steps if "LLMGatewayService" in (s.services or []))
        with patch(
            "app.executor.LLMGatewayClient.chat",
            new=AsyncMock(return_value=ChatResponsePayload(content="ok")),
        ) as chat:
            step_res = asyncio.run(
                call_step_services(
                    bus=MagicMock(),
                    source=ServiceRef(name="orion-cortex-exec"),
                    step=llm_step,
                    ctx=ctx,
                    correlation_id="corr-e2e-1",
                )
            )
        assert step_res.status == "success"
        sent_req = chat.await_args.kwargs["req"]
        sent_timeout = chat.await_args.kwargs["timeout_sec"]
    finally:
        sys.path.remove(exec_root)
        for k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_app)

    # Verify gateway's real parsers decode both fields identically.
    saved_app2 = {k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")}
    for k in list(saved_app2):
        sys.modules.pop(k, None)
    sys.path.insert(0, gw_root)
    try:
        from app.pool_placement import caller_pool_wait_sec
        from app.resource_lease import gpu_lease_from_options

        parsed_hold = gpu_lease_from_options(sent_req.options)
        parsed_wait = caller_pool_wait_sec(sent_req.options)
    finally:
        sys.path.remove(gw_root)
        for k in [k for k in sys.modules if k == "app" or k.startswith("app.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_app2)

    assert sent_req.route == "agent"
    assert parsed_hold == hold
    assert parsed_wait == pytest.approx(420.0)
    assert sent_timeout >= 55.0 + 420.0 + 15.0


@contextlib.contextmanager
def _service(name: str):
    """Each service names its package `app`. Inside, `app` is this one's."""
    root = str(REPO_ROOT / "services" / name)
    mine = lambda: [k for k in sys.modules if k == "app" or k.startswith("app.")]  # noqa: E731
    saved = {k: sys.modules.pop(k) for k in mine()}
    sys.path.insert(0, root)
    try:
        yield
    finally:
        sys.path.remove(root)
        for k in mine():
            sys.modules.pop(k)
        sys.modules.update(saved)


def _thread_keeper_call(answer: str):
    """The keeper's own request, through orch's plan and cortex-exec's step, to what the gateway is sent."""
    from app.orchestrator import build_plan_request

    from orion.memory.threads.checks import Turn
    from orion.memory.threads.keeper import KEEP_OPTIONS, keep_turn

    asked = []

    def ask(prompt, options):
        asked.append(prompt)
        raise RuntimeError("asked")

    with pytest.raises(RuntimeError, match="asked"):      # the real prompt: orch logs the first words of what it is sent
        keep_turn(Turn("t1", "PROMPTWORDS from Juniper", "PROMPTWORDS from Orion", datetime(2026, 3, 2, tzinfo=timezone.utc)), [], {}, [], ask)
    with _service("orion-memory-consolidation"):
        from app.chat_threads import keep_request

        req = keep_request(asked[0], dict(KEEP_OPTIONS), route="memory_distill", seat_wait_sec=900.0, trace_id="c1")
    wire = build_plan_request(CortexClientRequest.model_validate(req.model_dump(mode="json")), "c1").model_dump(mode="json")
    payload = CortexExecRequestPayload.model_validate(wire)
    with _service("orion-cortex-exec"):
        from app.exec_ctx import build_exec_ctx
        from app.executor import call_step_services

        ctx = build_exec_ctx(payload_context=payload.context, req=payload, trace_id="t", parent_event_id=None, corr_id="c1")
        [step] = payload.plan.steps
        with patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(return_value=ChatResponsePayload(content=answer))) as chat:
            asyncio.run(call_step_services(bus=MagicMock(), source=ServiceRef(name="orion-cortex-exec"), step=step, ctx=ctx, correlation_id="c1"))
    return chat.await_args.kwargs["req"]


@pytest.mark.parametrize("answers", [
    ("ANSWERWORDS and no json", "ANSWERWORDS again"),
    ('{"ANSWERWORDS": 1, "ANSWERWORDS": 2}', '{"ANSWERWORDS": 1, "ANSWERWORDS": 2}'),      # the parser quotes the key it fell over
    ("{'ANSWERWORDS': 1}",),                                                                 # repaired, and the keys are logged
])
def test_no_word_of_a_threads_call_is_logged_from_the_keeper_to_the_gateway(answers, monkeypatch, caplog):
    """Orion's review of PR #6036, question 5: does the gateway really know that this answer is private? On what the keeper sends, not on a
    field that the test sets."""
    import httpx

    with caplog.at_level(logging.DEBUG):
        sent = _thread_keeper_call(answers[0])
        assert sent.options["purpose"] == "chat_threads" and sent.route == "memory_distill" and sent.options["llm_lane"] == "agent"
        assert "PROMPTWORDS" in sent.messages[0].content
        with _service("orion-llm-gateway"):
            from app import upstream_cancel
            from app.llm_backend import _execute_openai_chat
            from app.models import ChatBody

            left = list(answers)
            monkeypatch.setattr(upstream_cancel, "cancellable_transport", lambda: httpx.MockTransport(lambda r: httpx.Response(
                200, json={"model": "m", "choices": [{"message": {"content": left.pop(0)}, "finish_reason": "stop"}]})))
            body = ChatBody(messages=[m.model_dump() for m in sent.messages], options=sent.options, route=sent.route, trace_id="c1")
            _execute_openai_chat(body, "m", "http://circe:8015", "strata", route=sent.route, served_by="x")
    assert ("strata_json_rejected" if len(answers) == 2 else "strata_json_recovered") in caplog.text
    assert "ANSWERWORDS" not in caplog.text and "PROMPTWORDS" not in caplog.text
