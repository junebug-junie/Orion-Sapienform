# services/orion-cortex-orch/app/orchestrator.py
from __future__ import annotations

import logging
import json
import asyncio
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, LLMMessage, ServiceRef
from orion.core.bus.rpc_degraded import degraded_reason, note_degraded
from orion.core.verbs import VerbRequestV1, VerbResultV1
from orion.cognition.plan_loader import build_plan_for_verb
from orion.schemas.collapse_mirror import CollapseMirrorEntryV2
from orion.schemas.cortex.schemas import (
    ExecutionPlan,
    ExecutionStep,
    PlanExecutionRequest,
    PlanExecutionArgs
)
from .clients import CortexExecClient, StateServiceClient
from .mind_runtime import (
    _mind_enabled_exact,
    build_mind_run_request,
    call_orion_mind_http,
    log_mind_http_failure,
    fetch_substrate_telemetry_facet_for_mind,
    merge_mind_brief_into_plan_metadata,
    publish_mind_run_artifact,
    publish_synthetic_mind_http_failure_artifact,
)
from .execution_lanes import ExecutionLaneDecision, resolve_execution_lane
from .settings import get_settings
from orion.schemas.state.contracts import StateGetLatestRequest, StateLatestReply
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, RecallDirective
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.llm.resource_lease import (
    GATEWAY_POOL_WAIT_OPTION,
    GPU_LEASE_OPTION,
    POOL_WAIT_RPC_MARGIN_SEC,
    normalize_gateway_pool_wait_sec,
)
from orion.schemas.telemetry.dream import DreamInternalTriggerV1, DreamTriggerPayload
from orion.metacog.self_signal_episode import trigger_wants_prose
from orion.schemas.telemetry.metacog_trigger import MetacogTriggerV1
from orion.rest_mode.state import LLM_HOST
from orion.rest_mode.store import RestReader

from orion.cognition.output_mode_classifier import classify_output_mode
from orion.cognition.delivery_grounding import build_delivery_grounding_context
from orion.cognition.answer_contract_normalize import investigation_state_for_contract
from orion.schemas.cognition.answer_contract import AnswerContract

logger = logging.getLogger("orion.cortex.orch")

# RPC-health hop label for metacog's own dispatch (orion/core/bus/rpc_health.py hop keys).
# orion-equilibrium-service's transport gate excludes keys carrying this label
# (EQUILIBRIUM_TRANSPORT_EXCLUDE_LABELS) so metacog's load cannot fire transport metacog.
METACOG_HEALTH_LABEL = "log_orion_metacognition"


_rest = RestReader()


def _record_verb_hop(
    bus: Any, verb_name: str, elapsed_ms: float, *, timed_out: bool, degraded: bool = False
) -> None:
    """Record the chat-lane hand-rolled orion:verb:request round trip as hop
    ``verb:<verb_name>`` on the bus the RPC-health publish loop drains. A reply cortex-exec
    marked degraded is counted, never timed (orion/core/bus/rpc_degraded.py). Never raises."""
    hop = f"verb:{verb_name or 'unknown'}"
    try:
        if timed_out:
            bus.record_hop_timeout(hop, elapsed_ms)
        elif degraded:
            bus.record_hop_degraded(hop, elapsed_ms)
        else:
            bus.record_hop_success(hop, elapsed_ms)
    except Exception:
        logger.debug("verb_hop_record_failed hop=%s", hop, exc_info=True)

_DIRECT_VERB_TRIGGERS = {
    "skills.system.time_now.v1",
    "skills.gpu.nvidia_smi_snapshot.v1",
    "skills.docker.ps_status.v1",
    "skills.biometrics.snapshot.v1",
    "skills.biometrics.raw_recent.v1",
    "skills.system.notify_chat_message.v1",
    "skills.chat.discussion_window.v1",
}

def build_agent_plan(verb_name: str | None) -> ExecutionPlan:
    """Agent plan for depth-2 work.

    There is no depth-2 runtime behind this plan: planner-react/agent-chain were
    removed, and orion-context-exec (their replacement) was retired 2026-10-10.
    cortex-exec's Supervisor answers mode=agent with a fast, explicit
    ``agent_runtime_unavailable`` failure step.
    """
    resolved_verb = verb_name or "agent_runtime"
    return ExecutionPlan(
        verb_name=resolved_verb,
        label=f"{resolved_verb}-agent",
        description="Depth-2 agent execution (no runtime; see docstring)",
        category="agentic",
        priority="normal",
        interruptible=True,
        can_interrupt_others=False,
        timeout_ms=300000,
        max_recursion_depth=1,
        steps=[
            ExecutionStep(
                verb_name=resolved_verb,
                step_name="agent_runtime",
                description="Depth-2 agent runtime (unavailable)",
                order=0,
                services=[],
                prompt_template=None,
                requires_gpu=False,
                requires_memory=True,
                timeout_ms=300000,
            )
        ],
        metadata={"mode": "agent"},
    )


def build_council_plan(verb_name: str | None) -> ExecutionPlan:
    """Stub council plan; routed to CouncilService."""
    resolved_verb = verb_name or "council_runtime"
    return ExecutionPlan(
        verb_name=resolved_verb,
        label=f"{resolved_verb}-council",
        description="Council supervisor stub",
        category="council",
        priority="normal",
        interruptible=False,
        can_interrupt_others=False,
        timeout_ms=300000,
        max_recursion_depth=1,
        steps=[
            ExecutionStep(
                verb_name=resolved_verb,
                step_name="council_supervisor",
                description="Council supervisor placeholder",
                order=0,
                services=["CouncilService"],
                prompt_template=None,
                requires_gpu=False,
                requires_memory=True,
                timeout_ms=120000,
            )
        ],
        metadata={"mode": "council"},
    )


def _build_plan_for_mode(req: CortexClientRequest) -> ExecutionPlan:
    if req.mode == "agent":
        return build_agent_plan(req.verb)
    if req.mode == "council":
        return build_council_plan(req.verb)
    return build_plan_for_verb(req.verb, mode=req.mode)


def _build_context(req: CortexClientRequest) -> Dict[str, Any]:
    return {
        "messages": [m.model_dump(mode="json") for m in req.context.messages],
        "raw_user_text": req.context.raw_user_text or None,
        "user_message": req.context.user_message or None,
        "session_id": req.context.session_id,
        "user_id": req.context.user_id,
        "trace_id": req.context.trace_id,
        "metadata": req.context.metadata,
        # Serialized rather than passed as models: ctx is a plain dict that gets
        # JSON-round-tripped across the exec hop, and cortex-exec re-validates
        # these back into AttachmentRefV1 before they reach the gateway.
        "attachments": [a.model_dump(mode="json") for a in (req.context.attachments or [])],
        "packs": req.packs,
        "mode": req.mode,
        "diagnostic": _diagnostic_enabled(req),
    }


def _trace_meta(
    *,
    trace_id: str,
    event_id: str,
    parent_event_id: str | None,
    source_service: str,
) -> Dict[str, Any]:
    return {
        "trace_id": trace_id,
        "event_id": event_id,
        "parent_event_id": parent_event_id,
        "source_service": source_service,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


async def dispatch_equilibrium_snapshot(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    env: BaseEnvelope,
) -> None:
    payload = env.payload if isinstance(env.payload, dict) else {}
    try:
        entry = CollapseMirrorEntryV2.model_validate(payload)
    except Exception as exc:
        logger.warning("Equilibrium snapshot payload invalid: %s", exc)
        return

    if str(entry.type or "").strip().lower() == "noop":
        logger.info("Equilibrium snapshot ignored (noop) event_id=%s", entry.event_id)
        return

    request_id = str(uuid4())
    verb_request = VerbRequestV1(
        trigger="orion.collapse.log",
        schema_id="CollapseMirrorEntryV2",
        payload=entry.model_dump(mode="json"),
        request_id=request_id,
        caller=source.name,
        meta={
            "origin": "equilibrium-service",
            "event_id": entry.event_id,
        },
    )

    envelope = BaseEnvelope(
        kind="verb.request",
        source=source,
        correlation_id=env.correlation_id,
        causality_chain=list(env.causality_chain),
        trace=dict(env.trace),
        payload=verb_request.model_dump(mode="json"),
    )

    await bus.publish("orion:verb:request", envelope)
    logger.info("Equilibrium snapshot routed to verb request event_id=%s", entry.event_id)


def _diagnostic_enabled(req: CortexClientRequest) -> bool:
    settings = get_settings()
    try:
        return bool(settings.diagnostic_mode or req.options.get("diagnostic") or req.options.get("diagnostic_mode"))
    except Exception:
        return settings.diagnostic_mode


def effective_gpu_lease(req: CortexClientRequest) -> GpuLeaseRefV1 | None:
    """Resolve optional GPU pool hold ref from top-level field or options.gpu_lease."""
    if req.gpu_lease is not None:
        return req.gpu_lease
    raw = (req.options or {}).get(GPU_LEASE_OPTION) if isinstance(req.options, dict) else None
    if raw is None:
        return None
    return GpuLeaseRefV1.model_validate(raw)


def effective_gateway_pool_wait_sec(req: CortexClientRequest) -> float | None:
    """Resolve optional caller GPU pool seat wait from top-level field or options."""
    if req.gateway_pool_wait_sec is not None:
        return normalize_gateway_pool_wait_sec(req.gateway_pool_wait_sec)
    raw = (req.options or {}).get(GATEWAY_POOL_WAIT_OPTION) if isinstance(req.options, dict) else None
    return normalize_gateway_pool_wait_sec(raw)


def effective_verb_rpc_timeout_sec(req: CortexClientRequest, *, default_timeout_sec: float = 900.0) -> float:
    """RPC wait for orch -> exec. Extends when the caller names a GPU pool seat wait."""
    opts = req.options if isinstance(req.options, dict) else {}
    raw_timeout = opts.get("timeout_sec")
    base_timeout = float(raw_timeout) if raw_timeout is not None else float(default_timeout_sec)
    seat_wait = effective_gateway_pool_wait_sec(req)
    if seat_wait is None:
        return base_timeout
    raw_read = opts.get("gateway_read_timeout_sec")
    read_budget = (
        float(raw_read)
        if isinstance(raw_read, (int, float)) and not isinstance(raw_read, bool) and float(raw_read) > 0
        else min(base_timeout, 120.0)
    )
    return max(base_timeout, read_budget + seat_wait + 2.0 * POOL_WAIT_RPC_MARGIN_SEC)


_LLM_SEAT_WAIT_SERVICES = frozenset({"LLMGatewayService", "MetacogDraftService"})


def plan_rpc_timeout_floor_sec(plan_request: PlanExecutionRequest) -> float | None:
    """Least orch -> exec RPC wait that outlives the full sequential plan under a seat wait.

    cortex-exec waits ``max(step_timeout, gateway_read) + seat_wait + margin`` on each LLM step
    (``LLMGatewayService`` / ``MetacogDraftService``) and up to ``step_timeout`` on non-LLM steps.
    When ``plan_request.gpu_lease`` is set, the caller already holds the GPU seat, so ``seat_wait``
    is budgeted once for the plan rather than multiplied by every LLM step (preventing multi-step
    held plans from inflating to ~49 minutes). Without a hold, each sequential LLM step may wait
    for a seat, so each LLM step carries its own ``seat_wait`` budget. Returns None without a seat wait.
    """
    seat_wait = plan_request.gateway_pool_wait_sec
    if seat_wait is None:
        return None
    extra = plan_request.args.extra if isinstance(plan_request.args.extra, dict) else {}
    opts = extra.get("options") if isinstance(extra.get("options"), dict) else {}
    raw_read = opts.get("gateway_read_timeout_sec")
    caller_read = (
        float(raw_read)
        if isinstance(raw_read, (int, float)) and not isinstance(raw_read, bool) and float(raw_read) > 0
        else None
    )
    has_hold = plan_request.gpu_lease is not None
    total = 0.0
    has_llm_step = False
    for step in plan_request.plan.steps:
        step_timeout = float(step.timeout_ms or 60000) / 1000.0
        services = set(step.services or ())
        if not services or (services & _LLM_SEAT_WAIT_SERVICES):
            has_llm_step = True
            read = caller_read if caller_read is not None else max(45.0, min(step_timeout - 5.0, 900.0))
            step_budget = max(step_timeout, read) + POOL_WAIT_RPC_MARGIN_SEC
            if not has_hold:
                step_budget += float(seat_wait)
            total += step_budget
        else:
            total += step_timeout
    if total <= 0.0:
        return None
    if has_hold and has_llm_step:
        total += float(seat_wait)
    return total + POOL_WAIT_RPC_MARGIN_SEC


def _plan_args(req: CortexClientRequest, correlation_id: str) -> PlanExecutionArgs:
    recall: RecallDirective = req.recall
    diagnostic = _diagnostic_enabled(req)
    options = dict(req.options) if isinstance(req.options, dict) else {}
    gpu_lease = effective_gpu_lease(req)
    if gpu_lease is not None:
        options[GPU_LEASE_OPTION] = gpu_lease.model_dump(mode="json")
    pool_wait_sec = effective_gateway_pool_wait_sec(req)
    if pool_wait_sec is not None:
        options[GATEWAY_POOL_WAIT_OPTION] = pool_wait_sec
    else:
        options.pop(GATEWAY_POOL_WAIT_OPTION, None)
    supervised = bool(options.get("supervised"))
    force_agent_chain = bool(options.get("force_agent_chain"))
    output_mode_decision = options.get("output_mode_decision") if isinstance(options.get("output_mode_decision"), dict) else None
    return PlanExecutionArgs(
        request_id=req.context.trace_id or correlation_id,
        user_id=req.context.user_id,
        trigger_source="cortex-orch",
        extra={
            "mode": req.mode,
            "packs": req.packs,
            "recall": recall.model_dump(),
            "options": options,
            "trace_id": req.context.trace_id or correlation_id,
            "session_id": req.context.session_id,
            "verb": req.verb,
            "diagnostic": diagnostic,
            "supervised": supervised,
            "force_agent_chain": force_agent_chain,
            "output_mode_decision": output_mode_decision,
        },
    )


async def _maybe_fetch_state(bus: OrionBusAsync, *, source: ServiceRef, correlation_id: str) -> StateLatestReply | None:
    """
    Best-effort fetch of the latest Orion state snapshot from orion-state-service.
    Never raises; returns None on failure.
    """
    settings = get_settings()
    if not settings.orion_state_enabled:
        return None

    try:
        client = StateServiceClient(
            bus,
            request_channel=settings.state_request_channel,
            result_prefix=settings.state_result_prefix,
        )
        node = (settings.state_node or "").strip() or None
        req = StateGetLatestRequest(scope=settings.state_scope, node=node)
        return await client.get_latest(
            source=source,
            req=req,
            correlation_id=correlation_id,
            timeout_sec=float(settings.state_timeout_sec),
        )
    except Exception as e:
        logger.warning(f"State service unavailable (corr={correlation_id}): {e}")
        return None


def _user_text_for_classifier(req: CortexClientRequest) -> str:
    """Extract user text for output mode classification."""
    raw = req.context.raw_user_text or req.context.user_message or ""
    if raw:
        return str(raw).strip()
    for m in reversed(req.context.messages or []):
        msg = m if isinstance(m, dict) else (m.model_dump() if hasattr(m, "model_dump") else {})
        role = msg.get("role", "")
        if str(role).lower() == "user":
            content = msg.get("content") or msg.get("text") or ""
            if content:
                return str(content)[:10000]
    return ""


def build_plan_request(
    client_request: CortexClientRequest,
    correlation_id: str,
    *,
    router_metadata: dict[str, Any] | None = None,
) -> PlanExecutionRequest:
    plan = _build_plan_for_mode(client_request)
    context = _build_context(client_request)

    # Output mode classification (from options when auto-routed, else classify here)
    options = client_request.options if isinstance(client_request.options, dict) else {}
    output_mode = options.get("output_mode")
    response_profile = options.get("response_profile")
    output_mode_decision = options.get("output_mode_decision")
    if not output_mode or not response_profile:
        omd = classify_output_mode(_user_text_for_classifier(client_request))
        output_mode = output_mode or omd.output_mode
        response_profile = response_profile or omd.response_profile
        output_mode_decision = output_mode_decision or omd.model_dump()
    context["output_mode"] = output_mode
    context["response_profile"] = response_profile
    context.update(build_delivery_grounding_context(user_text=_user_text_for_classifier(client_request), output_mode=output_mode))
    if isinstance(output_mode_decision, dict):
        context.setdefault("metadata", {})["output_mode_decision"] = output_mode_decision

    # Ensure delivery_pack for all delivery-oriented modes (shared merge logic)
    from orion.cognition.runtime_pack_merge import ensure_delivery_pack_in_packs

    context["packs"] = ensure_delivery_pack_in_packs(
        context.get("packs"),
        output_mode=output_mode,
        user_text=_user_text_for_classifier(client_request),
    )
    args = _plan_args(client_request, correlation_id)
    if isinstance(args.extra, dict):
        args.extra["packs"] = list(context.get("packs") or [])
    ut_preview = _user_text_for_classifier(client_request)
    logger.info(
        "orch_plan_wiring corr=%s output_mode=%s profile=%s packs=%s supervised=%s force_agent_chain=%s output_mode_decision=%s",
        correlation_id,
        output_mode,
        response_profile,
        context.get("packs"),
        bool(args.extra.get("supervised")) if isinstance(args.extra, dict) else False,
        bool(args.extra.get("force_agent_chain")) if isinstance(args.extra, dict) else False,
        bool(context.get("metadata", {}).get("output_mode_decision")) if isinstance(context.get("metadata"), dict) else False,
    )
    logger.info(
        "orch_plan_user_text_preview corr=%s verb=%s user_text_len=%s head=%r",
        correlation_id,
        client_request.verb,
        len(ut_preview),
        "wonder_move:redacted" if client_request.verb == "wonder_move" else ut_preview[:220],  # it can hold a position (wonders test 2)
    )

    # Attach latest Orion state (Spark) as a read-model artifact
    context.setdefault("metadata", {})["orion_state_pending"] = True

    execution_depth = None
    if isinstance(client_request.options, dict):
        execution_depth = client_request.options.get("execution_depth")
    if execution_depth is not None:
        normalized_depth = str(int(execution_depth))
        plan.metadata["execution_depth"] = normalized_depth
        context.setdefault("metadata", {})["execution_depth"] = int(execution_depth)
    if router_metadata:
        context.setdefault("metadata", {})["auto_route"] = router_metadata
        plan.metadata["auto_route"] = json.dumps(router_metadata, default=str)
        if isinstance(router_metadata, dict) and router_metadata.get("execution_depth") is not None:
            normalized_depth = str(int(router_metadata.get("execution_depth")))
            plan.metadata["execution_depth"] = normalized_depth
            context.setdefault("metadata", {})["execution_depth"] = int(router_metadata.get("execution_depth"))
    ac_raw = options.get("answer_contract")
    if isinstance(ac_raw, dict):
        try:
            ac = AnswerContract.model_validate(ac_raw)
            context.setdefault("metadata", {})["answer_contract"] = ac.model_dump(mode="json")
            context.setdefault("metadata", {})["investigation_state"] = investigation_state_for_contract(ac)
            context.setdefault("metadata", {})["evidence_first_investigation"] = bool(
                ac.requires_repo_grounding or ac.requires_runtime_grounding
            )
            if ac.requires_repo_grounding or ac.requires_runtime_grounding:
                plan.metadata["evidence_first_investigation"] = "1"
        except Exception as exc:
            logger.warning("orch_answer_contract_attach_failed corr=%s err=%s", correlation_id, exc)
    return PlanExecutionRequest(
        plan=plan,
        args=args,
        context=context,
        gpu_lease=effective_gpu_lease(client_request),
        gateway_pool_wait_sec=effective_gateway_pool_wait_sec(client_request),
    )


async def call_cortex_exec(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    exec_request_channel: str,
    exec_result_prefix: str,
    client_request: CortexClientRequest,
    correlation_id: str,
    timeout_sec: float = 900.0,
    trace: dict | None = None,
    plan_request: PlanExecutionRequest | None = None,
) -> Dict[str, Any]:
    """Dispatch PlanExecution to cortex-exec.

    When ``plan_request`` is provided (direct exec lane path), it must already include
    state, mind, router, and lane metadata merged by :func:`call_verb_runtime`.
    """
    if plan_request is not None:
        request_object = plan_request
    else:
        request_object = build_plan_request(client_request, correlation_id)

        state_reply = await _maybe_fetch_state(bus, source=source, correlation_id=correlation_id)
        if state_reply is not None:
            request_object.context.setdefault("metadata", {})["orion_state"] = state_reply.model_dump(mode="json")
            request_object.context["metadata"].pop("orion_state_pending", None)
        else:
            request_object.context.setdefault("metadata", {})["orion_state"] = StateLatestReply(
                ok=False,
                status="missing",
                note="state_service_unavailable",
            ).model_dump(mode="json")
            request_object.context["metadata"].pop("orion_state_pending", None)

    diagnostic = _diagnostic_enabled(client_request)

    logger.info(
        "Dispatching exec plan",
        extra={
            "correlation_id": correlation_id,
            "mode": client_request.mode,
            "verb": client_request.verb,
            "step_count": len(request_object.plan.steps),
            "steps": [s.step_name for s in request_object.plan.steps],
        },
    )

    client = CortexExecClient(
        bus,
        request_channel=exec_request_channel,
        result_prefix=exec_result_prefix,
    )

    if diagnostic:
        logger.info("Diagnostic PlanExecutionRequest json=%s", request_object.model_dump_json())
    return await client.execute_plan(
        source=source,
        req=request_object,
        correlation_id=correlation_id,
        timeout_sec=timeout_sec,
        trace=trace,
    )


def build_verb_request(
    *,
    client_request: CortexClientRequest,
    plan_request: PlanExecutionRequest,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None = None,
    trace: dict | None = None,
    lane_decision: ExecutionLaneDecision | None = None,
    verb_runtime_request_id: str | None = None,
) -> tuple[VerbRequestV1, BaseEnvelope]:
    request_id = verb_runtime_request_id or str(uuid4())
    reply_channel = f"orion:verb:result:{correlation_id}:{request_id}"
    trigger_name = client_request.verb if client_request.verb in _DIRECT_VERB_TRIGGERS else "legacy.plan"
    meta: Dict[str, Any] = {
        "verb": client_request.verb,
        "mode": client_request.mode,
        "origin": "cortex-orch",
    }
    if lane_decision is not None:
        meta["execution_lane"] = lane_decision.lane
        meta["execution_lane_reason"] = lane_decision.reason
        opts = client_request.options if isinstance(client_request.options, dict) else {}
        if isinstance(opts.get("priority"), str):
            meta["priority"] = opts["priority"]
    verb_request = VerbRequestV1(
        trigger=trigger_name,
        schema_id=plan_request.__class__.__name__,
        payload=plan_request.model_dump(mode="json"),
        request_id=request_id,
        caller=source.name,
        meta=meta,
    )

    envelope = BaseEnvelope(
        kind="verb.request",
        source=source,
        correlation_id=correlation_id,
        causality_chain=list(causality_chain or []),
        trace=dict(trace or {}),
        reply_to=reply_channel,
        payload=verb_request.model_dump(mode="json"),
    )
    return verb_request, envelope


async def call_verb_runtime(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    client_request: CortexClientRequest,
    correlation_id: str,
    causality_chain: list | None = None,
    trace: dict | None = None,
    timeout_sec: float = 900.0,
    router_metadata: dict[str, Any] | None = None,
) -> VerbResultV1:
    settings = get_settings()
    base_lane_decision = resolve_execution_lane(client_request)
    lane_decision = (
        base_lane_decision
        if settings.exec_lane_routing_enabled
        else replace(base_lane_decision, reason="lane_routing_disabled")
    )

    plan_request = build_plan_request(client_request, correlation_id, router_metadata=router_metadata)
    plan_floor = plan_rpc_timeout_floor_sec(plan_request)
    if plan_floor is not None and plan_floor > float(timeout_sec):
        timeout_sec = plan_floor
    trace_id = (trace or {}).get("trace_id") or getattr(client_request.context, "trace_id", None) or correlation_id
    mode_s = str(client_request.mode or "")
    verb_s = str(client_request.verb or plan_request.plan.verb_name or "")

    logger.info(
        "orch_execution_lane_decision corr=%s trace_id=%s mode=%s verb=%s lane=%s reason=%s explicit=%s requested=%s",
        correlation_id,
        trace_id,
        mode_s,
        verb_s,
        lane_decision.lane,
        lane_decision.reason,
        lane_decision.explicit,
        lane_decision.requested,
    )

    plan_request.context.setdefault("metadata", {})["execution_lane"] = lane_decision.lane
    plan_request.context["metadata"]["execution_lane_reason"] = lane_decision.reason

    state_reply = await _maybe_fetch_state(bus, source=source, correlation_id=correlation_id)
    if state_reply is not None:
        plan_request.context.setdefault("metadata", {})["orion_state"] = state_reply.model_dump(mode="json")
        plan_request.context["metadata"].pop("orion_state_pending", None)
    else:
        plan_request.context.setdefault("metadata", {})["orion_state"] = StateLatestReply(
            ok=False,
            status="missing",
            note="state_service_unavailable",
        ).model_dump(mode="json")
        plan_request.context["metadata"].pop("orion_state_pending", None)

    cr_meta = client_request.context.metadata if isinstance(client_request.context.metadata, dict) else {}
    if _mind_enabled_exact(cr_meta):
        plan_request.context.setdefault("metadata", {})["mind_requested"] = True
        from .mind_runtime import prepare_plan_context_for_mind_projection

        await prepare_plan_context_for_mind_projection(
            bus,
            source=source,
            client_request=client_request,
            plan_request=plan_request,
            correlation_id=correlation_id,
        )
        substrate_facet: dict[str, Any] | None = None
        inline = cr_meta.get("substrate_telemetry_facet")
        if isinstance(inline, dict):
            substrate_facet = inline
        else:
            substrate_facet = await fetch_substrate_telemetry_facet_for_mind(correlation_id)
        mind_req = build_mind_run_request(
            client_request,
            plan_request,
            correlation_id,
            substrate_telemetry_facet=substrate_facet,
        )
        mind_t0 = time.perf_counter()
        try:
            mind_res = await call_orion_mind_http(mind_req)
            merge_mind_brief_into_plan_metadata(plan_request, mind_res)
            try:
                await publish_mind_run_artifact(
                    bus,
                    source=source,
                    correlation_id=correlation_id,
                    causality_chain=causality_chain,
                    trace=trace,
                    client_request=client_request,
                    mind_req=mind_req,
                    mind_res=mind_res,
                )
            except Exception as pub_exc:
                logger.warning(
                    "mind_artifact_publish_failed corr=%s err=%s",
                    correlation_id,
                    pub_exc,
                )
                plan_request.context.setdefault("metadata", {})["mind_artifact_persist_failed"] = True
        except Exception as mind_exc:
            elapsed_ms = (time.perf_counter() - mind_t0) * 1000.0
            log_mind_http_failure(
                correlation_id=correlation_id,
                session_id=client_request.context.session_id,
                trigger=mind_req.trigger,
                exc=mind_exc,
            )
            plan_request.context.setdefault("metadata", {})["mind_invocation_failed"] = str(mind_exc)
            try:
                await publish_synthetic_mind_http_failure_artifact(
                    bus,
                    source=source,
                    correlation_id=correlation_id,
                    causality_chain=causality_chain,
                    trace=trace,
                    client_request=client_request,
                    mind_req=mind_req,
                    exc=mind_exc,
                    elapsed_ms=elapsed_ms,
                )
            except Exception as pub_exc:
                logger.warning(
                    "mind_synthetic_artifact_publish_failed corr=%s err=%s",
                    correlation_id,
                    pub_exc,
                )
                plan_request.context.setdefault("metadata", {})["mind_artifact_persist_failed"] = True
    else:
        raw_mind = cr_meta.get("mind_enabled") if isinstance(cr_meta, dict) else None
        logger.info(
            "mind_skipped corr=%s reason=mind_enabled_not_true metadata_value=%s metadata_type=%s",
            correlation_id,
            raw_mind,
            type(raw_mind).__name__ if raw_mind is not None else "missing",
        )
        plan_request.context.setdefault("metadata", {})["mind_requested"] = False
        plan_request.context["metadata"]["mind_skip_reason"] = "mind_enabled_not_true"

    # Route arbitration facts (lane pick, mind projection decision, output mode) are
    # computed above but historically only ever reached logger.info/debug. Surface them
    # on the VerbResultV1 that already flows back to the caller so a human can see how a
    # turn was routed without a new schema/bus channel. Best-effort only: never raise.
    try:
        route_meta_map = plan_request.context.get("metadata")
        if not isinstance(route_meta_map, dict):
            route_meta_map = {}
        route_metadata: dict[str, Any] = {
            "execution_lane": getattr(lane_decision, "lane", None) or "unknown",
            "execution_lane_reason": getattr(lane_decision, "reason", None) or "unknown",
            "mind_requested": route_meta_map.get("mind_requested"),
            "mind_skip_reason": route_meta_map.get("mind_skip_reason"),
            "output_mode": plan_request.context.get("output_mode"),
        }
    except Exception:
        route_metadata = {
            "execution_lane": "unknown",
            "execution_lane_reason": "unknown",
            "mind_requested": None,
            "mind_skip_reason": None,
            "output_mode": None,
        }

    # Shadow-only: publish the same route_metadata facts as a GrammarEventV1
    # trace for the (separately owned) route_loop reducer to materialize.
    # Off by default (PUBLISH_CORTEX_ORCH_GRAMMAR=false). Fire-and-forget:
    # a failure here must never affect the chat response, so it is wrapped
    # in its own try/except and only ever logged at debug level.
    try:
        from .grammar_emit import build_route_arbitration_grammar_events
        from .grammar_publish import publish_orch_route_grammar_trace

        route_grammar_events = build_route_arbitration_grammar_events(
            correlation_id=correlation_id,
            node_id=settings.node_name,
            route_metadata=route_metadata,
            session_id=plan_request.context.get("session_id"),
            turn_id=plan_request.context.get("turn_id")
            or plan_request.context.get("message_id"),
        )
        await publish_orch_route_grammar_trace(
            bus,
            route_grammar_events,
            correlation_id=correlation_id,
            channel=settings.grammar_event_channel,
            source_name=settings.service_name,
            enabled=settings.publish_cortex_orch_grammar,
        )
    except Exception:
        logger.debug(
            "orch_route_grammar_publish_failed corr=%s",
            correlation_id,
            exc_info=True,
        )

    use_direct_exec = settings.exec_lane_routing_enabled and lane_decision.lane != "chat"
    # Same id allocation as the verb envelope path so VerbResultV1.request_id is stable per invocation
    # whether orch uses direct PlanExecution RPC or orion:verb:request.
    verb_runtime_request_id = str(uuid4())

    if use_direct_exec:
        exec_channel = settings.exec_request_channel_for_lane(lane_decision.lane)
        logger.info(
            "orch_publish_exec_lane corr=%s trace_id=%s lane=%s channel=%s verb=%s",
            correlation_id,
            trace_id,
            lane_decision.lane,
            exec_channel,
            verb_s,
        )
        exec_trace = dict(trace or {})
        if trace_id and "trace_id" not in exec_trace:
            exec_trace["trace_id"] = trace_id
        raw = await call_cortex_exec(
            bus,
            source=source,
            exec_request_channel=exec_channel,
            exec_result_prefix=settings.channel_exec_result_prefix,
            client_request=client_request,
            correlation_id=correlation_id,
            timeout_sec=timeout_sec,
            trace=exec_trace or None,
            plan_request=plan_request,
        )
        ok = isinstance(raw, dict) and str(raw.get("status") or "").lower() == "success"
        direct_output: dict[str, Any] = {"result": raw} if isinstance(raw, dict) else {"result": {}}
        direct_output["_route_metadata"] = route_metadata
        return VerbResultV1(
            verb="legacy.plan",
            ok=ok,
            output=direct_output,
            request_id=verb_runtime_request_id,
        )

    verb_request, envelope = build_verb_request(
        client_request=client_request,
        plan_request=plan_request,
        source=source,
        correlation_id=correlation_id,
        causality_chain=causality_chain,
        trace=trace,
        lane_decision=lane_decision,
        verb_runtime_request_id=verb_runtime_request_id,
    )
    request_summary = {
        "corr_id": correlation_id,
        "source_service": source.name,
        "reply_channel": envelope.reply_to,
        "mode": client_request.mode,
        "verb": client_request.verb or plan_request.plan.verb_name,
        "supervised": bool((client_request.options or {}).get("supervised")),
        "recall_enabled": bool(client_request.recall.enabled),
        "recall_profile": client_request.recall.profile,
        "packs": list(plan_request.context.get("packs") or []),
        "output_mode": plan_request.context.get("output_mode"),
        "response_profile": plan_request.context.get("response_profile"),
    }
    logger.info("orch_publish_verb_runtime %s", json.dumps(request_summary, sort_keys=True, default=str))
    logger.info(
        "orch_publish_verb_intake corr=%s trace_id=%s lane=%s channel=%s verb=%s",
        correlation_id,
        trace_id,
        lane_decision.lane,
        "orion:verb:request",
        verb_s,
    )

    verb_degraded: list[str] = []

    async def _wait_for_result() -> VerbResultV1:
        reply_channel = str(envelope.reply_to or "orion:verb:result")
        logger.info(
            "orch_wait_verb_runtime corr=%s reply=%s request_id=%s",
            correlation_id,
            reply_channel,
            verb_request.request_id,
        )
        async with bus.subscribe(reply_channel) as pubsub:
            await bus.publish("orion:verb:request", envelope)
            async for msg in bus.iter_messages(pubsub):
                decoded = bus.codec.decode(msg.get("data"))
                if not decoded.ok or decoded.envelope is None:
                    logger.warning(
                        "orch_wait_verb_runtime_decode_failed corr=%s reply=%s error=%s",
                        correlation_id,
                        reply_channel,
                        decoded.error,
                    )
                    continue
                payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
                try:
                    result = VerbResultV1.model_validate(payload)
                except Exception:
                    logger.warning(
                        "orch_wait_verb_runtime_invalid_payload corr=%s reply=%s kind=%s",
                        correlation_id,
                        reply_channel,
                        decoded.envelope.kind,
                    )
                    continue
                if result.request_id == verb_request.request_id:
                    reason = degraded_reason(decoded.envelope, request_trace=envelope.trace)
                    if reason is not None:
                        verb_degraded.append(reason)
                    logger.info(
                        "orch_verb_runtime_result corr=%s reply=%s request_id=%s ok=%s",
                        correlation_id,
                        reply_channel,
                        result.request_id,
                        result.ok,
                    )
                    try:
                        verb_output = dict(result.output) if isinstance(result.output, dict) else {}
                        verb_output["_route_metadata"] = route_metadata
                        result.output = verb_output
                    except Exception:
                        logger.debug(
                            "orch_route_metadata_attach_failed corr=%s request_id=%s",
                            correlation_id,
                            result.request_id,
                        )
                    return result
                logger.info(
                    "orch_verb_runtime_skip corr=%s reply=%s expected_request_id=%s got_request_id=%s",
                    correlation_id,
                    reply_channel,
                    verb_request.request_id,
                    result.request_id,
                )
        raise RuntimeError("Verb result subscription closed without a match.")

    verb_hop_started = time.perf_counter()
    try:
        verb_result = await asyncio.wait_for(_wait_for_result(), timeout=timeout_sec)
        _record_verb_hop(
            bus,
            verb_s,
            (time.perf_counter() - verb_hop_started) * 1000.0,
            timed_out=False,
            degraded=bool(verb_degraded),
        )
        if verb_degraded:
            # Relay: the verb result is orch's answer (see CortexExecClient.execute_plan).
            note_degraded(verb_degraded[0])
        return verb_result
    except asyncio.TimeoutError as exc:
        _record_verb_hop(bus, verb_s, (time.perf_counter() - verb_hop_started) * 1000.0, timed_out=True)
        raise TimeoutError(
            f"RPC timeout waiting on {envelope.reply_to or 'orion:verb:result'} ({verb_request.request_id})"
        ) from exc


async def dispatch_metacog_trigger(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    env: BaseEnvelope,
) -> None:
    """
    Handles 'orion.metacog.trigger.v1' -> executes 'log_orion_metacognition'.
    """
    payload = env.payload if isinstance(env.payload, dict) else {}
    try:
        trigger = MetacogTriggerV1.model_validate(payload)
    except Exception as exc:
        trace_id = (env.trace or {}).get("trace_id") or str(env.correlation_id)
        logger.warning("Metacog trigger invalid trace_id=%s error=%s", trace_id, exc)
        return

    # Use the envelope's correlation_id, since the trigger payload doesn't carry it
    # Pydantic might parse correlation_id as a UUID object, so forced cast to str()
    correlation_id = str(env.correlation_id) if env.correlation_id else str(uuid4())
    parent_event_id = (env.trace or {}).get("event_id") or str(env.id)
    trace_id = (env.trace or {}).get("trace_id") or correlation_id

    logger.info(
        "Received metacog trigger kind=%s pressure=%.2f trace_id=%s",
        trigger.trigger_kind,
        trigger.pressure,
        trace_id,
    )

    # Prose once per episode (spec 2026-10-07 section D): a self_signal_episode
    # CLOSE row is a terse deterministic record. orion-sql-writer already
    # persists it straight off the trigger channel (metacog_trigger); drafting
    # an LLM entry for it would be a second prose for the same episode.
    if not trigger_wants_prose(trigger.trigger_kind, trigger.upstream):
        logger.info(
            "Metacog trigger recorded without prose kind=%s phase=close trace_id=%s",
            trigger.trigger_kind,
            trace_id,
        )
        return

    # The draft needs a model. While the host that serves it rests (orion/rest_mode) a dispatch could only time out
    # and store an error note about a planned power-down. The trigger itself is already kept by orion-sql-writer.
    if LLM_HOST in await _rest.refresh(lambda: bus.redis):
        logger.info(
            "Metacog trigger recorded without prose reason=lane_resting kind=%s trace_id=%s",
            trigger.trigger_kind,
            trace_id,
        )
        return

    # 1. Load the "Big Mirror" Plan
    # This corresponds to your log_orion_metacognition.yaml
    verb_name = "log_orion_metacognition"
    plan = build_plan_for_verb(verb_name, mode="brain")

    # 2. Build the Request
    # We pass the trigger details in the context so the first step (ContextService) can read them
    recall_override: Dict[str, Any] = {}
    if trigger.recall_enabled is not None:
        recall_override = {"recall": {"enabled": bool(trigger.recall_enabled)}}
        logger.info(
            "Metacog recall override for trigger %s enabled=%s",
            trigger.trigger_kind,
            bool(trigger.recall_enabled),
        )

    req = PlanExecutionRequest(
        plan=plan,
        args=PlanExecutionArgs(
            request_id=correlation_id,
            trigger_source="equilibrium",
            extra={
                "trigger_kind": trigger.trigger_kind,
                "pressure": trigger.pressure,
                "trace_id": trace_id,
                "parent_event_id": parent_event_id,
                "trigger_correlation_id": correlation_id,
                "trigger_trace_id": trace_id,
                "trigger_source_service": env.source.name if env.source else None,
                "trigger_source_node": env.source.node if env.source else None,
                **recall_override,
            },
        ),
        context={
            "trigger": trigger.model_dump(mode="json"),
            "verb": verb_name,
            "trace_id": trace_id,
            "parent_event_id": parent_event_id,
            "trigger_correlation_id": correlation_id,
            "trigger_trace_id": trace_id,
        },
    )

    # 3. Execute via Cortex-Exec
    settings = get_settings()
    client = CortexExecClient(
        bus,
        request_channel=settings.exec_request_channel_for_lane("background"),
        result_prefix=settings.channel_exec_result_prefix,
    )

    rpc_timeout = float(plan.timeout_ms) / 1000.0

    await client.execute_plan(
        source=source,
        req=req,
        correlation_id=correlation_id,
        timeout_sec=rpc_timeout,
        trace=_trace_meta(
            trace_id=trace_id,
            event_id=str(uuid4()),
            parent_event_id=parent_event_id,
            source_service=source.name,
        ),
        # Hop key "<background channel>#log_orion_metacognition": lets the transport
        # gate measure metacog's own traffic but exclude it from firing (spec A3.3).
        health_label=METACOG_HEALTH_LABEL,
    )
    logger.info(
        "Dispatched log_orion_metacognition trace_id=%s parent_event_id=%s timeout=%.1fs",
        trace_id,
        parent_event_id,
        rpc_timeout,
    )


async def dispatch_dream_trigger(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    env: BaseEnvelope,
) -> None:
    """
    Normalize `dream.trigger` into the canonical Orch intake (`cortex.orch.request`, verb=dream_cycle).
    Accepts `DreamInternalTriggerV1` or legacy `DreamTriggerPayload`.
    """
    payload = env.payload if isinstance(env.payload, dict) else {}
    try:
        internal = DreamInternalTriggerV1.model_validate(payload)
    except Exception:
        try:
            legacy = DreamTriggerPayload.model_validate(payload)
            internal = DreamInternalTriggerV1(mode=legacy.mode)
        except Exception as exc:
            logger.warning("Dream trigger validation failed: %s", exc)
            return

    correlation_uuid = env.correlation_id if getattr(env, "correlation_id", None) else uuid4()
    correlation_id_str = str(correlation_uuid)
    trace_id = (env.trace or {}).get("trace_id") or correlation_id_str
    parent_event_id = (env.trace or {}).get("event_id") or str(getattr(env, "id", "") or "")

    recall_profile = (internal.profile or "").strip() or "dream.v1"
    recall = RecallDirective(enabled=True, required=False, profile=recall_profile)

    req = CortexClientRequest(
        mode="brain",
        verb="dream_cycle",
        packs=["emergent_pack"],
        options={},
        recall=recall,
        context=CortexClientContext(
            messages=[LLMMessage(role="user", content="Dream cycle.")],
            raw_user_text="Dream cycle.",
            trace_id=trace_id,
            metadata={
                "dream_trigger": internal.model_dump(mode="json"),
                "dream_mode": internal.mode,
            },
        ),
    )

    orch_env = BaseEnvelope(
        kind="cortex.orch.request",
        source=source,
        correlation_id=correlation_uuid,
        causality_chain=list(env.causality_chain or []),
        trace={
            **(env.trace or {}),
            "trace_id": trace_id,
            **({"event_id": parent_event_id} if parent_event_id else {}),
        },
        payload=req.model_dump(mode="json"),
    )
    settings = get_settings()
    await bus.publish(settings.channel_cortex_request, orch_env)
    logger.info(
        "Dispatched dream.trigger -> cortex.orch.request verb=dream_cycle trace_id=%s profile=%s "
        "trigger_id=%s sleep_material=%s",
        trace_id,
        recall_profile,
        internal.trigger_id,
        len(internal.sleep.material) if internal.sleep else None,
    )
