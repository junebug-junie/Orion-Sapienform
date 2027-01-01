from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import logging
import os
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

from pydantic import ValidationError

# [FIX] Added ServiceRef to imports
from orion.core.bus.bus_schemas import BaseEnvelope, ChatRequestPayload, ChatResultPayload, Envelope, ServiceRef
from orion.core.bus.not_kept import nothing_is_kept
from orion.core.bus.bus_service_chassis import ChassisConfig, Rabbit
from orion.core.bus.rpc_degraded import note_degraded
from orion.bus.consumer_readiness import bus_consumer_readiness_v1, check_bus_consumer_readiness
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.telemetry.system_health import BusConsumerReadinessV1
from orion.schemas.vector.schemas import VectorUpsertV1

from orion.gpu_pool.client import Lease, LeaseUnavailable
from orion.llm.call_usage import run_usage_publisher
from orion.llm.routes import WONDER_ROUTE
from orion.schemas.llm_call_usage import LLM_CALL_USAGE_CHANNEL

from .ctx_overflow import CONTEXT_OVERFLOW_ERROR
from .llm_backend import (
    ChatDispatchPlan,
    RouteTarget,
    plan_llm_chat,
    resolve_caller_budget_sec,
    run_llm_chat,
)
from .anthropic_passthrough import register_anthropic_passthrough_routes
from .openai_passthrough import register_openai_passthrough_routes
from . import call_usage_emit, grammar_emit, lane_senders, pool_placement, routes_compat_reads, upstream_cancel
from .embed_publish import publish_assistant_embedding
from .models import ChatBody
from .resource_lease import ResourceLeaseRejected, gpu_lease_from_options
from .settings import settings
from .vllm_effort import with_supported_effort

logger = logging.getLogger("orion-llm-gateway")
# An embedded reply is kept in orion_main_store, which Orion's shell can read. The words of a wonder call may not be: a rival is one
# half of a blind test. Hub writes no rival until /health names its route here.
NOT_EMBEDDED_ROUTES = frozenset({WONDER_ROUTE})
bus_handle: Optional[Any] = None
app = FastAPI()
app.include_router(register_anthropic_passthrough_routes())
app.include_router(register_openai_passthrough_routes())


def _thought_debug_enabled() -> bool:
    return str(os.getenv("DEBUG_THOUGHT_PROCESS", "false")).strip().lower() in {"1", "true", "yes", "on"}


def _debug_len(value: Any) -> int:
    return len(str(value or ""))


def _debug_snippet(value: Any, max_len: int = 200) -> str:
    text = "" if nothing_is_kept() else str(value or "").strip()
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}…"


def _preview_text(value: str | None, limit: int = 220) -> str:
    if not value or nothing_is_kept():
        return ""
    return repr(value[:limit])


@app.get("/health")
async def health() -> Dict[str, Any]:
    routes = sorted(pool_placement.pool_routes().keys())
    return {
        "status": "ok",
        "service": settings.service_name,
        "node": settings.node_name,
        "routes": routes,
        "not_embedded_routes": sorted(NOT_EMBEDDED_ROUTES),
    }


@app.get("/ready")
async def ready() -> JSONResponse:
    if bus_handle is None or not getattr(bus_handle, "enabled", False):
        body = BusConsumerReadinessV1(
            ok=False,
            http_alive=True,
            bus_consumer_ready=False,
            intake_channel=settings.channel_llm_intake,
            subscriber_count=0,
            dependency_status="unavailable",
            error="bus not connected",
        )
        return JSONResponse(body.model_dump(mode="json"), status_code=503)

    redis = getattr(bus_handle, "redis", None)
    if redis is None:
        body = BusConsumerReadinessV1(
            ok=False,
            http_alive=True,
            bus_consumer_ready=False,
            intake_channel=settings.channel_llm_intake,
            subscriber_count=0,
            dependency_status="unavailable",
            error="redis unavailable",
        )
        return JSONResponse(body.model_dump(mode="json"), status_code=503)

    result = await check_bus_consumer_readiness(
        redis,
        intake_channel=settings.channel_llm_intake,
        service_name=settings.service_name,
        heartbeat_ttl_sec=float(settings.heartbeat_interval_sec) * 3.0,
        check_heartbeat=False,
    )
    body = bus_consumer_readiness_v1(result, http_alive=True)
    pool_bus_up = pool_placement.pool_bus_ready()
    if not pool_bus_up:
        # Every LLM call leases over the forked pool RPC client; without it each one answers
        # gpu_pool_unavailable (pool_bus_unavailable), so the gateway is not ready to serve.
        body = body.model_copy(update={
            "ok": False, "dependency_status": "unavailable",
            "error": "; ".join(e for e in (body.error, "gpu_pool_bus_unavailable") if e),
        })
    status_code = 200 if body.ok else 503
    return JSONResponse(body.model_dump(mode="json"), status_code=status_code,
                        headers={"X-Gpu-Pool-Bus": "up" if pool_bus_up else "down"})


@app.get("/routes")
async def routes_catalog(request: Request) -> Dict[str, Any]:
    """Compatibility view generated from orion-gpu-pool state (orion.gpu_pool.route_view).
    Stage 6.3 moved every known reader to pool state; every read left is counted and logged
    (routes_compat_reads) so PR 6.5 can delete this after 24 h of zero reads."""
    routes_compat_reads.record(request.client.host if request.client else None,
                               request.headers.get("user-agent"))
    return await pool_placement.get_routes_payload()


@app.get("/debug/routes-compat-reads")
async def routes_compat_reads_debug() -> Dict[str, Any]:
    """Reads of ``GET /routes`` since this process started (see app/routes_compat_reads.py)."""
    return routes_compat_reads.snapshot()


@app.get("/debug/lane-senders")
async def lane_senders_debug() -> Dict[str, Any]:
    """Calls carrying a lane, and calls lane routing re-routes, since boot (app/lane_senders.py)."""
    return lane_senders.snapshot()


def _cfg() -> ChassisConfig:
    return ChassisConfig(
        service_name=settings.service_name,
        service_version=settings.service_version,
        node_name=getattr(settings, "node_name", None),
        bus_url=settings.orion_bus_url,
        bus_enabled=settings.orion_bus_enabled,
        heartbeat_interval_sec=float(getattr(settings, "heartbeat_interval_sec", 10.0) or 10.0),
    )


# [FIX] Helper to replace the missing .service_ref() method
def _source() -> ServiceRef:
    return ServiceRef(
        name=settings.service_name,
        node=getattr(settings, "node_name", None),
        version=settings.service_version,
    )


async def _maybe_publish_latent_upsert(
    *,
    env: BaseEnvelope,
    spark_vector: Optional[list[float]],
    backend: Optional[str],
    model_used: Optional[str],
    session_id: Optional[str],
    user_id: Optional[str],
) -> None:
    if not spark_vector or nothing_is_kept():
        return
    if backend not in ("vllm", "llama-cola"):
        return
    if not bus_handle or not getattr(bus_handle, "enabled", False):
        logger.warning("Latent upsert skipped: bus unavailable.")
        return

    doc_id = str(env.correlation_id or env.id)
    meta: Dict[str, Any] = {
        "source_service": env.source.name,
        "original_channel": settings.channel_llm_intake,
        "role": "assistant",
        "timestamp": env.created_at.isoformat() if env.created_at else None,
        "correlation_id": str(env.correlation_id),
        "backend": backend,
        "model_used": model_used,
        "session_id": session_id,
        "user_id": user_id,
        "envelope_id": str(env.id),
    }
    meta = {k: v for k, v in meta.items() if v is not None}

    upsert = VectorUpsertV1(
        doc_id=doc_id,
        collection=settings.orion_vector_latent_collection,
        embedding=spark_vector,
        embedding_kind="latent",
        embedding_model=model_used,
        embedding_dim=len(spark_vector),
        text=None,
        meta=meta,
    )
    envelope = BaseEnvelope(
        kind="vector.upsert.v1",
        source=_source(),
        correlation_id=env.correlation_id,
        causality_chain=env.causality_chain,
        payload=upsert.model_dump(mode="json"),
    )
    try:
        await bus_handle.publish(settings.channel_vector_latent_upsert, envelope)
    except Exception as exc:
        logger.warning("Latent upsert publish failed doc_id=%s error=%s", doc_id, exc)


class _UpstreamFailed(Exception):
    """Raised inside the lease block so the pool records ``upstream_error``; carries the result
    the caller still gets back unchanged."""

    def __init__(self, result: Dict[str, Any]):
        super().__init__(_failure_summary(result))
        self.result = result


def _failure_summary(result: Dict[str, Any]) -> str:
    """What the pool's lease release records as the reason: the error class plus, when the
    upstream said why (raw.details.message), its own words -- so ``gpu_pool_events`` shows
    ``upstream_http_5xx: No user query found in messages`` rather than a bare class name."""
    raw = result.get("raw") if isinstance(result.get("raw"), dict) else {}
    error = raw.get("error")
    details = raw.get("details") if isinstance(raw.get("details"), dict) else {}
    message = details.get("message")
    if error and message:
        summary = f"{error}: {message}"
    else:
        summary = str(error or result.get("text") or "upstream_error")
    return summary[:300]


class _ContextOverflow(_UpstreamFailed):
    def __init__(self, result: Dict[str, Any], ctx_per_slot: Optional[int]):
        super().__init__(result)
        self.ctx_per_slot = ctx_per_slot


def _result_error(result: Dict[str, Any]) -> Optional[str]:
    raw = result.get("raw") if isinstance(result.get("raw"), dict) else {}
    vision = raw.get("vision")
    if isinstance(vision, dict) and vision.get("status") in ("refused", "fetch_failed"):
        return None  # refused before any generation: not the GPU's failure
    if raw.get("error"):
        return str(raw.get("error"))
    if str(result.get("text") or "").startswith("[Error:"):
        return "upstream_error"
    return None


def _pool_unavailable_result(plan: ChatDispatchPlan, reason: str,
                             retry_after_sec: Optional[float] = None, local: bool = False) -> Dict[str, Any]:
    """Same shape as every early gateway error: empty text, `raw.error` set. Consumers that check
    for empty content treat it as a failed call. ``retry_after_sec`` (shed refusals only): how long
    this gateway will keep refusing that priority without asking the pool
    (orion/gpu_pool/shed_backoff.py); callers back off at least that long. ``local``: this gateway
    answered from its backoff without asking the pool (so pool-refusal counts stay honest)."""
    details: Dict[str, Any] = {"reason": reason, "route": plan.route, "work_class": plan.work_class}
    if retry_after_sec is not None:
        details["retry_after_sec"] = round(float(retry_after_sec), 1)
    if local:
        details["local"] = True
    return {
        "text": "",
        "content": "",
        "spark_meta": {},
        "raw": {
            "error": pool_placement.POOL_UNAVAILABLE,
            "details": details,
        },
        "route": plan.route,
        "served_by": None,
    }


def _revoked_result(plan: ChatDispatchPlan, lease: Lease, reason: str) -> Dict[str, Any]:
    """The pool took the slot back mid-call and the upstream was stopped. Empty content, raw.error
    set: consumers that check for empty content treat it as a failed call."""
    return {
        "text": "",
        "content": "",
        "spark_meta": {},
        "raw": {
            "error": pool_placement.POOL_RECALLED,
            "details": {"reason": f"lease_{reason}", "lease_id": lease.lease_id, "route": plan.route},
        },
        "route": plan.route,
        "served_by": lease.grant.served_by,
    }


def _deadline_result(plan: ChatDispatchPlan, lease: Lease, budget_s: float) -> Dict[str, Any]:
    return {
        "text": "",
        "content": "",
        "spark_meta": {},
        "raw": {
            "error": "timeout",
            "details": {"reason": "caller_budget_exhausted", "budget_sec": round(budget_s, 3), "route": plan.route},
        },
        "route": plan.route,
        "served_by": lease.grant.served_by,
    }


async def _run_on_grant(plan: ChatDispatchPlan, lease: Lease, read_timeout_s: float,
                        correlation_id: Optional[str] = None) -> Dict[str, Any]:
    """Run the sync call in the granted role's thread, and stop it from here when the pool takes
    the lease back (lost, or recalled past its grace), the caller's budget runs out, or this task is
    cancelled. Stopping = shutting down the worker's upstream sockets (upstream_cancel.py): the
    blocked read fails, the worker returns, and the slot the pool now counts as free is free."""
    grant = lease.grant
    if plan.route == "deep.thinker.v1" and not pool_placement.deep_grant_ready(grant):
        return {"text": "", "raw": {"error": "gpu_pool_unavailable", "reason": "deep_thinker_not_ready"}, "route": plan.route}
    backend = pool_placement.granted_backend(grant)
    options = {**(plan.body.options or {}), "gateway_read_timeout_sec": read_timeout_s}
    if backend == "vllm":
        options = with_supported_effort(options, grant.profile_name, correlation_id)
    run_body = plan.body.model_copy(update={"options": options})
    run_plan = dataclasses.replace(
        plan, body=run_body,
        route_target=RouteTarget(url=grant.url, backend=backend,
                                 model=pool_placement.granted_model(grant), served_by=grant.served_by),
    )
    loop = asyncio.get_running_loop()
    handle = upstream_cancel.UpstreamCancel(lease_id=lease.lease_id)
    # run_in_executor does not carry the context, and the worker asks whether this call may leave a record (orion/core/bus/not_kept.py).
    future = loop.run_in_executor(pool_placement.executor_for(grant.url), contextvars.copy_context().run, upstream_cancel.run_cancellable,
                                  handle, run_llm_chat, run_body, run_plan)
    watch = asyncio.ensure_future(pool_placement.wait_lease_revoked(lease))
    # The upstream client floors its read timeout at 30s; the caller may have less. Hold the whole
    # call to what is left of the caller's budget.
    budget = asyncio.ensure_future(asyncio.sleep(max(0.0, read_timeout_s)))
    try:
        try:
            await asyncio.wait({future, watch, budget}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # The caller has gone: stop the upstream, keep the lease until the thread is out so the
            # pool's view of the role's busy slots stays true, then let the cancellation through.
            handle.cancel("caller_cancelled")
            await asyncio.wait({future})
            raise
        if future.done():
            return future.result()
        if watch.done():
            reason = watch.result()
            handle.cancel(f"lease_{reason}")
            logger.warning("gpu_pool_lease_revoked_mid_call lease_id=%s route=%s reason=%s served_by=%s",
                           lease.lease_id, plan.route, reason, grant.served_by)
            result = await asyncio.shield(future)
            if _result_error(result) is None:
                return result  # it finished before the sockets went down
            pool_placement.mark_revoked(lease, reason)
            return _revoked_result(plan, lease, reason)
        handle.cancel("caller_budget_exhausted")
        logger.warning("gateway_caller_budget_exhausted route=%s served_by=%s budget_sec=%.1f",
                       plan.route, grant.served_by, read_timeout_s)
        result = await asyncio.shield(future)
        if _result_error(result) is None:
            return result
        lease.release_outcome, lease.release_detail = "timeout", "caller_budget_exhausted"
        return _deadline_result(plan, lease, read_timeout_s)
    finally:
        watch.cancel()
        budget.cancel()


async def _dispatch_chat(body: ChatBody, *, correlation_id: str, holder: str = "llm-gateway",
                         timing: Optional[grammar_emit.CallClock] = None) -> Dict[str, Any]:
    plan = plan_llm_chat(body)
    if plan.error is not None:
        return dict(plan.error)
    try:
        # A call carrying its run's GPU pool hold ref attaches to that hold.
        hold = gpu_lease_from_options(body.options)
    except ResourceLeaseRejected as exc:
        logger.warning("resource_lease_rejected correlation_id=%s reason=%s", correlation_id, exc)
        return {"text": "", "content": "", "route": plan.route,
                "raw": {"error": "resource_lease_rejected", "details": {"reason": str(exc)}}}
    # The lease names the caller's act when it says so (issue #4740). The value is trusted as sent (any
    # bus caller could name any act), so every override is logged with both ids: the lease's own log
    # lines (pool_placement) then print the act id, and this line joins them back to the envelope.
    lease_turn_id = pool_placement.caller_lease_turn_id(body.options) or correlation_id
    if lease_turn_id != correlation_id:
        logger.info("gateway_lease_turn_override env_corr=%s lease_turn=%s holder=%s route=%s",
                    correlation_id, lease_turn_id, holder, plan.route)
    return await _dispatch_on_pool(plan, correlation_id=correlation_id, holder=holder, hold=hold, timing=timing,
                                   lease_turn_id=lease_turn_id)


async def _dispatch_on_pool(plan: ChatDispatchPlan, *, correlation_id: str, holder: str,
                            hold: Optional[GpuLeaseRefV1] = None,
                            timing: Optional[grammar_emit.CallClock] = None,
                            lease_turn_id: Optional[str] = None) -> Dict[str, Any]:
    """Lease -> run on the granted URL -> release. At most three acquires, never a loop:

    * the pool refuses a prompt bigger than every role of its class (``min_ctx_exceeds_class:<max>``)
      -> re-acquire ONCE at the class's largest ctx, so llama.cpp answers with its real overflow;
    * the upstream overflows -> release and re-lease ONCE at that role's ctx_per_slot + 1. If the
      pool then says nothing that big exists, the overflow itself is the answer -- never
      gpu_pool_unavailable, and never a second clamp. An overflow on the already-clamped (largest)
      role is returned as is.

    One deadline for the whole stay: the caller's own budget (`resolve_caller_budget_sec`). The
    pool wait is capped by it (and by LLM_GATEWAY_POOL_[BACKGROUND_]WAIT_SEC), and whatever is
    left after the grant bounds the upstream call, so a call that queued for most of its budget is
    not then given a fresh budget to generate for a caller that has gone.

    A caller that names its own seat wait (``options["gateway_pool_wait_sec"]``,
    pool_placement.caller_pool_wait_sec) is waiting that much LONGER: the deadline is wait + budget,
    the pool wait is its own number (not the priority's), and each upstream call still gets at most
    the caller's budget. Prime (orion-mind) waits up to ~10 min for a seat, then generates for 60 s.

    Under a hold (``hold`` set, stage 4) every acquire is an ``attach``, and an upstream overflow is
    returned as is: the child can only run on the hold's role, so a bigger re-lease has nowhere to go.

    ``timing`` (stage 6.2) gets the two disjoint clocks: acquire -> grant (wait) and grant -> reply
    (model), summed across re-leases, plus the last granted role.
    """
    timing = timing if timing is not None else grammar_emit.CallClock()
    budget_s = resolve_caller_budget_sec(plan.body)
    options = plan.body.options or {}
    seat_wait_s = pool_placement.caller_pool_wait_sec(options)
    deadline = time.monotonic() + budget_s + (seat_wait_s or 0.0)
    estimate = pool_placement.estimate_min_ctx_tokens(plan.body.messages or [], options.get("max_tokens"))
    min_ctx = estimate
    overflow: Optional[Dict[str, Any]] = None
    clamped = False
    for _ in range(3):
        remaining = deadline - time.monotonic()
        wait_cap = seat_wait_s if seat_wait_s is not None else pool_placement.wait_budget_sec(plan.priority or "system")
        wait_s = min(wait_cap, remaining)
        timing.waiting()
        try:
            async with pool_placement.lease_for_route(
                plan.route, holder=holder, turn_correlation_id=lease_turn_id or correlation_id,
                min_ctx_tokens=min_ctx, deadline_sec=wait_s, hold=hold,
            ) as lease:
                timing.granted(getattr(lease.grant, "role", None), busy=pool_placement.busy_at_grant(lease))
                read_timeout_s = deadline - time.monotonic()
                if seat_wait_s is not None:
                    read_timeout_s = min(read_timeout_s, budget_s)   # the seat wait never buys generation time
                if read_timeout_s <= 0:
                    # The grant came after the caller's budget ran out: generate nothing.
                    return overflow or _pool_unavailable_result(plan, "deadline")
                result = await _run_on_grant(plan, lease, read_timeout_s, correlation_id)
                timing.replied()
                error = _result_error(result)
                if error == CONTEXT_OVERFLOW_ERROR:
                    # The prompt was too big for the slot: not a GPU/server failure, so keep it out
                    # of the pool's error accounting.
                    lease.release_outcome, lease.release_detail = "ok", "context_overflow"
                if error == CONTEXT_OVERFLOW_ERROR and overflow is None and not clamped and hold is None:
                    raise _ContextOverflow(result, lease.grant.ctx_per_slot)
                if error is not None:
                    raise _UpstreamFailed(result)
                return result
        except _ContextOverflow as exc:
            overflow = exc.result
            min_ctx = int(exc.ctx_per_slot or estimate) + 1
            logger.warning(
                "gpu_pool_context_overflow correlation_id=%s route=%s ctx_per_slot=%s -> re-lease min_ctx=%s",
                correlation_id, plan.route, exc.ctx_per_slot, min_ctx,
            )
            continue
        except _UpstreamFailed as exc:
            return exc.result
        except LeaseUnavailable as exc:
            timing.not_granted()
            if overflow is not None:
                # Nothing bigger could take it: the honest answer is the overflow itself.
                return overflow
            max_ctx = pool_placement.class_max_ctx(exc.reason)
            if max_ctx is not None and not clamped and max_ctx < min_ctx:
                # Bigger than every role of the class by the estimate: place it on the biggest one
                # anyway and let llama.cpp's own tokenizer decide (chars/4 is only a guess).
                logger.warning(
                    "gpu_pool_min_ctx_exceeds_class correlation_id=%s route=%s estimate=%s -> clamp min_ctx=%s",
                    correlation_id, plan.route, min_ctx, max_ctx,
                )
                clamped, min_ctx = True, max_ctx
                continue
            # A refusal the shed backoff answered locally is logged once per episode by the
            # backoff itself (gpu_shed_backoff_start/end), not once per call.
            (logger.debug if getattr(exc, "local", False) else logger.warning)(
                "gpu_pool_unavailable correlation_id=%s route=%s class=%s reason=%s",
                correlation_id, plan.route, plan.work_class, exc.reason,
            )
            return _pool_unavailable_result(plan, exc.reason, getattr(exc, "retry_after_sec", None),
                                            bool(getattr(exc, "local", False)))
    return overflow or _pool_unavailable_result(plan, "overflow_retry_exhausted")


async def handle_chat(env: BaseEnvelope) -> BaseEnvelope:
    if env.kind not in ("llm.chat.request", "legacy.message"):
        return BaseEnvelope(
            kind="system.error",
            source=_source(),  # [FIX]
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload={"error": f"unsupported_kind:{env.kind}"},
        )

    payload_obj: Dict[str, Any] = {}
    if env.kind == "legacy.message":
        raw = env.payload if isinstance(env.payload, dict) else {}
        if raw.get("event") == "chat":
            payload_obj = raw.get("payload") or raw.get("body") or {}
        else:
            payload_obj = raw
    else:
        payload_obj = env.payload if isinstance(env.payload, dict) else {}

    try:
        typed_req = Envelope[ChatRequestPayload].model_validate(
            {**env.model_dump(), "kind": "llm.chat.request", "payload": payload_obj}
        )
    except ValidationError as ve:
        note_degraded("validation_failed")
        return BaseEnvelope(
            kind="llm.chat.result",
            source=_source(),  # [FIX]
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload={"error": "validation_failed", "details": ve.errors()},
        )

    req_options = typed_req.payload.options or {}
    body = ChatBody(
        model=typed_req.payload.model,
        messages=[m.model_dump() for m in typed_req.payload.messages],
        raw_user_text=typed_req.payload.raw_user_text,
        options=req_options,
        attachments=list(typed_req.payload.attachments or []),
        profile_name=typed_req.payload.profile,
        route=typed_req.payload.route,
        trace_id=str(typed_req.correlation_id),
        user_id=typed_req.payload.user_id,
        session_id=typed_req.payload.session_id,
        source=typed_req.source.name,
        verb=str(req_options.get("verb") or "").strip() or None,
    )
    messages = body.messages or []
    memory_marker = "RELEVANT MEMORY"
    marked_message = next(
        (m for m in messages if memory_marker in str(getattr(m, "content", "") or "")), None
    )
    combined_chars = sum(len(str(getattr(m, "content", "") or "")) for m in messages)
    fallback_message = next(
        (m for m in messages if str(getattr(m, "role", "") or "").lower() == "user"), None
    )
    snippet_source = marked_message or fallback_message or (messages[0] if messages else None)
    snippet = str(getattr(snippet_source, "content", "") or "")[:160]
    mind_phase = req_options.get("mind_phase")
    logger.info(
        "gateway_llm_request_received event=gateway_llm_request_received correlation_id=%s route=%s "
        "reply_to=%s mind_phase=%s request_source=%s msgs_count=%s",
        typed_req.correlation_id,
        typed_req.payload.route,
        env.reply_to,
        mind_phase,
        typed_req.source.name if typed_req.source else None,
        len(messages),
    )

    holder = (typed_req.source.name if typed_req.source else None) or "llm-gateway"
    # Two clocks, not one (gpu-pool stage 6.2): the old single clock started here, before the
    # pool lease, so it reported queue wait plus model time as one number.
    call_clock = grammar_emit.CallClock(pool_node=pool_placement.pool_node())
    try:
        result = await _dispatch_chat(body, correlation_id=str(typed_req.correlation_id), holder=holder,
                                      timing=call_clock)
    except Exception:
        # A crashed call is still an outcome; count it, then let it propagate as before.
        if settings.llm_gateway_grammar_enabled:
            try:
                grammar_emit.get_recorder().record(
                    {"text": "", "raw": {"error": "gateway_exception"}},
                    served_by=None,
                    timing=call_clock,
                )
            except Exception:  # noqa: BLE001
                pass
        call_clock.close()
        call_usage_emit.record_bus_call(
            {}, outcome="gateway_exception", clock=call_clock, correlation_id=str(typed_req.correlation_id),
            route=body.route, holder=holder, verb=body.verb, requested_model=body.model,
        )
        raise
    if settings.llm_gateway_grammar_enabled:
        try:
            grammar_emit.get_recorder().record(
                result,
                served_by=(result.get("served_by") if isinstance(result, dict) else None),
                timing=call_clock,
            )
        except Exception:  # noqa: BLE001 -- telemetry must never break a reply
            logger.warning("llm_gateway_grammar_record_failed", exc_info=True)
    # Per-call token ledger: same call, with its correlation id (the grammar windows have none).
    call_clock.close()
    call_usage_emit.record_bus_call(
        result, outcome=grammar_emit.classify_outcome(result), clock=call_clock,
        correlation_id=str(typed_req.correlation_id), route=body.route, holder=holder, verb=body.verb,
        requested_model=body.model,
    )
    # A refusal / backend failure / unusable request comes back as a normal
    # llm.chat.result (empty content, typed raw.error). Mark the reply degraded so the
    # caller's RPC health counts it, never times it as this hop's speed: live
    # 2026-10-08, gpu_pool_unavailable refusals answered in well under a second
    # taught cortex-exec/cortex-orch's transport baseline a floor ~10x too fast.
    degraded = grammar_emit.degraded_outcome(result)
    if degraded is not None:
        note_degraded(degraded)
    text = result.get("text") if isinstance(result, dict) else str(result)

    # Optional Spark/NeuralHost enrichments. These may be absent depending on
    # which gateway instance handled the request.
    spark_meta = (result.get("spark_meta") if isinstance(result, dict) else None) or {}
    spark_vector = (result.get("spark_vector") if isinstance(result, dict) else None)
    reasoning_content = (result.get("reasoning_content") if isinstance(result, dict) else None)
    inline_think_content = (result.get("inline_think_content") if isinstance(result, dict) else None)
    thinking_source = "provider_reasoning" if bool(str(reasoning_content or "").strip()) else (
        "inline_think" if bool(str(inline_think_content or "").strip()) else "none"
    )
    backend = (result.get("backend") if isinstance(result, dict) else None)
    model_used = (result.get("model") if isinstance(result, dict) else None)
    route_used = (result.get("route") if isinstance(result, dict) else None) or typed_req.payload.route
    served_by = (result.get("served_by") if isinstance(result, dict) else None)
    model_used_early = (result.get("model") if isinstance(result, dict) else None)
    if route_used or served_by:
        logger.info(
            "gateway_llm_route_selected correlation_id=%s route=%s served_by=%s model=%s",
            typed_req.correlation_id,
            route_used,
            served_by,
            model_used_early,
        )
    gateway_label = f"{settings.node_name or 'gateway'}-{settings.service_name}"
    structured_diag = (
        result.get("structured_output_diagnostics") if isinstance(result, dict) else None
    )
    meta = {
        "served_by": served_by,
        "gateway": gateway_label,
        "route": route_used,
        "provider_reasoning_available": bool(str(reasoning_content or "").strip()),
        "inline_think_extracted": bool(str(inline_think_content or "").strip()),
        "thinking_source": thinking_source,
        # Time spent waiting for a pool seat (stage 6.2 clock). Lets a caller with a long seat wait
        # (Orion Prime) tell what happened during the wait from what happened during generation.
        "pool_wait_ms": call_clock.wait_ms,
    }
    if isinstance(structured_diag, dict) and structured_diag:
        meta["structured_output_diagnostics"] = structured_diag
    llm_uncertainty = result.get("llm_uncertainty") if isinstance(result, dict) else None
    if isinstance(llm_uncertainty, dict):
        meta["llm_uncertainty"] = llm_uncertainty
    meta = {k: v for k, v in meta.items() if v is not None}
    if _thought_debug_enabled():
        logger.info(
            "THOUGHT_DEBUG_LLM stage=handle_chat_result corr=%s model=%s reasoning_exists=%s reasoning_len=%s content_len=%s reasoning_snippet=%r content_snippet=%r",
            typed_req.correlation_id,
            model_used,
            bool(str(reasoning_content or "").strip()),
            _debug_len(reasoning_content),
            _debug_len(text),
            _debug_snippet(reasoning_content),
            _debug_snippet(text),
        )

    reasoning_trace = (result.get("reasoning_trace") if isinstance(result, dict) else None)
    if reasoning_content and not (isinstance(reasoning_trace, dict) and str(reasoning_trace.get("content") or "").strip()):
        reasoning_trace = {
            "role": "reasoning",
            "stage": "post_answer",
            "content": reasoning_content,
        }
    out = Envelope[ChatResultPayload](
        kind="llm.chat.result",
        source=_source(),  # [FIX]
        correlation_id=typed_req.correlation_id,
        causality_chain=typed_req.causality_chain,
        payload=ChatResultPayload(
            model_used=model_used,
            content=text or "",
            reasoning_content=reasoning_content,
            inline_think_content=inline_think_content,
            thinking_source=thinking_source,
            reasoning_trace=reasoning_trace,
            usage=(result.get("raw") or {}).get("usage", {}) if isinstance(result, dict) else {},
            raw=(result.get("raw") if isinstance(result, dict) else None) or {},
            spark_meta=spark_meta,
            spark_vector=spark_vector,
            meta=meta or None,
        ),
    )
    trace_content = reasoning_trace.get("content") if isinstance(reasoning_trace, dict) else None
    print(
        "===THINK_HOP=== hop=llm_gateway_out "
        f"corr={typed_req.correlation_id} "
        f"has_reasoning_content={bool(reasoning_content)} "
        f"reasoning_len={len(reasoning_content) if reasoning_content else 0} "
        f"trace_len={len(trace_content) if trace_content else 0} "
        f"inline_think_len={len(inline_think_content) if isinstance(inline_think_content, str) else 0} "
        f"preview={_preview_text(reasoning_content or trace_content)}",
        flush=True,
    )
    response_payload = out.payload
    try:
        resp_keys = sorted(response_payload.model_dump().keys())
    except Exception:
        resp_keys = [type(response_payload).__name__]
    print(
        "===THINK_HOP=== hop=llm_gateway_response_shape "
        f"corr={typed_req.correlation_id} keys={resp_keys}",
        flush=True,
    )
    # skip_embedding_publish: the caller's reply stays out of the vector store (Prime's answer about a value, orion-mind app/prime_values_side.py).
    # The vector store keeps what it is asked to embed, so a turn that is not kept does not ask.
    if (bus_handle and text and not nothing_is_kept() and not NOT_EMBEDDED_ROUTES & {typed_req.payload.route, route_used}
            and (typed_req.payload.options or {}).get("skip_embedding_publish") is not True):
        doc_id = str(typed_req.correlation_id or env.id)
        try:
            asyncio.create_task(
                publish_assistant_embedding(
                    bus_handle,
                    text=text,
                    doc_id=doc_id,
                    trace_id=typed_req.correlation_id,
                )
            )
        except Exception as exc:
            logger.warning("Embedding publish schedule failed doc_id=%s error=%s", doc_id, exc)
    await _maybe_publish_latent_upsert(
        env=env,
        spark_vector=spark_vector,
        backend=backend,
        model_used=model_used or out.payload.model_used,
        session_id=typed_req.payload.session_id,
        user_id=typed_req.payload.user_id,
    )
    return out.model_copy(update={"reply_to": None})


async def _serve_health() -> None:
    config = uvicorn.Config(
        app,
        host="0.0.0.0",
        port=settings.llm_gateway_health_port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    await server.serve()


async def _connect_pool_bus(parent: Any) -> None:
    """Fork the RPC client the pool lease client uses; retry until the bus is reachable. Until
    then every call answers gpu_pool_unavailable (reason pool_bus_unavailable), never a guess."""
    from orion.core.bus.rpc_fork import fork_rpc_client

    delay = 1.0
    while pool_placement.get_bus() is None:
        try:
            pool_placement.set_bus(await fork_rpc_client(parent))
            logger.info("[LLM-GW] gpu pool RPC client ready")
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("[LLM-GW] gpu pool RPC client not ready (%s); retrying in %.0fs", exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[LLM-GW] %(levelname)s - %(message)s")
    cfg = _cfg()
    chat_svc = Rabbit(
        cfg,
        request_channel=settings.channel_llm_intake,
        handler=handle_chat,
        concurrent_handlers=settings.llm_gateway_concurrent_handlers,
    )
    global bus_handle
    bus_handle = chat_svc.bus
    # Placement is the pool's: every call leases over a forked RPC client (lease replies must
    # not be consumed by the chassis' own intake subscriber).
    pool_bus_task = asyncio.create_task(_connect_pool_bus(chat_svc.bus), name="gpu-pool-bus")
    routes = pool_placement.pool_routes()
    logger.info(
        "[LLM-GW] startup gpu_pool_config=%s routes=[%s] timeouts=connect:%s read:%s bus=%s channel=%s",
        settings.gpu_pool_config_path,
        ",".join(f"{name}={spec.work_class}/{spec.priority}" for name, spec in sorted(routes.items())),
        settings.connect_timeout_sec,
        settings.read_timeout_sec,
        cfg.bus_url,
        settings.channel_llm_intake,
    )
    logger.info(
        "Rabbit listening channels=%s bus=%s",
        settings.channel_llm_intake,
        cfg.bus_url,
    )
    tasks = [chat_svc.start(), _serve_health(), pool_bus_task]
    if settings.llm_gateway_call_usage_enabled:
        logger.info("[LLM-GW] per-call token ledger on channel=%s", LLM_CALL_USAGE_CHANNEL)
        tasks.append(run_usage_publisher(chat_svc.bus, call_usage_emit.get_sink(),
                                         source=call_usage_emit.source_ref()))
    if settings.llm_gateway_grammar_enabled:
        logger.info(
            "[LLM-GW] inference grammar windows on window_sec=%s gateway_node=%s",
            settings.llm_gateway_grammar_window_sec,
            settings.node_name or "gateway",
        )
        tasks.append(
            grammar_emit.run_window_publisher(
                chat_svc.bus,
                gateway_node=settings.node_name or "gateway",
                window_sec=settings.llm_gateway_grammar_window_sec,
                slots_provider=pool_placement.role_slots,
            )
        )
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())
