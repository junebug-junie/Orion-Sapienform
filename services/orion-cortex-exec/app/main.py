"""
Canonical Entrypoint for Cortex Exec.
This handles the RabbitMQ/Bus connection and routes requests to the PlanRouter.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from typing import Any, Dict
from uuid import NAMESPACE_URL, UUID, uuid5

import requests
from pydantic import Field, ValidationError

# IMPORTS UPDATED: Added Envelope for generic typing
from orion.core.bus.bus_schemas import BaseEnvelope, Envelope, ServiceRef, CausalityLink
from orion.core.bus.bus_service_chassis import ChassisConfig, Rabbit, Hunter
from orion.core.bus.rpc_degraded import (
    begin_collecting,
    current_degraded_reason,
    end_collecting,
    mark_degraded,
    note_degraded,
    strip_degraded,
)
from orion.core.bus.rpc_health_publish import rpc_health_publish_loop
from orion.core.verbs import VerbRequestV1, VerbResultV1, VerbEffectV1, VerbRuntime

from orion.prime.look_verb import without_words
from orion.schemas.cortex.exec import CortexExecResultPayload
from orion.schemas.cortex.schemas import PlanExecutionRequest, PlanExecutionResult
from orion.schemas.platform import CoreEventV1
from orion.schemas.telemetry.cognition_trace import CognitionTracePayload
from orion.cognition.cortex_payload_extract import cortex_payload_truncated, looks_like_error_text
from orion.cognition.thin_turn_hold import THIN_TURN_KEPT_CHANNEL, held_for_thin_turn, hold, keep
from orion.llm.routes import is_thin_turn_route
from orion.schemas.thin_turn import ThinTurnKeptV1
from orion.schemas.metacognitive_trace import MetacognitiveTraceEnvelope, MetacognitiveTraceV1
from orion.observability.otel_ids import valid_trace_id
from orion.substrate.appraisal.contract import REPAIR_PRESSURE_CONTRACT_METADATA_KEY
from .settings import settings
from .router import PlanRouter
from .dream_publish import build_dream_publish_envelope
from .exec_ctx import build_exec_ctx
from .chat_stance import resolve_autonomy_graphdb_config
from .core_event_cache import get_core_event_cache
from .world_context_capsule_cache import get_world_context_capsule_cache
from .trace_cache import get_trace_cache
from .verb_adapters import LegacyPlanVerb  # noqa: F401 - register verb adapter
from .collapse_verbs import (  # noqa: F401 - register collapse verbs
    LogCollapseMirrorVerb,
    EnrichCollapseMirrorVerb,
    ScoreCausalDensityVerb,
)

logger = logging.getLogger("orion.cortex.exec.main")


def _thought_debug_enabled() -> bool:
    return str(os.getenv("DEBUG_THOUGHT_PROCESS", "false")).strip().lower() in {"1", "true", "yes", "on"}


def _debug_len(value: Any) -> int:
    return len(str(value or ""))


def _debug_snippet(value: Any, max_len: int = 200) -> str:
    text = str(value or "").strip()
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}…"


def _uuid_from_correlation_id(value: str) -> UUID:
    try:
        return UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        return uuid5(NAMESPACE_URL, str(value))


def _request_metadata_sources(
    *,
    req_extra: dict[str, Any],
    ctx: dict[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    ctx_meta = (ctx or {}).get("metadata")
    if isinstance(ctx_meta, dict):
        merged.update(ctx_meta)
    for key, value in req_extra.items():
        if key not in merged:
            merged[key] = value
    return merged


def _substrate_trace_fields(incoming: dict[str, Any]) -> dict[str, Any]:
    contract = incoming.get(REPAIR_PRESSURE_CONTRACT_METADATA_KEY)
    contract_dict = dict(contract) if isinstance(contract, dict) else None
    summary = incoming.get("substrate_effect_summary")
    summary_dict = dict(summary) if isinstance(summary, dict) else None
    level = None
    level_label = None
    changed_behavior = None
    if summary_dict is not None:
        level = summary_dict.get("level")
        level_label = summary_dict.get("level_label")
        changed_behavior = summary_dict.get("changed_behavior")
    elif contract_dict is not None:
        mode = str(contract_dict.get("mode") or "")
        changed_behavior = mode or None
    attached = bool(contract_dict) or bool(summary_dict)
    out: dict[str, Any] = {
        "repair_pressure_contract": contract_dict,
        "substrate_effect_attached": attached,
        "repair_pressure_mode": (contract_dict or {}).get("mode") if contract_dict else None,
        "repair_pressure_level": level,
        "repair_pressure_level_label": level_label,
        "repair_pressure_changed_behavior": changed_behavior,
    }
    if summary_dict is not None:
        out["substrate_effect_summary"] = {
            "appraisal_kind": summary_dict.get("appraisal_kind"),
            "level": summary_dict.get("level"),
            "level_label": summary_dict.get("level_label"),
            "confidence": summary_dict.get("confidence"),
            "changed_behavior": summary_dict.get("changed_behavior"),
            "evidence_count": summary_dict.get("evidence_count"),
        }
    return out


def build_cognition_trace_metadata(
    res: PlanExecutionResult,
    *,
    req_extra: dict | None = None,
    ctx: dict | None = None,
    envelope_trace: dict | None = None,
) -> dict[str, Any]:
    extra = req_extra or {}
    incoming = _request_metadata_sources(req_extra=extra, ctx=ctx)
    steps = res.steps or []
    last_step = steps[-1].step_name if steps else None
    stance_present = any(
        s.step_name == "synthesize_chat_stance_brief" and s.status == "success" for s in steps
    )
    reasoning_present = bool(res.reasoning_content or res.reasoning_trace or res.metacog_traces)
    thinking_present = bool(res.inline_think_content or res.thinking_source)
    thought_source = None
    if res.reasoning_trace:
        thought_source = "reasoning_trace"
    elif res.metacog_traces:
        thought_source = "metacog_traces"
    elif res.inline_think_content:
        thought_source = "inline_think"
    meta = {
        "request_id": res.request_id,
        "status": res.status,
        "verb": res.verb_name,
        "mode": res.mode,
        "route_intent": extra.get("route_intent") or extra.get("routeIntent"),
        "recall_profile": (res.metadata or {}).get("recall_profile") or extra.get("recall_profile"),
        "chat_stance_debug_present": stance_present,
        "mind_handoff_quality": (res.metadata or {}).get("mind_handoff_quality"),
        "reasoning_present": reasoning_present,
        "thinking_present": thinking_present,
        "final_text_present": bool((res.final_text or "").strip()),
        # The model ran out of tokens. The status stays "success": the caller decides whether a cut answer is
        # usable (vision-council throws it away), so a reader of the trace needs this to tell.
        "cut_short": cortex_payload_truncated({"steps": [{"result": s.result} for s in steps]}),
        "canonical_final_step_name": last_step,
        "canonical_thought_source": thought_source,
        "session_id": extra.get("session_id") or extra.get("sessionId") or (ctx or {}).get("session_id"),
        "message_id": extra.get("message_id") or extra.get("messageId") or (ctx or {}).get("message_id"),
        "root_correlation_id": extra.get("root_correlation_id"),
        **_substrate_trace_fields(incoming),
    }
    # The chat trace id only. Other envelope trace keys, including the
    # degraded-reply marker and the Hub span id, stay off this row.
    trace_id = valid_trace_id(envelope_trace)
    if trace_id:
        meta["otel_trace_id"] = trace_id
    if is_thin_turn_route((ctx or {}).get("llm_route") or extra.get("llm_route")):
        meta["thin_turn"] = True    # its stance may be thrown away (orion/cognition/thin_turn_hold.py)
    return meta


THREADS_VERB = "chat_thread_keep"


async def _publish_cognition_trace_for_plan_result(
    *,
    corr_id: str,
    env: BaseEnvelope,
    res: PlanExecutionResult,
    req_extra: dict | None = None,
    ctx: dict | None = None,
) -> None:
    assert svc is not None, "Rabbit service not initialized"
    extra = req_extra or {}
    ctx = ctx or {}

    packs_used = extra.get("packs") or []
    if isinstance(packs_used, str):
        packs_used = [packs_used]

    redact_wonder = res.verb_name == "wonder_move"
    # An answer made of chat words. orion-memory-consolidation keeps it, in a table that the leak guard reads. A copy in the trace tables or the
    # vector store would be outside that guard.
    redact_threads = res.verb_name == THREADS_VERB
    trace_payload = CognitionTracePayload(
        correlation_id=corr_id,
        mode=res.mode or "brain",
        verb=res.verb_name,
        packs=packs_used if isinstance(packs_used, list) else [],
        options=extra.get("options", {}) if isinstance(extra, dict) else {},
        final_text=f"{res.verb_name}:redacted" if redact_wonder or redact_threads else res.final_text,
        steps=[] if redact_wonder or redact_threads else without_words(res.steps),  # wonder and camera words stay out of traces
        timestamp=time.time(),
        source_service=settings.service_name,
        source_node=settings.node_name,
        recall_used=res.memory_used,
        recall_debug=res.recall_debug,
        metadata=build_cognition_trace_metadata(
            res, req_extra=extra, ctx=ctx, envelope_trace=env.trace
        ),
    )

    trace_envelope = CognitionTraceEnvelope(
        source=_source(),
        correlation_id=corr_id,
        causality_chain=env.causality_chain,
        payload=trace_payload,
    )

    await svc.bus.publish(settings.channel_cognition_trace_pub, trace_envelope)
    logger.info("Published CognitionTrace to %s", settings.channel_cognition_trace_pub)
    if redact_threads:      # nor is it Orion's reasoning
        return

    reasoning_trace = next(
        (
            trace
            for trace in (res.metacog_traces or [])
            if isinstance(trace, MetacognitiveTraceV1) and str(trace.content or "").strip()
        ),
        None,
    )
    session_id = extra.get("session_id")
    message_id = extra.get("message_id")
    if not session_id:
        session_id = ctx.get("session_id")
    if not message_id:
        message_id = ctx.get("message_id")

    metacog_payload = MetacognitiveTraceV1(
        correlation_id=corr_id,
        session_id=str(session_id) if session_id is not None else None,
        message_id=str(message_id) if message_id is not None else None,
        trace_role="reasoning",
        trace_stage="pre_answer",
        content=(
            "wonder_move:redacted"
            if redact_wonder
            else (reasoning_trace.content if reasoning_trace is not None else (res.final_text or "")).strip()
        ),
        model=(reasoning_trace.model if reasoning_trace is not None else "unknown"),
        token_count=reasoning_trace.token_count if reasoning_trace is not None else None,
        confidence=reasoning_trace.confidence if reasoning_trace is not None else None,
        metadata={
            **((reasoning_trace.metadata or {}) if reasoning_trace is not None else {}),
            "request_id": res.request_id,
            "status": res.status,
            "fallback_from_final_text": reasoning_trace is None,
        },
    )
    if _thought_debug_enabled():
        logger.info(
            "THOUGHT_DEBUG_METACOG_PUB stage=prepare corr=%s trace_role=%s trace_stage=%s model=%s content_len=%s content_snippet=%r fallback_from_final_text=%s",
            corr_id,
            metacog_payload.trace_role,
            metacog_payload.trace_stage,
            metacog_payload.model,
            _debug_len(metacog_payload.content),
            _debug_snippet(metacog_payload.content),
            reasoning_trace is None,
        )
    # A backend failure is not reasoning. When no real reasoning trace exists this
    # falls back to `res.final_text`, and on a gateway failure that text IS the
    # error sentinel -- so the fallback would publish a transport error labelled
    # `trace_role="reasoning"`. Confirmed live 2026-08-29: during a ~45 min circe
    # outage, 663 gateway timeouts produced 936 rows of `orion_metacognitive_trace`
    # (back to 2026-08-16) whose recorded "reasoning" is
    # "[Error: llamacpp timed out after waiting]", model "unknown".
    #
    # Dropped rather than relabelled because `TraceRole` is a closed Literal
    # (orion/schemas/metacognitive_trace.py) with no honest value for this, and
    # widening it would be a contract change to carry a non-event. Nothing is lost:
    # the failure is already recorded on the gateway's own ERROR lines, in
    # rpc_health latency, and as an `rpc_transport_timeout` grammar atom. Only the
    # *fallback* path is gated -- a genuine reasoning trace that happens to discuss
    # an error is untouched, since `reasoning_trace is not None` there.
    #
    # Uses the repo's canonical detector rather than a new one. This patch first
    # added its own `[Error: ` prefix constant, which review caught as a THIRD copy:
    # `looks_like_error_text()` was moved into cortex_payload_extract on 2026-08-19
    # expressly to be the single home for this exact check, and it is strictly wider
    # (case-insensitive, and it also catches `[error`, `error:`, `traceback`,
    # `internal server error`, `connection refused`, `read timeout`). A narrower
    # private copy would have let a lowercase or no-space variant through this gate.
    if reasoning_trace is None and looks_like_error_text(metacog_payload.content):
        logger.warning(
            "Suppressed metacog trace corr=%s: fallback content is a backend error, "
            "not reasoning (content_len=%s)",
            corr_id,
            _debug_len(metacog_payload.content),
        )
    elif metacog_payload.content:
        async def _publish_metacog(corr: str) -> None:
            await svc.bus.publish(settings.channel_metacog_trace_pub, MetacognitiveTraceEnvelope(
                source=_source(),
                correlation_id=_uuid_from_correlation_id(corr),
                causality_chain=env.causality_chain,
                payload=metacog_payload.model_copy(update={"correlation_id": corr}),
            ))

        # Stored and embedded as Orion's reasoning, so a thin turn's waits until Hub has answered with it.
        if held_for_thin_turn({**extra, **ctx, "correlation_id": corr_id}, "metacog_trace",
                              lambda kept, _bus: _publish_metacog(kept.correlation_id)):
            return
        await _publish_metacog(corr_id)
        logger.info(
            "Published MetacognitiveTrace to %s correlation_id=%s fallback=%s",
            settings.channel_metacog_trace_pub,
            corr_id,
            reasoning_trace is None,
        )
        if _thought_debug_enabled():
            logger.info(
                "THOUGHT_DEBUG_METACOG_PUB stage=published corr=%s channel=%s trace_role=%s trace_stage=%s model=%s content_len=%s content_snippet=%r",
                corr_id,
                settings.channel_metacog_trace_pub,
                metacog_payload.trace_role,
                metacog_payload.trace_stage,
                metacog_payload.model,
                _debug_len(metacog_payload.content),
                _debug_snippet(metacog_payload.content),
            )
    else:
        logger.info(
            "Skipped MetacognitiveTrace publish due to empty content correlation_id=%s",
            corr_id,
        )
        if _thought_debug_enabled():
            logger.info(
                "THOUGHT_DEBUG_METACOG_PUB stage=skipped corr=%s reason=empty_content fallback_from_final_text=%s final_text_len=%s",
                corr_id,
                reasoning_trace is None,
                _debug_len(res.final_text),
            )


class CortexExecRequest(BaseEnvelope):
    kind: str = Field("cortex.exec.request", frozen=True)
    payload: PlanExecutionRequest


class CortexExecResult(BaseEnvelope):
    kind: str = Field("cortex.exec.result", frozen=True)
    payload: CortexExecResultPayload


class CognitionTraceEnvelope(Envelope[CognitionTracePayload]):
    """
    Typed contract for cognition traces aligning to Titanium Envelope[T].
    This ensures the payload is validated as a CognitionTracePayload model,
    not forced into a dict before validation.
    """
    kind: str = Field("cognition.trace", frozen=True)


def _cfg() -> ChassisConfig:
    return ChassisConfig(
        service_name=settings.service_name,
        service_version=settings.service_version,
        node_name=settings.node_name,
        bus_url=settings.orion_bus_url,
        bus_enabled=settings.orion_bus_enabled,
        heartbeat_interval_sec=float(settings.heartbeat_interval_sec),
    )


def _source() -> ServiceRef:
    return ServiceRef(
        name=settings.service_name,
        version=settings.service_version,
        node=settings.node_name,
    )


router = PlanRouter()
svc: Rabbit | None = None
verb_listener: Hunter | None = None
trace_listener: Hunter | None = None
core_event_listener: Hunter | None = None
verb_runtime: VerbRuntime | None = None


def _diagnostic_enabled(payload: PlanExecutionRequest) -> bool:
    try:
        extra = payload.args.extra or {}
        options = extra.get("options") if isinstance(extra, dict) else {}
        return bool(
            settings.diagnostic_mode
            or extra.get("diagnostic")
            or (isinstance(options, dict) and (options.get("diagnostic") or options.get("diagnostic_mode")))
        )
    except Exception:
        return settings.diagnostic_mode


def _resolve_autonomy_backend() -> str:
    backend = (os.getenv("AUTONOMY_REPOSITORY_BACKEND") or "graph").strip().lower()
    return backend if backend in {"graph", "local", "shadow"} else "graph"


def _run_autonomy_graph_probe() -> None:
    from orion.autonomy.graph_gate import autonomy_graph_backend_raw

    if autonomy_graph_backend_raw() == "disabled":
        logger.info("autonomy_graph_probe skipped reason=autonomy_graph_backend_disabled")
        return

    backend = _resolve_autonomy_backend()
    if backend != "graph":
        return

    cfg = resolve_autonomy_graphdb_config()
    endpoint = str(cfg.get("endpoint") or "")
    repo = str(cfg.get("repo") or "collapse")
    user = cfg.get("user")
    password = cfg.get("password")
    auth_present = bool(user and password)
    source = str(cfg.get("source") or "unconfigured")
    endpoint_present = bool(endpoint)

    logger.info(
        "autonomy_graph_probe backend=%s endpoint_present=%s repo=%s auth_present=%s source=%s",
        backend,
        "yes" if endpoint_present else "no",
        repo,
        "yes" if auth_present else "no",
        source,
    )
    if not endpoint_present:
        logger.warning(
            "autonomy_graph_probe result=fail reason=graph_not_configured endpoint=graphdb:unconfigured repo=%s",
            repo,
        )
        return

    timeout_sec = min(max(float(os.getenv("GRAPHDB_PROBE_TIMEOUT_SEC", "3.0")), 1.0), 4.0)
    deep_probe = str(os.getenv("AUTONOMY_GRAPH_PROBE_DEEP", "false")).strip().lower() in {"1", "true", "yes", "on"}
    auth = (str(user), str(password)) if auth_present else None
    ask_query = "ASK { ?s ?p ?o }"
    headers = {
        "Accept": "application/sparql-results+json",
    }
    try:
        response = requests.post(
            endpoint,
            data={"query": ask_query},
            headers=headers,
            timeout=timeout_sec,
            auth=auth,
        )
        if response.status_code == 200:
            parsed_ok = False
            try:
                payload = response.json()
                parsed_ok = isinstance(payload, dict) and isinstance(payload.get("boolean"), bool)
            except Exception:
                body = (response.text or "").strip().lower()
                parsed_ok = body in {"true", "false"} or "<boolean>true</boolean>" in body or "<boolean>false</boolean>" in body
            if parsed_ok:
                logger.info("autonomy_graph_probe result=ok endpoint=%s repo=%s query=ASK", endpoint, repo)
                if not deep_probe:
                    return
                deep_query = "ASK { GRAPH <http://conjourney.net/graph/autonomy/identity> { ?s ?p ?o } }"
                deep_response = requests.post(
                    endpoint,
                    data={"query": deep_query},
                    headers=headers,
                    timeout=timeout_sec,
                    auth=auth,
                )
                if deep_response.status_code == 200:
                    logger.info(
                        "autonomy_graph_probe_deep result=ok endpoint=%s repo=%s graph=autonomy_identity",
                        endpoint,
                        repo,
                    )
                else:
                    logger.warning(
                        "autonomy_graph_probe_deep result=fail reason=http_%s endpoint=%s repo=%s",
                        deep_response.status_code,
                        endpoint,
                        repo,
                    )
                return
            logger.warning(
                "autonomy_graph_probe result=fail reason=parse_error endpoint=%s repo=%s response_snippet=%r",
                endpoint,
                repo,
                _debug_snippet(response.text, max_len=160),
            )
            return
        logger.warning(
            "autonomy_graph_probe result=fail reason=http_%s endpoint=%s repo=%s response_snippet=%r",
            response.status_code,
            endpoint,
            repo,
            _debug_snippet(response.text, max_len=160),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "autonomy_graph_probe result=fail reason=%s endpoint=%s repo=%s",
            exc.__class__.__name__,
            endpoint,
            repo,
        )


def _stamp_degraded(reply: BaseEnvelope, *, reason: str | None = None) -> BaseEnvelope:
    """Mark a reply this service publishes itself (outside the Rabbit chassis, which
    stamps returned replies on its own) as degraded when the request's handling noted
    a degradation -- a gateway refusal, a skipped/refused metacog draft -- or the
    caller passes an explicit ``reason`` (an unusable request). A reply that failed
    after real work is NOT degraded: its wait was real. orion/core/bus/rpc_degraded.py:
    the caller's rpc_request() counts a degraded reply instead of timing it."""
    reason = current_degraded_reason() or reason
    return mark_degraded(reply, reason) if reason else reply


async def handle(env: BaseEnvelope) -> BaseEnvelope:
    corr_id = str(env.correlation_id)
    logger.info(f"Incoming Exec Request: correlation_id={corr_id}")
    trace_id = (env.trace or {}).get("trace_id") or corr_id
    parent_event_id = (env.trace or {}).get("event_id") or (env.trace or {}).get("parent_event_id")

    try:
        req_env = CortexExecRequest.model_validate(env.model_dump(mode="json"))
    except ValidationError as ve:
        logger.error("Validation failed trace_id=%s error=%s", trace_id, ve)
        if settings.publish_cortex_exec_grammar and svc is not None:
            try:
                from .grammar_emit import (
                    build_cortex_exec_grammar_events,
                    new_cortex_exec_collector,
                )
                from .grammar_publish import publish_cortex_exec_grammar_trace

                collector = new_cortex_exec_collector(
                    correlation_id=corr_id,
                    ctx={},
                    code_version=settings.service_version,
                    node_name=settings.node_name,
                )
                collector.record_validation_failed(error_kind="validation_failed")
                await publish_cortex_exec_grammar_trace(
                    svc.bus,
                    build_cortex_exec_grammar_events(collector),
                    correlation_id=corr_id,
                    channel=settings.grammar_event_channel,
                    source_name=settings.service_name,
                    enabled=True,
                )
            except Exception:
                logger.warning(
                    "cortex_exec_grammar_validation_publish_failed corr=%s",
                    corr_id,
                    exc_info=True,
                )
        note_degraded("validation_failed")
        return BaseEnvelope(
            kind="cortex.exec.result",
            source=_source(),
            correlation_id=corr_id,
            causality_chain=env.causality_chain,
            payload={"ok": False, "error": "validation_failed", "details": ve.errors()},
        )

    plan_v = str(req_env.payload.plan.verb_name or "")
    extra_v = req_env.payload.args.extra if req_env.payload.args else {}
    if isinstance(extra_v, dict) and extra_v.get("verb"):
        plan_v = str(extra_v.get("verb") or plan_v)
    step_n = len(req_env.payload.plan.steps)
    logger.info(
        "exec_lane_intake corr=%s trace_id=%s lane=%s channel=%s verb=%s step_count=%s",
        corr_id,
        trace_id,
        settings.exec_lane,
        settings.channel_exec_request,
        plan_v,
        step_n,
    )

    # 1. Extract Context (Handling the Pydantic stripping issue)
    raw_payload = env.payload if isinstance(env.payload, dict) else {}
    payload_context = raw_payload.get("context") or req_env.payload.context or {}

    # 2. Merge Context
    ctx = build_exec_ctx(
        payload_context=payload_context,
        req=req_env.payload,
        trace_id=trace_id,
        parent_event_id=parent_event_id,
        corr_id=corr_id,
    )

    logger.debug(f"Context loaded with {len(ctx.get('messages', []))} history messages.")

    if req_env.payload.plan.metadata and isinstance(req_env.payload.plan.metadata, dict):
        auto_route_meta = req_env.payload.plan.metadata.get("auto_route")
        if isinstance(auto_route_meta, dict):
            logger.info("Exec received auto_route metadata corr=%s mode=%s verb=%s source=%s", corr_id, auto_route_meta.get("route_mode"), auto_route_meta.get("verb"), auto_route_meta.get("source"))

    if str(ctx.get("mode") or "").lower() == "auto":
        logger.warning("Exec received unexpected auto mode corr=%s; executing plan deterministically as provided", corr_id)

    assert svc is not None, "Rabbit service not initialized"

    diagnostic = _diagnostic_enabled(req_env.payload)
    if diagnostic:
        logger.info("Diagnostic PlanExecutionRequest json=%s", req_env.payload.model_dump_json())
        logger.info("Diagnostic args.extra snapshot corr=%s payload=%s", env.correlation_id, req_env.payload.args.extra)
        ctx["diagnostic"] = True

    # 3. Execute Plan
    res = await router.run_plan(
        _bus_for_rpc(),
        source=_source(),
        req=req_env.payload,
        correlation_id=corr_id,
        ctx=ctx,
    )

    # 4. Side effects after plan (grammar flush in finally — independent of cognition success)
    cognition_error: str | None = None
    try:
        try:
            await _publish_cognition_trace_for_plan_result(
                corr_id=corr_id,
                env=env,
                res=res,
                req_extra=(req_env.payload.args.extra if req_env.payload.args else {}) or {},
                ctx=ctx,
            )
        except Exception as e:
            logger.error(f"Failed to publish CognitionTrace: {e}", exc_info=True)
            cognition_error = str(e)

        if cognition_error is None:
            dream_publish_attempted = False
            dream_publish_ok = False
            dream_publish_error: str | None = None
            try:
                dream_env = build_dream_publish_envelope(
                    source=_source(),
                    causality_chain=list(env.causality_chain or []),
                    correlation_id=corr_id,
                    res=res,
                    context=ctx,
                    extra=req_env.payload.args.extra if req_env.payload.args else None,
                )
                if dream_env is not None:
                    dream_publish_attempted = True
                    await svc.bus.publish(settings.channel_dream_log, dream_env)
                    dream_publish_ok = True
                    logger.info("Published dream.result.v1 to %s", settings.channel_dream_log)
            except Exception as exc:
                dream_publish_error = str(exc)
                logger.warning("dream.result.v1 publish skipped/failed corr=%s err=%s", corr_id, exc)
            finally:
                metadata = res.metadata if isinstance(res.metadata, dict) else {}
                metadata = dict(metadata)
                metadata["dream_result_publish_attempted"] = dream_publish_attempted
                metadata["dream_result_published"] = dream_publish_ok
                if dream_publish_error:
                    metadata["dream_result_publish_error"] = dream_publish_error
                res.metadata = metadata

            if env.reply_to:
                res_payload = res.model_dump(mode="json")
                reasoning_content = res_payload.get("reasoning_content") if isinstance(res_payload, dict) else None
                reasoning_trace = res_payload.get("reasoning_trace") if isinstance(res_payload, dict) else None
                trace_content = reasoning_trace.get("content") if isinstance(reasoning_trace, dict) else None
                preview_text = repr(str((reasoning_content if isinstance(reasoning_content, str) else None) or trace_content or "")[:220])
                print(
                    "===THINK_HOP=== hop=exec_out "
                    f"corr={corr_id} "
                    f"payload_keys={sorted(res_payload.keys()) if isinstance(res_payload, dict) else []} "
                    f"reasoning_len={len(reasoning_content) if isinstance(reasoning_content, str) else 0} "
                    f"trace_len={len(trace_content) if isinstance(trace_content, str) else 0} "
                    f"metacog_count={len(res_payload.get('metacog_traces')) if isinstance(res_payload.get('metacog_traces'), list) else 0} "
                    f"preview={preview_text}",
                    flush=True,
                )
                manual_result = _stamp_degraded(
                    CortexExecResult(
                        source=_source(),
                        correlation_id=corr_id,
                        causality_chain=env.causality_chain,
                        payload=CortexExecResultPayload(ok=True, result=res_payload),
                    )
                )
                publish_started = time.perf_counter()
                try:
                    await svc.bus.publish(env.reply_to, manual_result)
                except Exception as exc:
                    elapsed = time.perf_counter() - publish_started
                    logger.warning(
                        "Exec result publish failed corr=%s reply=%s elapsed=%.2fs error=%s",
                        corr_id,
                        env.reply_to,
                        elapsed,
                        exc,
                    )
                else:
                    elapsed = time.perf_counter() - publish_started
                    logger.info(
                        "Exec result published corr=%s reply=%s elapsed=%.2fs",
                        corr_id,
                        env.reply_to,
                        elapsed,
                    )
            else:
                logger.warning("Exec result missing reply_to corr=%s", corr_id)
    finally:
        try:
            from .grammar_publish import flush_cortex_exec_grammar

            collector = ctx.get("_cortex_exec_grammar_collector")
            if collector is not None:
                collector.record_result_emitted(
                    reply_present=bool(env.reply_to),
                    status=str(res.status),
                )
            await flush_cortex_exec_grammar(
                svc.bus,
                collector,
                correlation_id=corr_id,
                channel=settings.grammar_event_channel,
                source_name=settings.service_name,
                enabled=settings.publish_cortex_exec_grammar,
            )
        except Exception:
            logger.warning(
                "cortex_exec_grammar_egress_publish_failed corr=%s",
                corr_id,
                exc_info=True,
            )

    if cognition_error is not None:
        return CortexExecResult(
            source=_source(),
            correlation_id=corr_id,
            causality_chain=env.causality_chain,
            payload=CortexExecResultPayload(ok=False, error=cognition_error),
        )

    return CortexExecResult(
        source=_source(),
        correlation_id=corr_id,
        causality_chain=env.causality_chain,
        payload=CortexExecResultPayload(ok=True, result=res.model_dump(mode="json")),
    )

def _derive_envelope(env: BaseEnvelope, *, kind: str, payload: dict) -> BaseEnvelope:
    parent_link = CausalityLink(
        correlation_id=env.correlation_id,
        kind=env.kind,
        source=env.source,
        created_at=env.created_at,
    )
    return BaseEnvelope(
        kind=kind,
        source=_source(),
        correlation_id=env.correlation_id,
        causality_chain=[*env.causality_chain, parent_link],
        # The request's own degraded marker (if a caller ever sent one) is not this
        # reply's verdict; replies are stamped explicitly by _stamp_degraded.
        trace=strip_degraded(env.trace),
        payload=payload,
    )


async def handle_trace(env: BaseEnvelope) -> None:
    # Cache recent traces for metacognition context
    try:
        raw = env.payload if isinstance(env.payload, dict) else {}
        # Best effort parsing
        try:
            trace = CognitionTracePayload.model_validate(raw)
        except Exception:
            # Fallback for untyped or partial payloads
            trace = CognitionTracePayload(
                correlation_id=str(env.correlation_id),
                mode="unknown",
                verb="unknown",
                final_text=str(raw.get("final_text") or ""),
                steps=[],
                timestamp=time.time(),
                source_service=env.source.name,
                source_node=env.source.node,
            )
        # The last few of these are read back to Orion as what they just thought. Every lane hears Hub's word.
        if (trace.metadata or {}).get("thin_turn"):
            hold(trace.correlation_id, "trace_cache", lambda kept, _bus: get_trace_cache().append(
                trace.model_copy(update={"correlation_id": kept.correlation_id})))
        else:
            get_trace_cache().append(trace)
    except Exception as e:
        logger.warning(f"Failed to cache trace: {e}")


async def handle_thin_turn_kept(env: BaseEnvelope) -> None:
    """Hub answered with a thin stance: store what this lane held for it."""
    await keep(ThinTurnKeptV1.model_validate(env.payload), svc.bus)


async def handle_embodiment_perception(env: BaseEnvelope) -> None:
    """Gated + fail-open ingest of town perception into the latest-wins cache."""
    try:
        from .embodiment_background import ingest_perception_payload

        raw = env.payload if isinstance(env.payload, dict) else {}
        ingest_perception_payload(raw)
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to ingest embodiment perception: %s", e)


async def _embodiment_background_loop() -> None:
    """Gated background (D) emit loop from the cached perception. Fail-open."""
    from .embodiment_background import maybe_emit_background_intent

    interval = max(float(settings.embodiment_background_interval_sec), 1.0)
    player_id = str(settings.embodiment_orion_player_id or "").strip()
    if not player_id:
        logger.info("embodiment_background_loop_skipped reason=missing_AITOWN_ORION_PLAYER_ID")
        return
    while True:
        try:
            await maybe_emit_background_intent(
                bus=svc.bus,
                source=_source(),
                player_id=player_id,
                enabled=settings.embodiment_d_background_enabled,
                channel=settings.embodiment_channel_intent,
            )
        except Exception:  # noqa: BLE001
            logger.warning("embodiment_background_loop_iteration_failed", exc_info=True)
        await asyncio.sleep(interval)


async def handle_core_event(env: BaseEnvelope) -> None:
    try:
        raw = env.payload if isinstance(env.payload, dict) else {}
        try:
            event = CoreEventV1.model_validate(raw)
            event_data = event.model_dump(mode="json")
        except Exception:
            event_data = {"event": raw.get("event"), "payload": raw.get("payload"), "meta": raw.get("meta")}
        get_core_event_cache().append(event_data)
    except Exception as e:
        logger.warning("Failed to cache core event: %s", e)


async def handle_world_context_capsule(env: BaseEnvelope) -> None:
    # orion:world_context:daily_capsule -- orion-world-pulse publishes on every
    # run (services/orion-world-pulse/app/services/emit_sql.py). Cache the raw
    # payload dict as-is; app/executor.py's filter_world_context_capsule expects
    # the same shape produced by WorldContextCapsuleV1.model_dump(mode="json").
    try:
        raw = env.payload if isinstance(env.payload, dict) else {}
        get_world_context_capsule_cache().set(raw)
        logger.info(
            "world_context_capsule_cached capsule_id=%s salient_topics=%s",
            raw.get("capsule_id"),
            len(raw.get("salient_topics") or []),
        )
    except Exception as e:
        logger.warning("Failed to cache world context capsule: %s", e)


def _is_threads_call(req: VerbRequestV1) -> bool:
    plan = (req.payload or {}).get("plan")
    return isinstance(plan, dict) and plan.get("verb_name") == THREADS_VERB


async def handle_verb_request(env: BaseEnvelope) -> None:
    """orion:verb:request is a Hunter (no chassis reply), so this handler opens its own
    degraded-reply collector and stamps the verb.result it publishes."""
    token = begin_collecting()
    try:
        await _handle_verb_request(env)
    finally:
        end_collecting(token)


async def _handle_verb_request(env: BaseEnvelope) -> None:
    assert svc is not None, "Rabbit service not initialized"
    assert verb_runtime is not None, "Verb runtime not initialized"

    raw_payload = env.payload if isinstance(env.payload, dict) else {}
    corr_id = str(env.correlation_id or raw_payload.get("request_id") or "unknown")
    reply_channel = str(env.reply_to or "orion:verb:result")
    try:
        req = VerbRequestV1.model_validate(raw_payload)
    except ValidationError as ve:
        logger.warning(
            "verb_runtime_validation_failed corr=%s reply=%s request_id=%s error=%s",
            corr_id,
            reply_channel,
            raw_payload.get("request_id"),
            ve,
        )
        error_result = VerbResultV1(
            verb=str(raw_payload.get("trigger") or raw_payload.get("verb") or "unknown"),
            ok=False,
            error=f"invalid_request:{ve}",
            request_id=raw_payload.get("request_id"),
        )
        result_env = _stamp_degraded(
            _derive_envelope(env, kind="verb.result", payload=error_result.model_dump(mode="json")),
            reason="validation_failed",
        )
        await svc.bus.publish(reply_channel, result_env)
        if reply_channel != "orion:verb:result":
            await svc.bus.publish("orion:verb:result", result_env)
        return

    logger.info(
        "verb_runtime_intake corr=%s reply=%s request_id=%s trigger=%s",
        corr_id,
        reply_channel,
        req.request_id,
        req.trigger,
    )
    result = await verb_runtime.handle_request(
        req,
        extra_meta={
            "bus": _bus_for_rpc(),
            "source": _source(),
            "correlation_id": corr_id,
        },
    )

    result_env = _stamp_degraded(
        _derive_envelope(env, kind="verb.result", payload=result.model_dump(mode="json")),
    )
    await svc.bus.publish(reply_channel, result_env)
    logger.info(
        "verb_runtime_result corr=%s reply=%s request_id=%s ok=%s",
        corr_id,
        reply_channel,
        result.request_id,
        result.ok,
    )
    if reply_channel != "orion:verb:result" and not _is_threads_call(req):
        await svc.bus.publish("orion:verb:result", result_env)
        logger.info(
            "verb_runtime_result_legacy_mirror corr=%s reply=%s legacy_channel=orion:verb:result request_id=%s",
            corr_id,
            reply_channel,
            result.request_id,
        )

    try:
        if req.trigger == "legacy.plan":
            plan_req = PlanExecutionRequest.model_validate(req.payload)
            result_payload = result.output if isinstance(result.output, dict) else {}
            plan_result_payload = result_payload.get("result") if isinstance(result_payload.get("result"), dict) else result_payload
            plan_result = PlanExecutionResult.model_validate(plan_result_payload)
            plan_ctx = plan_req.context if isinstance(plan_req.context, dict) else {}
            plan_extra = plan_req.args.extra if plan_req.args else {}
            dream_env = build_dream_publish_envelope(
                source=_source(),
                causality_chain=list(env.causality_chain or []),
                correlation_id=corr_id,
                res=plan_result,
                context=plan_ctx,
                extra=plan_extra,
            )
            if dream_env is not None:
                await svc.bus.publish(settings.channel_dream_log, dream_env)
                logger.info("Published dream.result.v1 to %s via verb runtime", settings.channel_dream_log)
            if result.ok:
                await _publish_cognition_trace_for_plan_result(
                    corr_id=corr_id,
                    env=env,
                    res=plan_result,
                    req_extra=plan_extra or {},
                    ctx=plan_ctx,
                )
    except Exception as exc:
        logger.warning("legacy.plan side-effect publish skipped/failed corr=%s err=%s", corr_id, exc)

    for effect in result.effects:
        effect_model = effect if isinstance(effect, VerbEffectV1) else VerbEffectV1.model_validate(effect)
        effect_env = _derive_envelope(env, kind="verb.effect", payload=effect_model.model_dump(mode="json"))
        await svc.bus.publish(f"orion:effect:{effect_model.kind}", effect_env)


svc = Rabbit(
    _cfg(),
    request_channel=settings.channel_exec_request,
    handler=handle,
    concurrent_handlers=settings.exec_concurrent_handlers,
)
from .attention_schema_publish import bind_attention_schema_bus
from .current_turn_llm_signals import bind_current_turn_llm_signals_bus
from .pre_turn_appraisal import bind_pre_turn_appraisal_bus, handle_pre_turn_appraisal_request
from orion.situational.state_buses import bind_situation_state_buses

pre_turn_appraisal_svc = Rabbit(
    _cfg(),
    request_channel=settings.channel_pre_turn_appraisal_request,
    handler=handle_pre_turn_appraisal_request,
    # Every Hub turn awaits this check. Serial handling made a turn wait behind other
    # turns' checks: 2026-11-12 a 2.4 s check sat 180 s behind world-pulse checks that
    # could not fit the fast lane, and the Hub timed it out. GPU work still queues in the pool.
    concurrent_handlers=True,
)
# Unified-turn latency L4: stance_context_prepare, one channel per exec lane so
# orion-thought's prepare lands on the same container as its stance_react.
from orion.schemas.stance_context_prepare import stance_context_prepare_channel
from .stance_prepare import handle_stance_context_prepare

STANCE_CONTEXT_PREPARE_CHANNEL = stance_context_prepare_channel(settings.channel_exec_request)
stance_prepare_svc: Rabbit | None = (
    Rabbit(
        _cfg(),
        request_channel=STANCE_CONTEXT_PREPARE_CHANNEL,
        handler=handle_stance_context_prepare,
        # A handler awaits a ~9 s build; serial handling would leave a second
        # turn's prepare unregistered until the first finished.
        concurrent_handlers=True,
    )
    if STANCE_CONTEXT_PREPARE_CHANNEL
    else None
)
_rpc_bus = None
_rpc_health_stop = asyncio.Event()
_rpc_health_task: "asyncio.Task | None" = None


def _bus_for_rpc():
    return _rpc_bus if _rpc_bus is not None else svc.bus


async def _close_rpc_bus() -> None:
    global _rpc_bus
    if _rpc_bus is not None:
        from contextlib import suppress

        with suppress(Exception):
            await _rpc_bus.close()
        _rpc_bus = None


async def _stop_rpc_health_publish() -> None:
    _rpc_health_stop.set()
    if _rpc_health_task is not None:
        from contextlib import suppress

        with suppress(Exception):
            await _rpc_health_task


verb_runtime = VerbRuntime(
    service_name=settings.service_name,
    instance_id=settings.node_name,
    bus=svc.bus,
    logger=logger,
    allow_backdoor=settings.orion_verb_backdoor_enabled,
)
_lane = str(settings.exec_lane or "chat").strip().lower()
if _lane in {"chat", ""}:
    verb_listener = Hunter(
        _cfg(),
        handler=handle_verb_request,
        patterns=["orion:verb:request"],
        concurrent_handlers=True,
    )
else:
    verb_listener = None
    logger.info("exec_verb_listener_disabled lane=%s (direct exec lane intake only)", settings.exec_lane)
trace_listener = Hunter(_cfg(), handler=handle_trace, patterns=["orion:cognition:trace"])
thin_turn_kept_listener = Hunter(_cfg(), handler=handle_thin_turn_kept, patterns=[THIN_TURN_KEPT_CHANNEL])
core_event_listener = Hunter(_cfg(), handler=handle_core_event, patterns=[settings.channel_core_events])
embodiment_perception_listener: Hunter | None = None
if settings.embodiment_perception_cortex_enabled:
    embodiment_perception_listener = Hunter(
        _cfg(),
        handler=handle_embodiment_perception,
        patterns=[settings.embodiment_channel_perception],
    )
world_context_capsule_listener: Hunter | None = None
if settings.world_pulse_stance_enabled:
    world_context_capsule_listener = Hunter(
        _cfg(),
        handler=handle_world_context_capsule,
        patterns=["orion:world_context:daily_capsule"],
    )


async def main() -> None:
    global _rpc_bus
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True)
    pageindex_base_url = str(settings.journal_pageindex_service_url or "").strip()
    pageindex_client_enabled = bool(pageindex_base_url)
    logger.info(
        "startup journal_pageindex_service_base_url=%s journal_pageindex_client_enabled=%s",
        pageindex_base_url,
        pageindex_client_enabled,
    )
    logger.info(
        "Starting cortex-exec lane=%s channel=%s bus=%s verb_intake=%s pre_turn_handler=%s",
        settings.exec_lane,
        settings.channel_exec_request,
        settings.orion_bus_url,
        "on" if verb_listener is not None else "off",
        "on" if settings.enable_pre_turn_appraisal_handler else "off",
    )
    logger.info(
        "unified_grounding flag=ORION_UNIFIED_GROUNDING_ENABLED enabled=%s lane=%s",
        bool(settings.orion_unified_grounding_enabled),
        settings.exec_lane,
    )
    # Advertise that this process reads the assertion-core graph shapes, so the referent/
    # assertion projectors' readiness gate can open. Background thread; never blocks or raises.
    from orion.substrate.reader_capability import advertise_at_startup

    advertise_at_startup()
    _run_autonomy_graph_probe()
    await svc.bus.connect()
    from .health_http import create_health_app, start_health_server

    health_app = create_health_app(
        redis_getter=lambda: getattr(svc.bus, "redis", None),
        intake_channel=settings.channel_exec_request,
        service_name=settings.service_name,
        service_version=settings.service_version,
    )
    health_task = await start_health_server(
        app=health_app,
        host="0.0.0.0",
        port=int(settings.health_http_port),
    )
    from orion.core.bus.rpc_fork import fork_rpc_client

    _rpc_bus = await fork_rpc_client(svc.bus)
    verb_runtime.bus = _rpc_bus
    if settings.enable_pre_turn_appraisal_handler:
        bind_pre_turn_appraisal_bus(_rpc_bus or svc.bus)
    bind_current_turn_llm_signals_bus(_rpc_bus or svc.bus)
    bind_attention_schema_bus(_rpc_bus or svc.bus)
    # Conversation phase, Juniper's affect read, identity-ask cooldown: one
    # helper shared with orion-hub, which builds the unified turn's
    # situation brief in its own process -- see orion/situational/state_buses.py.
    bind_situation_state_buses(_rpc_bus or svc.bus)
    logger.info("exec_rpc_bus_fork_ready")
    assert trace_listener is not None, "Trace listener not initialized"
    assert core_event_listener is not None, "Core event listener not initialized"
    try:
        if verb_listener is not None:
            await verb_listener.start_background()
        await trace_listener.start_background()
        await thin_turn_kept_listener.start_background()
        await core_event_listener.start_background()
        if embodiment_perception_listener is not None:
            await embodiment_perception_listener.start_background()
            logger.info(
                "embodiment_perception_listener_started channel=%s",
                settings.embodiment_channel_perception,
            )
        if world_context_capsule_listener is not None:
            await world_context_capsule_listener.start_background()
            logger.info("world_context_capsule_listener_started channel=orion:world_context:daily_capsule")
        if settings.embodiment_d_background_enabled:
            asyncio.create_task(_embodiment_background_loop(), name="embodiment-background")
            logger.info(
                "embodiment_background_loop_started interval=%ss channel=%s",
                settings.embodiment_background_interval_sec,
                settings.embodiment_channel_intent,
            )
        if settings.rpc_health_publish_enabled:
            global _rpc_health_task
            _rpc_health_task = asyncio.create_task(
                rpc_health_publish_loop(
                    bus_getter=_bus_for_rpc,
                    service=settings.service_name,
                    node=settings.node_name,
                    # All four lane containers share service="cortex-exec"; the lane is
                    # what tells a :background backlog apart from :chat downstream.
                    instance=settings.exec_lane,
                    source=_source(),
                    interval_sec=settings.rpc_health_publish_interval_sec,
                    stop_event=_rpc_health_stop,
                    include_channel_latency=settings.rpc_health_channel_latency_enabled,
                ),
                name="rpc-health-publish",
            )
            logger.info(
                "rpc_health_publish_started interval=%ss channel=orion:rpc_health:snapshot "
                "instance=%s channel_latency=%s",
                settings.rpc_health_publish_interval_sec,
                settings.exec_lane,
                settings.rpc_health_channel_latency_enabled,
            )
        starters: list[Any] = [svc.start(), health_task]
        if settings.enable_pre_turn_appraisal_handler:
            starters.insert(1, pre_turn_appraisal_svc.start())
        if stance_prepare_svc is not None:
            starters.insert(1, stance_prepare_svc.start())
        logger.info(
            "stance_context_prepare_listener channel=%s lane=%s",
            STANCE_CONTEXT_PREPARE_CHANNEL or "off",
            settings.exec_lane,
        )
        await asyncio.gather(*starters)
    finally:
        await _stop_rpc_health_publish()
        await _close_rpc_bus()


if __name__ == "__main__":
    asyncio.run(main())
