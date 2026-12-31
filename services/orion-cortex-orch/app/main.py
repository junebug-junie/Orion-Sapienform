# services/orion-cortex-orch/app/main.py
from __future__ import annotations

import asyncio
import logging
import traceback
import json
import os
from datetime import datetime, timezone

from pydantic import Field, ValidationError

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, Rabbit, Hunter
from orion.core.bus.rpc_health_publish import rpc_health_publish_loop
from orion.normalizers.agent_trace import build_agent_trace_summary

# REMOVED: dispatch_metacognition_tick
from .orchestrator import (
    call_verb_runtime,
    dispatch_dream_trigger,
    dispatch_metacog_trigger,
    effective_verb_rpc_timeout_sec,
)
from .settings import get_settings
from .decision_router import DecisionRouter
from .memory_extractor import handle_memory_history_turn
from .workflow_runtime import (
    execute_chat_workflow,
    execute_workflow_schedule_management,
    has_explicit_workflow_request,
    has_workflow_schedule_management_request,
)
from .durable_runs import dispatch_durable_run, has_durable_run_request
from .physiology_bid import release as physiology_shadow_release, shadow_bid as physiology_shadow_bid
from orion.spark.concept_induction.profile_repository import concept_profile_parity_evidence_snapshot
from orion.schemas.cortex.contracts import CortexClientRequest, CortexClientResult
from orion.schemas.cortex.schemas import StepExecutionResult
from orion.cognition.verb_activation import is_active, is_runtime_entry_verb
from orion.cognition.answer_contract_normalize import bootstrap_answer_contract_on_request, enrich_answer_contract_after_routing

logger = logging.getLogger("orion.cortex.orch")
PROCESS_STARTED_AT_UTC = datetime.now(timezone.utc)


def _log_mind_http_timeout_config() -> None:
    s = get_settings()
    logger.info(
        "orch_mind_startup_config ORION_MIND_TIMEOUT_SEC=%s ORION_MIND_BASE_URL=%s "
        "recommended inner Mind MIND_LLM_TIMEOUT_SEC=60 wall_ms=180000",
        s.orion_mind_timeout_sec,
        (s.orion_mind_base_url or "").rstrip("/") or "(unset)",
    )
    if float(s.orion_mind_timeout_sec) * 1000.0 <= float(s.mind_wall_ms_default):
        logger.warning(
            "orch_mind_timeout_hierarchy_risky ORION_MIND_TIMEOUT_SEC=%s "
            "should exceed MIND_WALL_MS_DEFAULT=%s (recommended 210s > 180s)",
            s.orion_mind_timeout_sec,
            s.mind_wall_ms_default,
        )


_log_mind_http_timeout_config()

# Channels
# We only listen for the trigger now. The SQL Writer handles the ticks independently.


class CortexOrchRequest(BaseEnvelope):
    kind: str = Field("cortex.orch.request", frozen=True)
    payload: CortexClientRequest


class CortexOrchResult(BaseEnvelope):
    kind: str = Field("cortex.orch.result", frozen=True)
    payload: CortexClientResult


def _is_diagnostic(raw_payload: dict | None) -> bool:
    if get_settings().diagnostic_mode:
        return True
    opts = (raw_payload or {}).get("options") if isinstance(raw_payload, dict) else {}
    return bool(isinstance(opts, dict) and (opts.get("diagnostic") or opts.get("diagnostic_mode")))




def _normalize_and_validate_verb(req: CortexClientRequest) -> tuple[bool, str | None]:
    mode = (req.mode or "brain").lower()
    verb = (req.verb or "").strip()

    if mode == "auto":
        req.verb = None
        return True, None

    if not verb:
        if mode == "brain":
            req.verb = "chat_general"
            verb = req.verb
        else:
            req.verb = None
            return True, None

    if mode in {"agent", "council"} and is_runtime_entry_verb(verb):
        req.verb = verb
        return True, None

    if not is_active(verb, node_name=get_settings().node_name):
        return False, verb

    req.verb = verb
    return True, None



def _safe_req_verb(req: CortexClientRequest | None, raw_payload: dict | None = None) -> str:
    if req is not None:
        value = getattr(req, "verb", None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if isinstance(raw_payload, dict):
        for key in ("verb", "verb_name", "requested_verb"):
            value = raw_payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return "unknown"

def _cfg() -> ChassisConfig:
    s = get_settings()
    return ChassisConfig(
        service_name=s.service_name,
        service_version=s.service_version,
        node_name=s.node_name,
        bus_url=s.orion_bus_url,
        bus_enabled=s.orion_bus_enabled,
        heartbeat_interval_sec=float(s.heartbeat_interval_sec or 10.0),
    )




def _should_auto_route(req: CortexClientRequest, env: BaseEnvelope) -> tuple[bool, str]:
    options = req.options if isinstance(req.options, dict) else {}
    route_intent = str(options.get("route_intent") or req.route_intent or "none").lower()
    requested = route_intent == "auto" or str(req.mode).lower() == "auto"
    source_name = ((env.source.name if env.source else "") or "").strip().lower()
    allowlisted = source_name in {"cortex-gateway"}

    if not requested:
        return False, "intent_none"
    if not allowlisted:
        return False, f"source_not_allowlisted:{source_name or 'unknown'}"
    return True, "intent_auto_allowlisted"
def _source() -> ServiceRef:
    s = get_settings()
    return ServiceRef(name=s.service_name, version=s.service_version, node=s.node_name)


def _runtime_identity() -> dict[str, str]:
    s = get_settings()
    return {
        "service": s.service_name,
        "version": s.service_version,
        "node": s.node_name,
        "git_sha": os.getenv("GIT_SHA") or os.getenv("SOURCE_COMMIT") or "unknown",
        "build_timestamp": os.getenv("BUILD_TIMESTAMP") or "unknown",
        "environment": os.getenv("ORION_ENV") or os.getenv("ENVIRONMENT") or "unknown",
        "process_started_at": PROCESS_STARTED_AT_UTC.isoformat(),
        "now_utc": datetime.now(timezone.utc).isoformat(),
    }


_shadow_release_tasks: set[asyncio.Task] = set()


def _release_shadow_reservation(sent) -> None:
    """The dispatch returned (its act closed): release the shadow want's reservation in the
    background, so the reply never waits on the economy."""
    if sent is None:
        return
    task = asyncio.get_running_loop().create_task(physiology_shadow_release(sent))
    _shadow_release_tasks.add(task)
    task.add_done_callback(_shadow_release_tasks.discard)


async def handle(env: BaseEnvelope) -> BaseEnvelope:
    sref = _source()
    logger.info(f"Handling Orch Request kind={env.kind} corr_id={env.correlation_id}")

    if env.kind == "orion.cortex.orch.info.request.v1":
        runtime = _runtime_identity()
        runtime["concept_profile_parity_evidence"] = concept_profile_parity_evidence_snapshot()
        return BaseEnvelope(
            kind="orion.cortex.orch.info.result.v1",
            source=sref,
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload=runtime,
        )

    if env.kind not in ("cortex.orch.request", "legacy.message"):
        return CortexOrchResult(
            source=sref,
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload=CortexClientResult(
                ok=False,
                mode="brain",
                verb="unknown",
                status="fail",
                final_text=None,
                memory_used=False,
                recall_debug={},
                steps=[],
                error={"message": f"unsupported_kind:{env.kind}"},
                correlation_id=str(env.correlation_id),
            ).model_dump(mode="json"),
        )

    # 1. Ingress Validation
    route_meta: dict | None = None
    try:
        raw_payload = env.payload if isinstance(env.payload, dict) else {}
        diagnostic = _is_diagnostic(raw_payload)

        if diagnostic:
            logger.info(
                "Diagnostic ingress payload (raw) corr=%s json=%s",
                str(env.correlation_id),
                json.dumps(raw_payload, default=str),
            )
        req = CortexClientRequest.model_validate(raw_payload)
        req = bootstrap_answer_contract_on_request(req)
        context_metadata = req.context.metadata if isinstance(req.context.metadata, dict) else {}
        capability_bridge = bool(context_metadata.get("capability_bridge"))
        requested_verb = context_metadata.get("requested_verb")

        logger.info(
            "orch_intake corr=%s source=%s reply=%s mode=%s verb=%s requested_verb=%s capability_bridge=%s supervised=%s recall_enabled=%s recall_profile=%s packs=%s",
            str(env.correlation_id),
            (env.source.name if env.source else "unknown"),
            env.reply_to,
            req.mode,
            req.verb,
            requested_verb,
            capability_bridge,
            bool((req.options or {}).get("supervised")),
            req.recall.enabled,
            req.recall.profile,
            req.packs,
        )
        if diagnostic:
            logger.info("Diagnostic CortexClientRequest json=%s", req.model_dump_json())

        should_route, route_reason = _should_auto_route(req, env)
        logger.info(
            "auto_depth_gate corr_id=%s should_auto=%s reason=%s source=%s mode=%s route_intent=%s",
            str(env.correlation_id),
            should_route,
            route_reason,
            ((env.source.name if env.source else "") or "unknown"),
            req.mode,
            (req.options.get("route_intent") if isinstance(req.options, dict) else None) or req.route_intent,
        )

        if should_route:
            router = DecisionRouter(_bus_for_rpc())
            routed = await router.route(req, correlation_id=str(env.correlation_id), source=sref)
            req = routed.request
            route_meta = routed.decision.model_dump(mode="json")
            output_mode_decision = getattr(routed, "output_mode_decision", None)
            if output_mode_decision is not None and hasattr(output_mode_decision, "model_dump"):
                route_meta["output_mode_decision"] = output_mode_decision.model_dump()
            logger.info(
                "auto_depth_result corr_id=%s depth=%s primary_verb=%s router_source=%s confidence=%.2f",
                str(env.correlation_id),
                routed.decision.execution_depth,
                routed.decision.primary_verb,
                routed.decision.source,
                routed.decision.confidence,
            )
        elif str(req.mode).lower() == "auto":
            logger.info("auto_route_gate corr_id=%s fallback_mode=brain reason=%s", str(env.correlation_id), route_reason)
            req.mode = "brain"

        req = enrich_answer_contract_after_routing(req)
        ac_opts = (req.options or {}).get("answer_contract") if isinstance(req.options, dict) else {}
        if isinstance(ac_opts, dict):
            logger.info(
                "answer_contract_normalized corr=%s request_kind=%s preferred_render_style=%s classifier_style=%s",
                str(env.correlation_id),
                ac_opts.get("request_kind"),
                ac_opts.get("preferred_render_style"),
                (req.context.metadata or {}).get("classifier_preferred_render_style")
                if isinstance(req.context.metadata, dict)
                else None,
            )

        # Durable cognition runs: cortex is the kickoff, the runner does the
        # work (app/durable_runs.py). Checked before every routing branch --
        # an explicit metadata key, like workflow_request below.
        if has_durable_run_request(req):
            # Must use get_settings() — bare `settings` is undefined here and
            # NameError'd every curiosity durable kickoff (live 2026-09-15).
            s = get_settings()
            durable_result = await dispatch_durable_run(
                admission_enabled=s.durable_admission_enabled,
                receipt_timeout_sec=s.durable_receipt_timeout_sec,
                bus=_bus_for_rpc(),
                source=sref,
                req=req,
                correlation_id=str(env.correlation_id),
            )
            return CortexOrchResult(
                source=sref,
                correlation_id=env.correlation_id,
                causality_chain=env.causality_chain,
                payload=durable_result.model_dump(mode="json"),
            )

        if has_explicit_workflow_request(req):
            try:
                workflow_result = await execute_chat_workflow(
                    bus=_bus_for_rpc(),
                    source=sref,
                    req=req,
                    correlation_id=str(env.correlation_id),
                    causality_chain=env.causality_chain,
                    trace=env.trace,
                    call_verb_runtime=call_verb_runtime,
                )
            except Exception as exc:
                workflow_request = (req.context.metadata or {}).get("workflow_request") if isinstance(req.context.metadata, dict) else {}
                workflow_id = workflow_request.get("workflow_id") if isinstance(workflow_request, dict) else None
                logger.exception("workflow_execution_failed corr=%s workflow_id=%s", str(env.correlation_id), workflow_id)
                workflow_result = CortexClientResult(
                    ok=False,
                    mode="brain",
                    verb=str(workflow_id or "workflow"),
                    status="fail",
                    final_text=f"Workflow '{workflow_id or 'unknown'}' failed and was not replaced with chat_general.",
                    memory_used=False,
                    recall_debug={},
                    steps=[],
                    error={"message": str(exc), "type": type(exc).__name__, "workflow_id": workflow_id},
                    correlation_id=str(env.correlation_id),
                    metadata={
                        "workflow_status": "failed",
                        "workflow_request": workflow_request if isinstance(workflow_request, dict) else {},
                        "workflow": {
                            "workflow_id": workflow_id,
                            "status": "failed",
                            "main_result": "Workflow execution failed before completion.",
                            "persisted": [],
                            "scheduled": [],
                            "executed": False,
                        },
                    },
                )
            return CortexOrchResult(
                source=sref,
                correlation_id=env.correlation_id,
                causality_chain=env.causality_chain,
                payload=workflow_result.model_dump(mode="json"),
            )

        if has_workflow_schedule_management_request(req):
            management_result = await execute_workflow_schedule_management(
                bus=_bus_for_rpc(),
                source=sref,
                req=req,
                correlation_id=str(env.correlation_id),
            )
            return CortexOrchResult(
                source=sref,
                correlation_id=env.correlation_id,
                causality_chain=env.causality_chain,
                payload=management_result.model_dump(mode="json"),
            )

        ok, bad_verb = _normalize_and_validate_verb(req)
        if not ok:
            failure = CortexClientResult(
                ok=False,
                mode=req.mode,
                verb=bad_verb or "unknown",
                status="fail",
                memory_used=False,
                recall_debug={},
                steps=[],
                error={"message": f"inactive_verb:{bad_verb}", "verb": bad_verb, "node": get_settings().node_name},
                correlation_id=str(env.correlation_id),
                final_text=f"Verb '{bad_verb}' is inactive on node {get_settings().node_name}.",
            )
            return CortexOrchResult(
                source=sref,
                correlation_id=env.correlation_id,
                causality_chain=env.causality_chain,
                payload=failure.model_dump(mode="json"),
            )

    except ValidationError as ve:
        trace_id = (env.trace or {}).get("trace_id") or str(env.correlation_id)
        logger.warning("Validation failed trace_id=%s error=%s", trace_id, ve)
        failure = CortexClientResult(
            ok=False,
            mode=raw_payload.get("mode") or "brain",
            verb=raw_payload.get("verb") or raw_payload.get("verb_name") or "unknown",
            status="fail",
            memory_used=False,
            recall_debug={},
            steps=[],
            error={"message": "validation_failed", "details": ve.errors()},
            correlation_id=str(env.correlation_id),
            final_text=None,
        )
        return CortexOrchResult(
            source=sref,
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload=failure.model_dump(mode="json"),
         )

    # Body economy Patch C3a, SHADOW: a tier 1/2 verb that is not on Juniper's turn bids before it is
    # dispatched (app/physiology_bid.py). The decision id lands on this dispatch's trace (log line
    # with corr); the dispatch below is unchanged whatever it says.
    shadow_decision = await physiology_shadow_bid(
        req, source_name=(env.source.name if env.source else None), correlation_id=str(env.correlation_id),
        enabled=bool(getattr(get_settings(), "physiology_shadow_bids_enabled", False)))

    # 3. Execution
    try:
        try:
            verb_result = await call_verb_runtime(
                _bus_for_rpc(),
                source=sref,
                client_request=req,
                correlation_id=str(env.correlation_id),
                causality_chain=env.causality_chain,
                trace=env.trace,
                timeout_sec=effective_verb_rpc_timeout_sec(req, default_timeout_sec=900.0),
                router_metadata=route_meta,
            )
        finally:
            _release_shadow_reservation(shadow_decision)

        result_payload = verb_result.output if isinstance(verb_result.output, dict) else {}
        orch_route_metadata = result_payload.get("_route_metadata")
        if not isinstance(orch_route_metadata, dict):
            orch_route_metadata = None
        if "result" in result_payload and isinstance(result_payload.get("result"), dict):
            result_payload = result_payload["result"]
        steps = [
            StepExecutionResult.model_validate(s) if not isinstance(s, StepExecutionResult) else s
            for s in (result_payload.get("steps") or [])
        ]

        error_payload = result_payload.get("error")
        if isinstance(error_payload, str):
            error_payload = {"message": error_payload}

        if not verb_result.ok:
            error_payload = error_payload or {"message": verb_result.error or "verb_failed"}

        # ENRICHMENT: Extract executed verbs from steps to populate metadata
        executed_verbs = []
        terminal_skip = {"planner_react", "council_checkpoint", "agent_chain", "introspect_spark"}
        for s in steps:
            if s.verb_name and s.verb_name not in terminal_skip:
                executed_verbs.append(s.verb_name)
        
        # Determine the "primary" verb (the most specific one executed)
        primary_verb = executed_verbs[-1] if executed_verbs else req.verb

        # Merge into metadata
        final_meta = result_payload.get("metadata") or result_payload.get("spark_meta") or {}
        if isinstance(final_meta, dict):
            final_meta["trace_verb"] = primary_verb
            final_meta["executed_verbs"] = executed_verbs
            if route_meta:
                final_meta["auto_route"] = route_meta
            if orch_route_metadata:
                final_meta["route_metadata"] = orch_route_metadata

        # Answer-depth: surface runtime_debug from the bound-capability/agent payload
        # (still keyed "ContextExecService" by cortex-exec even though orion-context-exec
        # itself was retired 2026-10-10) or legacy agent-chain payloads
        for s in steps:
            if not isinstance(s.result, dict):
                continue
            ac = s.result.get("ContextExecService") or s.result.get("AgentRuntime") or s.result.get("AgentChainService")
            if isinstance(ac, dict) and ac.get("runtime_debug"):
                rd = ac["runtime_debug"]
                if isinstance(final_meta, dict):
                    final_meta["answer_depth"] = {
                        "output_mode": rd.get("output_mode"),
                        "response_profile": rd.get("response_profile"),
                        "packs": rd.get("packs"),
                        "resolved_tool_ids": rd.get("resolved_tool_ids"),
                        "triage_blocked_post_step0": rd.get("triage_blocked_post_step0"),
                        "repeated_plan_action_escalation": rd.get("repeated_plan_action_escalation"),
                        "finalize_response_invoked": rd.get("finalize_response_invoked"),
                        "quality_evaluator_rewrite": rd.get("quality_evaluator_rewrite"),
                    }
                break

        agent_trace = build_agent_trace_summary(
            correlation_id=str(env.correlation_id),
            message_id=str(env.correlation_id),
            mode=req.mode,
            status=result_payload.get("status") or "fail",
            final_text=result_payload.get("final_text"),
            steps=steps,
            metadata=final_meta if isinstance(final_meta, dict) else {},
        )
        if isinstance(final_meta, dict) and agent_trace is not None:
            final_meta["agent_trace_available"] = True
        metacog_traces = result_payload.get("metacog_traces") or []
        reasoning_content = result_payload.get("reasoning_content")
        inline_think_content = result_payload.get("inline_think_content")
        thinking_source = result_payload.get("thinking_source")
        reasoning_trace = result_payload.get("reasoning_trace")
        reasoning_trace_content = reasoning_trace.get("content") if isinstance(reasoning_trace, dict) else None
        print(
            "===THINK_HOP=== hop=gateway_in "
            f"corr={env.correlation_id} "
            f"payload_keys={sorted(result_payload.keys()) if isinstance(result_payload, dict) else []} "
            f"reasoning_len={len(reasoning_content) if isinstance(reasoning_content, str) else 0} "
            f"inline_think_len={len(inline_think_content) if isinstance(inline_think_content, str) else 0} "
            f"thinking_source={thinking_source} "
            f"trace_len={len(reasoning_trace_content) if isinstance(reasoning_trace_content, str) else 0} "
            f"metacog_count={len(metacog_traces) if isinstance(metacog_traces, list) else 0} "
            f"preview={repr(str((reasoning_content if isinstance(reasoning_content, str) else None) or reasoning_trace_content or '')[:220])}",
            flush=True,
        )
        logger.info(
            "cortex_orch_metacog_forwarded corr=%s verb=%s traces=%s",
            env.correlation_id,
            req.verb,
            len(metacog_traces) if isinstance(metacog_traces, list) else 0,
        )

        client_result = CortexClientResult(
            ok=(result_payload.get("status") == "success" and verb_result.ok),
            mode=req.mode,
            verb=_safe_req_verb(req, raw_payload),
            status=result_payload.get("status") or "fail",
            final_text=result_payload.get("final_text"),
            reasoning_content=reasoning_content if isinstance(reasoning_content, str) else None,
            inline_think_content=inline_think_content if isinstance(inline_think_content, str) else None,
            thinking_source=thinking_source if isinstance(thinking_source, str) else "none",
            reasoning_trace=reasoning_trace if isinstance(reasoning_trace, dict) else None,
            memory_used=bool(result_payload.get("memory_used")),
            recall_debug=result_payload.get("recall_debug") or {},
            steps=steps,
            error=error_payload,
            correlation_id=str(env.correlation_id),
            agent_trace=agent_trace,
            metacog_traces=metacog_traces,
            metadata=final_meta,
        )
        client_payload = client_result.model_dump(mode="json")
        client_reasoning = client_payload.get("reasoning_content") if isinstance(client_payload, dict) else None
        client_trace = client_payload.get("reasoning_trace") if isinstance(client_payload, dict) else None
        client_trace_content = client_trace.get("content") if isinstance(client_trace, dict) else None
        print(
            "===THINK_HOP=== hop=gateway_out "
            f"corr={env.correlation_id} "
            f"payload_keys={sorted(client_payload.keys()) if isinstance(client_payload, dict) else []} "
            f"reasoning_len={len(client_reasoning) if isinstance(client_reasoning, str) else 0} "
            f"trace_len={len(client_trace_content) if isinstance(client_trace_content, str) else 0} "
            f"metacog_count={len(client_payload.get('metacog_traces')) if isinstance(client_payload.get('metacog_traces'), list) else 0} "
            f"preview={repr(str((client_reasoning if isinstance(client_reasoning, str) else None) or client_trace_content or '')[:220])}",
            flush=True,
        )

        return CortexOrchResult(
            source=sref,
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload=client_payload,
        )

    except TimeoutError as e:
        fallback_verb = _safe_req_verb(locals().get("req", None), locals().get("raw_payload", None))
        logger.error("orch_timeout_terminalized corr=%s verb=%s error=%s", str(env.correlation_id), fallback_verb, str(e))
        if fallback_verb == "unknown":
            logger.info("orch_timeout_verb_fallback_applied corr=%s", str(env.correlation_id))
        payload = CortexClientResult(
            ok=False,
            mode=getattr(locals().get("req", None), "mode", "brain"),
            verb=fallback_verb,
            status="fail",
            final_text=None,
            memory_used=False,
            recall_debug={},
            steps=[],
            error={"message": str(e), "type": type(e).__name__, "category": "timeout", "terminalized": True},
            correlation_id=str(env.correlation_id),
            metadata={"timeout": True, "orch_timeout_terminalized": True},
        ).model_dump(mode="json")
        logger.info("orch_timeout_error_payload_emitted corr=%s verb=%s", str(env.correlation_id), fallback_verb)
        return CortexOrchResult(
            source=sref,
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload=payload,
        )

    except Exception as e:
        logger.exception(f"Execution failed for verb {_safe_req_verb(locals().get('req', None), locals().get('raw_payload', None))}")
        return CortexOrchResult(
            source=sref,
            correlation_id=env.correlation_id,
            causality_chain=env.causality_chain,
            payload=CortexClientResult(
                ok=False,
                mode=getattr(req, "mode", "brain"),
                verb=_safe_req_verb(locals().get("req", None), locals().get("raw_payload", None)),
                status="fail",
                final_text=None,
                memory_used=False,
                recall_debug={},
                steps=[],
                error={"message": str(e), "type": type(e).__name__},
                correlation_id=str(env.correlation_id),
            ).model_dump(mode="json"),
        )

svc = Rabbit(
    _cfg(),
    request_channel=get_settings().channel_cortex_request,
    handler=handle,
    concurrent_handlers=True,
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


equilibrium_hunter: Hunter
dream_hunter: Hunter


async def _handle_dream_envelope(env: BaseEnvelope) -> None:
    if env.kind != "dream.trigger":
        return
    trace_id = (env.trace or {}).get("trace_id") or str(env.correlation_id)
    logger.info("Dream trigger intake kind=%s trace_id=%s", env.kind, trace_id)
    await dispatch_dream_trigger(dream_hunter.bus, source=_source(), env=env)


async def _handle_equilibrium_envelope(env: BaseEnvelope) -> None:
    """
    Routes events from Equilibrium.
    Now only handles Triggers (for Collapse Mirror).
    Ticks are ignored here (logged directly by SQL Writer).
    """
    if env.kind == "orion.metacog.trigger.v1":
        trace_id = (env.trace or {}).get("trace_id") or str(env.correlation_id)
        logger.info("Metacog trigger intake kind=%s trace_id=%s", env.kind, trace_id)
        await dispatch_metacog_trigger(
            equilibrium_hunter.bus,
            source=_source(),
            env=env,
        )
        return

    # Pass on any legacy kinds or ticks
    pass

equilibrium_hunter = Hunter(
    _cfg(),
    handler=_handle_equilibrium_envelope,
    patterns=[
        get_settings().channel_metacog_trigger,
    ],
)

dream_hunter = Hunter(
    _cfg(),
    handler=_handle_dream_envelope,
    patterns=[get_settings().channel_dream_trigger],
)

memory_cards_hunter = Hunter(
    _cfg(),
    handler=handle_memory_history_turn,
    patterns=["orion:chat:history:turn"],
)


async def main() -> None:
    global _rpc_bus
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    logger.info(
        "Starting Cortex Orch Service (Typed Client Version) "
        f"intake={s.channel_cortex_request} "
        f"exec_legacy_channel={s.channel_exec_request} "
        f"exec_lane_routing_enabled={s.exec_lane_routing_enabled} "
        f"exec_lanes_chat={s.channel_exec_request_chat} spark={s.channel_exec_request_spark} bg={s.channel_exec_request_background} "
        f"bus={s.orion_bus_url}"
    )
    logger.info("orch_runtime_identity %s", json.dumps(_runtime_identity(), sort_keys=True))
    if s.exec_lane_routing_enabled:
        logger.warning(
            "exec_lane_routing_enabled=true: run one cortex-exec consumer per lane (chat, spark, background) "
            "subscribed to the lane exec channels; a missing subscriber causes PlanExecution RPC timeouts."
        )
    # Advertise that this process reads the assertion-core graph shapes, so the referent/
    # assertion projectors' readiness gate can open. Background thread; never blocks or raises.
    from orion.substrate.reader_capability import advertise_at_startup

    advertise_at_startup()
    await svc.bus.connect()
    from .health_http import create_health_app, start_health_server

    health_app = create_health_app(
        redis_getter=lambda: getattr(svc.bus, "redis", None),
        intake_channel=s.channel_cortex_request,
        service_name=s.service_name,
        service_version=s.service_version,
    )
    health_task = await start_health_server(
        app=health_app,
        host=s.api_host,
        port=int(s.api_port),
    )
    from orion.core.bus.rpc_fork import fork_rpc_client

    _rpc_bus = await fork_rpc_client(svc.bus)
    logger.info("orch_rpc_bus_fork_ready")
    if s.rpc_health_publish_enabled:
        global _rpc_health_task
        _rpc_health_task = asyncio.create_task(
            rpc_health_publish_loop(
                bus_getter=_bus_for_rpc,
                service=s.service_name,
                node=s.node_name,
                # Single-instance service: "main" maps to the unsuffixed organ_id
                # (rpc_health_cortex_orch) in orion/signals/adapters/rpc_health.py.
                instance="main",
                source=_source(),
                interval_sec=s.rpc_health_publish_interval_sec,
                stop_event=_rpc_health_stop,
                include_channel_latency=s.rpc_health_channel_latency_enabled,
                # Metacog dispatch (orchestrator.dispatch_metacog_trigger) runs its
                # rpc_request on the equilibrium Hunter's own bus, not _rpc_bus. Fold its
                # per-hop stats (keyed "<channel>#log_orion_metacognition") into the
                # snapshot WITHOUT touching the pooled fields, so metacog's own load stays
                # visible per-hop but never shifts the pooled p95 the current transport
                # gate reads.
                # svc.bus too: _bus_for_rpc() falls back to it whenever _rpc_bus is None.
                # The fork is created before this loop starts (and the loop's initial
                # drain discards svc.bus's pre-start window), so today this only covers
                # a hop recorded on svc.bus after _close_rpc_bus() -- a defensive drain
                # so any future fallback use is published rather than silently kept.
                # dream_hunter.bus is not listed: dispatch_dream_trigger only publishes.
                hop_only_bus_getters=[lambda: equilibrium_hunter.bus, lambda: svc.bus],
            ),
            name="rpc-health-publish",
        )
        logger.info(
            "rpc_health_publish_started interval=%ss channel=orion:rpc_health:snapshot channel_latency=%s",
            s.rpc_health_publish_interval_sec,
            s.rpc_health_channel_latency_enabled,
        )
    try:
        await asyncio.gather(
            svc.start(),
            equilibrium_hunter.start(),
            dream_hunter.start(),
            memory_cards_hunter.start(),
            health_task,
        )
    finally:
        await _stop_rpc_health_publish()
        await _close_rpc_bus()


if __name__ == "__main__":
    asyncio.run(main())
