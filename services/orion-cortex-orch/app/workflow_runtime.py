from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Literal, Tuple
from uuid import NAMESPACE_URL, uuid4, uuid5

from orion.cognition.workflows import get_workflow_definition, workflow_registry_payload
from orion.cognition.chat_history_compactor.constants import COMPACTOR_MAX_TURNS
from orion.cognition.chat_history_compactor.digest import (
    build_chat_history_compactor_digest_inputs,
    build_quiet_day_chat_digest,
    stable_chat_compactor_journal_entry_id,
)
from orion.cognition.chat_history_compactor.window import (
    ResolvedChatCompactorWindow,
    exclude_workflow_notification_turns,
    resolve_chat_compactor_window,
)
from orion.cognition.compactor.constants import (
    COMPACTOR_MAX_RUN_GENERATIONS,
    COMPACTOR_RUN_DEADLINE_AFTER_WINDOW_SEC,
    DIGEST_LLM_ROUTE,
    DIGEST_ORCH_RPC_TIMEOUT_SEC,
)
from orion.cognition.github_compactor.constants import (
    DEFAULT_LOOKBACK_DAYS,
    GITHUB_FETCH_ORCH_RPC_TIMEOUT_SEC,
)
from orion.cognition.github_compactor.digest import (
    build_github_compactor_digest_inputs,
    filter_items_to_window,
    build_quiet_day_digest,
    stable_github_compactor_journal_entry_id,
)
from orion.gpu_pool.shed import HOST_RESTING, shed_reason_from_error
from orion.schemas.compactor_digest_run import (
    COMPACTOR_DIGEST_WORKFLOW,
    DURABLE_DIGEST_KEY,
    CompactorDigestResultV1,
    CompactorDigestRunBriefV1,
)
from orion.schemas.curiosity_self_inquiry_request import (
    SELF_INQUIRY_REQUEST_CHANNEL,
    SELF_INQUIRY_REQUEST_KIND,
    CuriositySelfInquiryRequestV1,
)
from orion.schemas.pr_review_claim_request import (
    PR_REVIEW_CLAIM_REQUEST_CHANNEL,
    PR_REVIEW_CLAIM_REQUEST_KIND,
    PrReviewClaimRequestV1,
)
from orion.cognition.workflows.registry import parse_pr_review_ask
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.cognition.github_compactor.window import resolve_github_compactor_window
from orion.schemas.actions.chat_history_compactor import ChatHistoryCompactorDigestV1
from orion.schemas.actions.github_compactor import GithubCompactorDigestV1
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.rpc_degraded import begin_collecting, end_collecting
from orion.core.verbs import VerbResultV1
from orion.journaler.schemas import JournalEntryDraftV1, JournalEntryWriteV1
from orion.discussion_window.timeframe import parse_journal_discussion_lookback_seconds
from orion.journaler.workflow_journal_delegate import workflow_journal_write_delegated_to_exec
from orion.journaler.worker import (
    JOURNAL_WRITE_KIND,
    build_compose_request,
    build_discussion_window_journal_trigger,
    build_manual_trigger,
    build_write_payload,
    coerce_journal_title,
    draft_from_cortex_result,
    stable_journal_entry_id_for_workflow_compose,
)
from orion.schemas.discussion_window import DiscussionWindowRequestV1, DiscussionWindowResultV1
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest, CortexClientResult, RecallDirective
from orion.schemas.telemetry.spark import SparkStateSnapshotV1
from orion.spark.concept_induction.profile_repository import build_concept_profile_repository
from orion.spark.concept_induction.settings import DEFAULT_CONCEPT_STORE_PATH
from .chat_history_compactor_memory import persist_chat_history_compactor_memory_card
from .concept_profile_config import build_orch_concept_profile_settings
from .durable_runs import DURABLE_RUN_METADATA_KEY, dispatch_durable_run
from .github_compactor_memory import persist_github_compactor_memory_card
from .settings import get_settings
from orion.notify.client import NotifyClient
from orion.schemas.notify import NotificationRequest
from orion.schemas.workflow_execution import WorkflowDispatchRequestV1, WorkflowExecutionPolicyV1
from orion.schemas.workflow_execution import WorkflowScheduleManageRequestV1, WorkflowScheduleManageResponseV1

logger = logging.getLogger("orion.cortex.orch.workflow_runtime")
JOURNAL_WRITE_CHANNEL = "orion:journal:write"
ACTIONS_WORKFLOW_TRIGGER_CHANNEL = "orion:actions:trigger:workflow.v1"
ACTIONS_WORKFLOW_MANAGE_CHANNEL = "orion:actions:manage:workflow.v1"
ConceptProfileBackendKind = Literal["local", "graph", "shadow", "substrate"]
CutoverFallbackPolicyKind = Literal["fail_open_local", "fail_closed"]


class WorkflowExecutionError(RuntimeError):
    pass


async def _publish_journal_entry_write_or_fail(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    workflow_id: str,
    write: JournalEntryWriteV1,
) -> None:
    """
    Emit journal.entry.write.v1 on orion:journal:write.

    OrionBusAsync.publish is a silent no-op when the bus is disabled; sql-writer only
    persists what it receives on this channel, so we fail the workflow if we cannot emit.
    """
    if not getattr(bus, "enabled", True):
        logger.error(
            "journal_write_skipped_bus_disabled corr=%s workflow_id=%s entry_id=%s",
            correlation_id,
            workflow_id,
            write.entry_id,
        )
        raise WorkflowExecutionError("journal_write_bus_disabled")
    payload_dict = write.model_dump(mode="json")
    try:
        JournalEntryWriteV1.model_validate(payload_dict)
    except Exception as exc:
        logger.exception(
            "journal_write_payload_invalid corr=%s workflow_id=%s entry_id=%s",
            correlation_id,
            workflow_id,
            write.entry_id,
        )
        raise WorkflowExecutionError(f"journal_write_invalid_payload:{exc}") from exc
    envelope = BaseEnvelope(
        kind=JOURNAL_WRITE_KIND,
        source=source,
        correlation_id=correlation_id,
        causality_chain=list(causality_chain or []),
        trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
        payload=payload_dict,
    )
    try:
        await bus.publish(JOURNAL_WRITE_CHANNEL, envelope)
    except ValueError as exc:
        logger.exception(
            "journal_write_catalog_rejected corr=%s workflow_id=%s channel=%s entry_id=%s err=%s",
            correlation_id,
            workflow_id,
            JOURNAL_WRITE_CHANNEL,
            write.entry_id,
            exc,
        )
        raise WorkflowExecutionError(f"journal_write_bus_catalog_rejected:{exc}") from exc
    except Exception as exc:
        logger.exception(
            "journal_write_publish_failed corr=%s workflow_id=%s channel=%s entry_id=%s",
            correlation_id,
            workflow_id,
            JOURNAL_WRITE_CHANNEL,
            write.entry_id,
        )
        raise WorkflowExecutionError(f"journal_write_publish_failed:{exc}") from exc
    logger.info(
        "journal_write_published corr=%s workflow_id=%s channel=%s entry_id=%s",
        correlation_id,
        workflow_id,
        JOURNAL_WRITE_CHANNEL,
        write.entry_id,
    )


def has_explicit_workflow_request(req: CortexClientRequest) -> bool:
    metadata = req.context.metadata if isinstance(req.context.metadata, dict) else {}
    workflow_request = metadata.get("workflow_request")
    return isinstance(workflow_request, dict) and bool(workflow_request.get("workflow_id"))


def has_workflow_schedule_management_request(req: CortexClientRequest) -> bool:
    metadata = req.context.metadata if isinstance(req.context.metadata, dict) else {}
    manage = metadata.get("workflow_schedule_management")
    return isinstance(manage, dict) and bool(manage.get("operation"))


def _workflow_schedule_management_request(req: CortexClientRequest) -> Dict[str, Any]:
    metadata = req.context.metadata if isinstance(req.context.metadata, dict) else {}
    manage = metadata.get("workflow_schedule_management")
    return dict(manage) if isinstance(manage, dict) else {}


def _workflow_request(req: CortexClientRequest) -> Dict[str, Any]:
    metadata = req.context.metadata if isinstance(req.context.metadata, dict) else {}
    workflow_request = metadata.get("workflow_request")
    return dict(workflow_request) if isinstance(workflow_request, dict) else {}


def _execution_policy(req: CortexClientRequest, workflow_id: str) -> WorkflowExecutionPolicyV1:
    request = _workflow_request(req)
    raw = request.get("execution_policy")
    if isinstance(raw, dict):
        try:
            return WorkflowExecutionPolicyV1.model_validate(raw)
        except Exception:
            pass
    return WorkflowExecutionPolicyV1(
        workflow_id=workflow_id,
        invocation_mode="immediate",
        notify_on="none",
        recipient_group="juniper_primary",
        session_id=req.context.session_id,
        origin_user_id=req.context.user_id,
        requested_from_chat=True,
    )


def _workflow_metadata_base(*, request: Dict[str, Any], status: str) -> Dict[str, Any]:
    return {
        "workflow_request": request,
        "workflow_status": status,
        "available_workflows": workflow_registry_payload(user_invocable_only=True),
    }


def _extract_result_payload(verb_result: VerbResultV1) -> Dict[str, Any]:
    payload = verb_result.output if isinstance(verb_result.output, dict) else {}
    if isinstance(payload.get("result"), dict):
        return dict(payload.get("result") or {})
    return dict(payload)


def _parse_json_text(text: str | None) -> Dict[str, Any] | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        parsed = json.loads(text)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _ensure_trace(trace: dict | None, *, correlation_id: str, workflow_id: str) -> dict[str, Any]:
    base = dict(trace or {})
    base.setdefault("trace_id", correlation_id)
    base.setdefault("workflow_id", workflow_id)
    return base


def _workflow_sub_correlation_id(parent_correlation_id: str, step_key: str) -> str:
    """Stable UUID for workflow sub-steps (BaseEnvelope requires UUID correlation_id)."""
    return str(uuid5(NAMESPACE_URL, f"orion:workflow:{parent_correlation_id}:{step_key}"))


def _resolve_personality_file(metadata: Dict[str, Any] | None) -> str | None:
    metadata = metadata if isinstance(metadata, dict) else {}
    direct = metadata.get("personality_file")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    plan_metadata = metadata.get("plan_metadata")
    if isinstance(plan_metadata, dict):
        nested = plan_metadata.get("personality_file")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


def _workflow_execution_envelope(
    *,
    req: CortexClientRequest,
    correlation_id: str,
    workflow_id: str,
    workflow_subverb: str | None,
) -> Dict[str, Any]:
    metadata = req.context.metadata if isinstance(req.context.metadata, dict) else {}
    workflow_request = _workflow_request(req)
    personality_file = _resolve_personality_file(metadata)
    return {
        "correlation_id": correlation_id,
        "trace_id": req.context.trace_id or correlation_id,
        "session_id": req.context.session_id,
        "user_id": req.context.user_id,
        "workflow_id": workflow_id,
        "workflow_execution": {
            "workflow_id": workflow_id,
            "workflow_subverb": workflow_subverb,
            "resolver": workflow_request.get("resolver"),
            "matched_alias": workflow_request.get("matched_alias"),
        },
        "personality_file": personality_file,
    }


def _log_primary_metadata_status(
    *,
    correlation_id: str,
    workflow_id: str,
    verb: str,
    metadata: Dict[str, Any] | None,
) -> None:
    metadata = metadata if isinstance(metadata, dict) else {}
    workflow_execution = metadata.get("workflow_execution")
    personality_file = _resolve_personality_file(metadata)
    missing = [
        field
        for field in ("trace_id", "session_id", "user_id")
        if not metadata.get(field)
    ]
    if not isinstance(workflow_execution, dict):
        missing.append("workflow_execution")
    fallback_reason = "none"
    if not personality_file:
        fallback_reason = "missing_personality_file"
        missing.append("personality_file")
    logger.info(
        "workflow_primary_metadata_status %s",
        json.dumps(
            {
                "correlation_id": correlation_id,
                "workflow_id": workflow_id,
                "verb": verb,
                "personality_file_present": bool(personality_file),
                "workflow_metadata_present": isinstance(workflow_execution, dict),
                "missing_fields": missing,
                "fallback_reason": fallback_reason,
            },
            sort_keys=True,
            default=str,
        ),
    )


def _shape_workflow_result_summary(*, workflow_meta: Dict[str, Any], result: CortexClientResult) -> Dict[str, Any]:
    persisted = workflow_meta.get("persisted") if isinstance(workflow_meta, dict) else []
    result_shape = "structured" if isinstance(workflow_meta.get("skill_result"), dict) else "summary"
    low_value = False
    reason = None
    return {
        "executed": bool(workflow_meta.get("executed", result.ok)),
        "persisted": bool(persisted),
        "result_shape": result_shape,
        "empty_or_low_value": low_value,
        "reason": reason,
    }


def _workflow_summary_text(*, title: str, status: str, main_result: str, persisted: Iterable[str] | None = None, scheduled: Iterable[str] | None = None) -> str:
    persisted_items = [item for item in (persisted or []) if item]
    scheduled_items = [item for item in (scheduled or []) if item]
    lines = [
        f"Workflow: {title}",
        f"Status: {status}",
        f"Result: {main_result}",
        f"Persisted: {', '.join(persisted_items) if persisted_items else 'none'}",
        f"Scheduled: {', '.join(scheduled_items) if scheduled_items else 'none'}",
    ]
    return "\n".join(lines)


def _should_notify(*, notify_on: str, ok: bool) -> bool:
    normalized = str(notify_on or "none").lower()
    if normalized == "none":
        return False
    if normalized == "completion":
        return True
    if normalized == "success":
        return bool(ok)
    if normalized == "failure":
        return not bool(ok)
    return False


async def _emit_workflow_notify(
    *,
    source: ServiceRef,
    req: CortexClientRequest,
    workflow_id: str,
    workflow_name: str,
    correlation_id: str,
    ok: bool,
    final_text: str,
    notify_on: str,
    recipient_group: str,
    execution_source: str,
    error: str = "",
) -> None:
    """Notify on workflow completion via orion-notify's HTTP /notify endpoint.

    NOT a bus publish: orion:notify:persistence:request is orion-notify's OWN output
    channel (producer_services=["orion-notify"], schema_id=NotificationRecord, which
    requires a `status` field NotificationRequest doesn't have) -- publishing a raw
    NotificationRequest directly onto it, as this function used to, fails bus-side
    payload validation on every call. Confirmed live 2026-07-30: this took down
    github_compactor_pass and chat_history_compactor_pass's reported health for 2 days
    straight, even though the actual compactor work (this call happens *after* it, per
    the two call sites below) completed successfully every time -- only the trailing
    notify step threw, and the exception wasn't caught anywhere between here and the
    scheduler, so a fully successful run was reported as a failed workflow.

    Fails open by design, same as NotifyClient.send() itself: notification delivery is
    not the workflow's core function and must never flip an already-completed result to
    reported-failure. A logged warning is the ceiling for any failure here, not a raise.
    """
    if not _should_notify(notify_on=notify_on, ok=ok):
        return
    status = "completed" if ok else "failed"
    if not ok and shed_reason_from_error(error or final_text) == HOST_RESTING:
        # The pool refused its model call because the host is powered down on purpose: it did not run, it did not break.
        # Any other failure stays a failure, also during a rest.
        status = "resting"
    event_kind = f"orion.workflow.{status}"
    outcome = "did not run: Orion is resting" if status == "resting" else status
    title = f"Workflow {workflow_name} {outcome}"
    body = f"{workflow_name} {outcome}.\n\n{final_text}".strip()
    preview = body[:280]
    try:
        notification = NotificationRequest(
            source_service=source.name or "orion-cortex-orch",
            event_kind=event_kind,
            severity="warning" if status == "failed" else "info",
            title=title,
            body_text=body,
            body_md=final_text,
            recipient_group=recipient_group or "juniper_primary",
            session_id=req.context.session_id or "workflow",
            correlation_id=correlation_id,
            dedupe_key=f"workflow:{workflow_id}:{status}:{correlation_id}",
            dedupe_window_seconds=86400,
            tags=["workflow", workflow_id, status],
            context={
                "workflow_id": workflow_id,
                "workflow_name": workflow_name,
                "status": status,
                "execution_source": execution_source,
                "notify_on": notify_on,
                "preview_text": preview,
            },
        )
        notify_settings = get_settings()
        client = NotifyClient(base_url=notify_settings.notify_url, api_token=notify_settings.notify_api_token or None)
        accepted = await asyncio.to_thread(client.send, notification)
        if not accepted.ok:
            logger.warning(
                "workflow_notify_failed workflow_id=%s correlation_id=%s detail=%s",
                workflow_id,
                correlation_id,
                accepted.detail,
            )
    except Exception:
        logger.warning(
            "workflow_notify_failed workflow_id=%s correlation_id=%s",
            workflow_id,
            correlation_id,
            exc_info=True,
        )


async def _schedule_workflow_dispatch(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    req: CortexClientRequest,
    correlation_id: str,
    workflow_request: Dict[str, Any],
    policy: WorkflowExecutionPolicyV1,
) -> CortexClientResult:
    request_id = str(uuid4())
    dispatch = WorkflowDispatchRequestV1(
        request_id=request_id,
        workflow_id=policy.workflow_id,
        workflow_request=workflow_request,
        execution_policy=policy,
        correlation_id=correlation_id,
        source_service=source.name or "orion-cortex-orch",
        source_kind="chat_schedule_request",
    )
    env = BaseEnvelope(
        kind="orion.actions.trigger.workflow.v1",
        source=source,
        correlation_id=correlation_id,
        payload=dispatch.model_dump(mode="json"),
    )
    await bus.publish(ACTIONS_WORKFLOW_TRIGGER_CHANNEL, env)
    schedule = policy.schedule
    schedule_label = schedule.label if schedule else "scheduled"
    scheduled_for = schedule.run_at_utc.isoformat() if schedule and schedule.run_at_utc else schedule_label
    notify_text = f"notify_on={policy.notify_on}" if policy.notify_on != "none" else "notify_on=none"
    summary = f"Workflow request accepted: {policy.workflow_id} ({schedule_label}). {notify_text}."
    metadata = _workflow_metadata_base(request=workflow_request, status="scheduled")
    metadata["workflow"] = {
        "workflow_id": policy.workflow_id,
        "display_name": get_workflow_definition(policy.workflow_id).display_name if get_workflow_definition(policy.workflow_id) else policy.workflow_id,
        "status": "scheduled",
        "subverb": None,
        "persisted": [],
        "scheduled": [f"{request_id}:{scheduled_for}"],
        "main_result": summary,
        "execution_policy": policy.model_dump(mode="json"),
        "dispatch_request_id": request_id,
        "scheduled_at": datetime.now(timezone.utc).isoformat(),
    }
    return CortexClientResult(
        ok=True,
        mode="brain",
        verb=policy.workflow_id,
        status="success",
        final_text=_workflow_summary_text(
            title=metadata["workflow"]["display_name"],
            status="scheduled",
            main_result=summary,
            scheduled=metadata["workflow"]["scheduled"],
        ),
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None,
        correlation_id=correlation_id,
        metadata=metadata,
    )


async def execute_workflow_schedule_management(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    req: CortexClientRequest,
    correlation_id: str,
) -> CortexClientResult:
    raw = _workflow_schedule_management_request(req)
    request = WorkflowScheduleManageRequestV1.model_validate(raw)
    reply_channel = f"orion:actions:manage:result:{correlation_id}"
    env = BaseEnvelope(
        kind="orion.actions.manage.workflow.v1",
        source=source,
        correlation_id=correlation_id,
        payload=request.model_dump(mode="json"),
        reply_to=reply_channel,
    )
    msg = await bus.rpc_request(
        ACTIONS_WORKFLOW_MANAGE_CHANNEL,
        env,
        reply_channel=reply_channel,
        timeout_sec=20.0,
    )
    decoded = bus.codec.decode(msg.get("data"))
    if not decoded.ok or decoded.envelope is None:
        raise WorkflowExecutionError(f"workflow_manage_decode_failed:{decoded.error}")
    payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
    response = WorkflowScheduleManageResponseV1.model_validate(payload)

    lines: list[str] = [f"Workflow schedule {response.operation}: {'ok' if response.ok else 'failed'}", response.message]
    if response.error_code:
        lines.append(f"error_code={response.error_code}")
    if response.schedule is not None:
        lines.append(
            f"schedule_id={response.schedule.schedule_id} workflow={response.schedule.workflow_id} state={response.schedule.state} next_run={response.schedule.next_run_at}"
        )
    if response.schedules:
        lines.append("Schedules:")
        for item in response.schedules[:10]:
            cadence = item.execution_policy.schedule.label if item.execution_policy.schedule and item.execution_policy.schedule.label else (
                item.execution_policy.schedule.cadence if item.execution_policy.schedule else "one-shot"
            )
            short_id = item.schedule_id[-8:] if len(item.schedule_id) > 8 else item.schedule_id
            lines.append(
                f"- {item.workflow_display_name or item.workflow_id} | {item.state} | next={item.next_run_at} | cadence={cadence} | notify={item.notify_on} | id={short_id}"
            )
    if response.ambiguous:
        lines.append("Multiple matching schedules found. Please specify schedule_id.")
    final_text = "\n".join(lines)
    metadata = _workflow_metadata_base(request=raw, status="completed" if response.ok else "failed")
    metadata["workflow_schedule_management"] = response.model_dump(mode="json")
    return CortexClientResult(
        ok=response.ok,
        mode="brain",
        verb="workflow.schedule.management",
        status="success" if response.ok else "fail",
        final_text=final_text,
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None if response.ok else {"message": response.message, "code": response.error_code, "details": response.error_details},
        correlation_id=correlation_id,
        metadata=metadata,
    )


async def _run_workflow_subverb(
    call_verb_runtime,
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    base_request: CortexClientRequest,
    workflow_id: str,
    verb: str,
    packs: list[str] | None = None,
    options_patch: dict[str, Any] | None = None,
) -> Tuple[VerbResultV1, Dict[str, Any]]:
    subrequest = base_request.model_copy(deep=True)
    subrequest.mode = "brain"
    subrequest.route_intent = "none"
    subrequest.verb = verb
    subrequest.packs = list(packs if packs is not None else (base_request.packs or []))
    subrequest.options = dict(subrequest.options or {})
    subrequest.options.update(options_patch or {})
    subrequest.context.metadata = dict(subrequest.context.metadata or {})
    subrequest.context.metadata.setdefault("workflow_request", _workflow_request(base_request))
    subrequest.context.metadata["workflow_subverb"] = verb
    subrequest.context.metadata["workflow_id"] = workflow_id
    subrequest.context.metadata.update(
        _workflow_execution_envelope(
            req=base_request,
            correlation_id=correlation_id,
            workflow_id=workflow_id,
            workflow_subverb=verb,
        )
    )
    _log_primary_metadata_status(
        correlation_id=correlation_id,
        workflow_id=workflow_id,
        verb=verb,
        metadata=subrequest.context.metadata,
    )
    # A workflow sub-verb is one part of the workflow's answer (some are side
    # fetches): its degradation is counted on its own verb hop, but not relayed as
    # the whole workflow reply's (orion/core/bus/rpc_degraded.py). A nested
    # collector catches call_verb_runtime's relay and drops it.
    token = begin_collecting()
    try:
        result = await call_verb_runtime(
            bus,
            source=source,
            client_request=subrequest,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
            timeout_sec=float((subrequest.options or {}).get("timeout_sec", 900.0)),
        )
    finally:
        end_collecting(token)
    return result, _extract_result_payload(result)


async def _execute_dream_cycle(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    call_verb_runtime,
) -> CortexClientResult:
    workflow_id = "dream_cycle"
    verb_result, payload = await _run_workflow_subverb(
        call_verb_runtime,
        bus=bus,
        source=source,
        correlation_id=correlation_id,
        causality_chain=causality_chain,
        trace=trace,
        base_request=req,
        workflow_id=workflow_id,
        verb="dream_cycle",
        packs=list(req.packs or ["emergent_pack"]),
        options_patch={"workflow_execution": True},
    )
    final_text = payload.get("final_text") or "Dream cycle completed through the existing dream verb."
    payload_metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    dream_publish_attempted = bool(payload_metadata.get("dream_result_publish_attempted"))
    dream_publish_error = str(payload_metadata.get("dream_result_publish_error") or "").strip() or None
    dream_persisted = bool(payload_metadata.get("dream_result_published") or payload_metadata.get("dream_persisted"))
    persisted = ["dream.result.v1"] if dream_persisted else []
    if not dream_persisted:
        if dream_publish_attempted and dream_publish_error:
            final_text = f"{final_text} Dream persistence failed during publish: {dream_publish_error}"
        elif dream_publish_attempted:
            final_text = f"{final_text} Dream persistence publish was attempted but not confirmed by execution metadata."
        else:
            final_text = f"{final_text} Dream persistence was not confirmed by the execution payload."
    metadata = _workflow_metadata_base(request=_workflow_request(req), status="completed")
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "Dream Cycle",
        "status": "completed" if verb_result.ok else "failed",
        "executed": True,
        "subverb": "dream_cycle",
        "persisted": persisted,
        "scheduled": [],
        "main_result": final_text,
        "dream_persistence_confirmed": dream_persisted,
        "dream_result_publish_attempted": dream_publish_attempted,
        "dream_result_publish_error": dream_publish_error,
    }
    return CortexClientResult(
        ok=verb_result.ok,
        mode="brain",
        verb=workflow_id,
        status="success" if verb_result.ok else "fail",
        final_text=_workflow_summary_text(
            title="Dream Cycle",
            status="completed" if verb_result.ok else "failed",
            main_result=final_text,
            persisted=persisted,
        ),
        memory_used=bool(payload.get("memory_used")),
        recall_debug=payload.get("recall_debug") or {},
        steps=payload.get("steps") or [],
        error=None if verb_result.ok else {"message": verb_result.error or "workflow_failed"},
        correlation_id=correlation_id,
        metadata=metadata,
    )


async def _execute_journal_pass(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    call_verb_runtime,
) -> CortexClientResult:
    workflow_id = "journal_pass"
    trigger = build_manual_trigger(
        summary=req.context.raw_user_text or req.context.user_message or "Journal pass requested",
        prompt_seed=req.context.raw_user_text or req.context.user_message,
        source_ref=correlation_id,
    )
    compose_req = build_compose_request(
        trigger,
        session_id=req.context.session_id or "workflow-journal-session",
        trace_id=req.context.trace_id or correlation_id,
        user_id=req.context.user_id,
        options={"workflow_execution": True, "workflow_id": workflow_id},
    )
    compose_req.context.metadata = {**dict(req.context.metadata or {}), **dict(compose_req.context.metadata or {})}
    compose_req.context.metadata.update(
        _workflow_execution_envelope(
            req=req,
            correlation_id=correlation_id,
            workflow_id=workflow_id,
            workflow_subverb="journal.compose",
        )
    )
    compose_req.context.metadata["workflow_subverb"] = "journal.compose"
    compose_req.context.metadata["workflow_id"] = workflow_id
    _log_primary_metadata_status(
        correlation_id=correlation_id,
        workflow_id=workflow_id,
        verb="journal.compose",
        metadata=compose_req.context.metadata,
    )
    verb_result = await call_verb_runtime(
        bus,
        source=source,
        client_request=compose_req,
        correlation_id=correlation_id,
        causality_chain=causality_chain,
        trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
        timeout_sec=float((compose_req.options or {}).get("timeout_sec", 900.0)),
    )
    compose_payload = _extract_result_payload(verb_result)
    draft = draft_from_cortex_result(compose_payload)
    title = coerce_journal_title(raw_title=draft.title, fallback_summary=trigger.summary, correlation_id=correlation_id)
    body = str(draft.body or "").strip()
    if not body:
        raise WorkflowExecutionError("journal_pass_empty_body")
    draft = draft.model_copy(update={"title": title, "body": body}, deep=True)
    entry_id = stable_journal_entry_id_for_workflow_compose(
        correlation_id=correlation_id, workflow_id=workflow_id, draft=draft, trigger=trigger
    )
    write = build_write_payload(
        draft,
        trigger=trigger,
        correlation_id=correlation_id,
        author=req.context.user_id or "orion",
        entry_id=entry_id,
    )
    if not workflow_journal_write_delegated_to_exec(compose_req.context.metadata):
        await _publish_journal_entry_write_or_fail(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=trace,
            workflow_id=workflow_id,
            write=write,
        )
    metadata = _workflow_metadata_base(request=_workflow_request(req), status="completed")
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "Journal Pass",
        "status": "completed",
        "executed": True,
        "subverb": "journal.compose",
        "persisted": [f"journal.entry.write.v1:{write.entry_id}"],
        "scheduled": [],
        "main_result": draft.title,
        "journal_entry": write.model_dump(mode="json"),
        "draft": draft.model_dump(mode="json"),
    }
    return CortexClientResult(
        ok=True,
        mode="brain",
        verb=workflow_id,
        status="success",
        final_text=_workflow_summary_text(
            title="Journal Pass",
            status="completed",
            main_result=f"Drafted '{draft.title}' and sent it through the append-only journal write path.",
            persisted=metadata["workflow"]["persisted"],
        ),
        memory_used=bool(compose_payload.get("memory_used")),
        recall_debug=compose_payload.get("recall_debug") or {},
        steps=compose_payload.get("steps") or [],
        error=None,
        correlation_id=correlation_id,
        metadata=metadata,
    )


def _humanize_lookback_seconds(sec: int) -> str:
    if sec <= 0:
        return f"{sec}s"
    if sec == 3600:
        return "hour"
    if sec == 86400:
        return "day"
    if sec % 3600 == 0:
        n = sec // 3600
        return f"{n} hours"
    if sec % 60 == 0:
        n = sec // 60
        return f"{n} minutes" if n != 1 else "1 minute"
    return f"{sec} seconds"


async def _execute_journal_discussion_window_pass(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    call_verb_runtime,
) -> CortexClientResult:
    workflow_id = "journal_discussion_window_pass"
    user_text = (req.context.raw_user_text or req.context.user_message or "").strip()
    lookback = parse_journal_discussion_lookback_seconds(user_text)
    if lookback is None:
        lookback = 86400

    md = req.context.metadata if isinstance(req.context.metadata, dict) else {}
    # Do not map Hub routing metadata (`source` = hub_http / hub_ws) onto `chat_history_log.source`:
    # legacy HTTP publishes often use SERVICE_NAME (or leave source/user_id unset on merge paths),
    # so automatic filters frequently return zero rows and block journaling entirely.
    opt_uid = md.get("discussion_window_user_id")
    dw_user = str(opt_uid).strip() if isinstance(opt_uid, str) and opt_uid.strip() else None
    opt_src = md.get("discussion_window_source")
    dw_source = str(opt_src).strip() if isinstance(opt_src, str) and opt_src.strip() else None

    dw_req = DiscussionWindowRequestV1(
        lookback_seconds=int(lookback),
        end_time_utc=None,
        user_id=dw_user,
        source=dw_source,
        max_turns=30,
        require_prompt_and_response=True,
    )
    skill_args = dw_req.model_dump(mode="json", exclude_none=True)
    skill_client = CortexClientRequest(
        mode="brain",
        route_intent="none",
        verb="skills.chat.discussion_window.v1",
        packs=[],
        options={"source": "cortex-orch-workflow", "policy_dispatch_only": True, "workflow_execution": True, "workflow_id": workflow_id},
        recall=RecallDirective(enabled=False, required=False, profile=None),
        context=CortexClientContext(
            messages=[],
            raw_user_text=user_text,
            user_message=user_text,
            session_id=f"journal-discussion-window:{correlation_id}",
            user_id=req.context.user_id,
            trace_id=req.context.trace_id or correlation_id,
            metadata={
                **md,
                "skill_args": skill_args,
                "workflow_subverb": "skills.chat.discussion_window.v1",
                "workflow_id": workflow_id,
            },
        ),
    )
    skill_client.context.metadata.update(
        _workflow_execution_envelope(
            req=skill_client,
            correlation_id=correlation_id,
            workflow_id=workflow_id,
            workflow_subverb="skills.chat.discussion_window.v1",
        )
    )
    verb_result = await call_verb_runtime(
        bus,
        source=source,
        client_request=skill_client,
        correlation_id=_workflow_sub_correlation_id(correlation_id, "discussion_window"),
        causality_chain=causality_chain,
        trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
        timeout_sec=float((skill_client.options or {}).get("timeout_sec", 120.0)),
    )
    if not verb_result.ok:
        raise WorkflowExecutionError(f"discussion_window_skill_failed:{verb_result.error}")
    pl = _extract_result_payload(verb_result)
    md_pl = pl.get("metadata") if isinstance(pl.get("metadata"), dict) else {}
    skill_blob = md_pl.get("skill_result") if isinstance(md_pl.get("skill_result"), dict) else None
    if skill_blob is None:
        skill_blob = pl.get("skill_result") if isinstance(pl.get("skill_result"), dict) else _parse_json_text(pl.get("final_text"))
    if pl.get("ok") is False:
        raise WorkflowExecutionError(f"discussion_window_skill_failed:{pl.get('error') or pl.get('status')}")
    if not isinstance(skill_blob, dict):
        raise WorkflowExecutionError("discussion_window_skill_empty_payload")
    if skill_blob.get("error"):
        raise WorkflowExecutionError(f"discussion_window_skill_error:{skill_blob.get('error')}")
    window = DiscussionWindowResultV1.model_validate(skill_blob)
    if window.turn_count <= 0 or not (window.transcript_text or "").strip():
        raise WorkflowExecutionError("discussion_window_empty")

    human = _humanize_lookback_seconds(int(lookback))
    summary = f"Chat discussion journal for the last {human}"
    trigger = build_discussion_window_journal_trigger(
        summary=summary,
        transcript_text=window.transcript_text,
        window_start_utc=window.window_start_utc,
        window_end_utc=window.window_end_utc,
        turn_count=window.turn_count,
    )
    compose_req = build_compose_request(
        trigger,
        session_id=f"journal-discussion-window:{correlation_id}",
        trace_id=req.context.trace_id or correlation_id,
        user_id=req.context.user_id,
        options={"workflow_execution": True, "workflow_id": workflow_id},
    )
    compose_req.context.metadata = {**dict(req.context.metadata or {}), **dict(compose_req.context.metadata or {})}
    compose_req.context.metadata.update(
        _workflow_execution_envelope(
            req=req,
            correlation_id=correlation_id,
            workflow_id=workflow_id,
            workflow_subverb="journal.compose",
        )
    )
    compose_req.context.metadata["workflow_subverb"] = "journal.compose"
    compose_req.context.metadata["workflow_id"] = workflow_id
    _log_primary_metadata_status(
        correlation_id=correlation_id,
        workflow_id=workflow_id,
        verb="journal.compose",
        metadata=compose_req.context.metadata,
    )
    compose_verb = await call_verb_runtime(
        bus,
        source=source,
        client_request=compose_req,
        correlation_id=correlation_id,
        causality_chain=causality_chain,
        trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
        timeout_sec=float((compose_req.options or {}).get("timeout_sec", 900.0)),
    )
    compose_payload = _extract_result_payload(compose_verb)
    draft = draft_from_cortex_result(compose_payload)
    title = coerce_journal_title(raw_title=draft.title, fallback_summary=trigger.summary, correlation_id=correlation_id)
    body = str(draft.body or "").strip()
    if not body:
        raise WorkflowExecutionError("journal_discussion_window_empty_body")
    draft = draft.model_copy(update={"title": title, "body": body}, deep=True)
    entry_id = stable_journal_entry_id_for_workflow_compose(
        correlation_id=correlation_id, workflow_id=workflow_id, draft=draft, trigger=trigger
    )
    write = build_write_payload(
        draft,
        trigger=trigger,
        correlation_id=correlation_id,
        author=req.context.user_id or "orion",
        entry_id=entry_id,
    )
    if not workflow_journal_write_delegated_to_exec(compose_req.context.metadata):
        await _publish_journal_entry_write_or_fail(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=trace,
            workflow_id=workflow_id,
            write=write,
        )
    persisted_id = f"journal.entry.write.v1:{write.entry_id}"
    ws = window.window_start_utc.isoformat() if hasattr(window.window_start_utc, "isoformat") else str(window.window_start_utc)
    we = window.window_end_utc.isoformat() if hasattr(window.window_end_utc, "isoformat") else str(window.window_end_utc)
    main = (
        f"Journaled {window.turn_count} turn(s) from {ws} to {we} (lookback {human}). "
        f"Entry id: {write.entry_id}. Title: {draft.title}."
    )
    metadata = _workflow_metadata_base(request=_workflow_request(req), status="completed")
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "Journal discussion window",
        "status": "completed",
        "executed": True,
        "subverb": "journal.compose",
        "persisted": [persisted_id],
        "scheduled": [],
        "main_result": main,
        "journal_entry": write.model_dump(mode="json"),
        "draft": draft.model_dump(mode="json"),
        "discussion_window": window.model_dump(mode="json"),
        "lookback_seconds": int(lookback),
    }
    return CortexClientResult(
        ok=True,
        mode="brain",
        verb=workflow_id,
        status="success",
        final_text=_workflow_summary_text(
            title="Journal discussion window",
            status="completed",
            main_result=main,
            persisted=[persisted_id],
        ),
        memory_used=bool(compose_payload.get("memory_used")),
        recall_debug=compose_payload.get("recall_debug") or {},
        steps=compose_payload.get("steps") or [],
        error=None,
        correlation_id=correlation_id,
        metadata=metadata,
    )


async def _execute_self_review(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    req: CortexClientRequest,
) -> CortexClientResult:
    """"Reflect on yourself" -> one curiosity self-inquiry turn (2026-10-30).

    The self-study reflection loop this workflow used to run was retired (fold into
    curiosity, docs/superpowers/specs/2026-10-29-self-study-into-curiosity-proposal.md).
    The phrase now asks Hub for a self-inquiry turn over the bus. Hub owns the curiosity
    loop and its gates; this side only reports whether the request was published, never
    a finding it did not see."""
    workflow_id = "self_review"
    request = CuriositySelfInquiryRequestV1(
        requested_by=f"workflow:{workflow_id}",
        correlation_id=str(correlation_id or "")[:128],
    )
    published = True
    error_text = ""
    # Pub/sub drops a message nobody is subscribed to without an error. Ask Redis how many
    # listeners the channel has first, so "requested" is never said to an empty room
    # (Hub down, its listener gated off, or Hub not yet deployed with this consumer).
    listeners: int | None = None
    try:
        numsub = await bus.redis.pubsub_numsub(SELF_INQUIRY_REQUEST_CHANNEL)
        listeners = int(numsub[0][1]) if numsub else 0
    except Exception as exc:  # noqa: BLE001 -- unknown, not zero
        logger.info("self_review_listener_count_unavailable corr=%s error=%s", correlation_id, str(exc)[:200])
    if listeners == 0:
        published = False
        error_text = "Hub is not listening for self-inquiry requests (Hub down, or its self-inquiry line is off)"
    try:
        if not published:
            raise RuntimeError(error_text)
        await bus.publish(
            SELF_INQUIRY_REQUEST_CHANNEL,
            BaseEnvelope(
                kind=SELF_INQUIRY_REQUEST_KIND,
                source=source,
                correlation_id=correlation_id,
                payload=request.model_dump(mode="json"),
            ),
        )
    except Exception as exc:  # noqa: BLE001
        published = False
        error_text = str(exc)[:300]
        logger.warning("self_review_self_inquiry_publish_failed corr=%s error=%s", correlation_id, error_text)
    if published:
        summary = (
            "Asked Hub for a self-inquiry turn. Hub decides whether it starts now: heat, strain, "
            "rest, the time window or a turn already running can still hold it. If it runs, Orion "
            "reads their own records and repo (about 20 minutes) and any revised self-definition "
            "lands in self_concept_history (self:definition)."
        )
    else:
        summary = f"Could not request a self-inquiry turn: {error_text or 'bus publish failed'}."
    status = "completed" if published else "failed"
    metadata = _workflow_metadata_base(request=_workflow_request(req), status=status)
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "Self Review",
        "status": status,
        "executed": published,
        "routed_to": SELF_INQUIRY_REQUEST_CHANNEL,
        "listeners": listeners,
        "persisted": [],
        "scheduled": [],
        "main_result": summary,
    }
    return CortexClientResult(
        ok=published,
        mode="brain",
        verb=workflow_id,
        status="success" if published else "fail",
        final_text=_workflow_summary_text(
            title="Self Review",
            status=status,
            main_result=summary,
            persisted=[],
        ),
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None if published else {"message": error_text or "self_inquiry_request_publish_failed"},
        correlation_id=correlation_id,
        metadata=metadata,
    )


async def _execute_pr_review_claim(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    req: CortexClientRequest,
) -> CortexClientResult:
    """Chat phrase with a PR number -> Hub session-thread review claim."""
    workflow_id = "pr_review_claim"
    prompt = (req.context.raw_user_text or req.context.user_message or "").strip()
    pr_number = parse_pr_review_ask(prompt)  # the rule that routed the message here, so the number cannot differ
    if pr_number is None:
        error_text = "the message is not only an ask to review one PR"
        summary = f"Could not request a PR review claim: {error_text}."
        metadata = _workflow_metadata_base(request=_workflow_request(req), status="failed")
        metadata["workflow"] = {
            "workflow_id": workflow_id,
            "display_name": "PR Review Claim",
            "status": "failed",
            "executed": False,
            "routed_to": PR_REVIEW_CLAIM_REQUEST_CHANNEL,
            "listeners": None,
            "persisted": [],
            "scheduled": [],
            "main_result": summary,
        }
        return CortexClientResult(
            ok=False,
            mode="brain",
            verb=workflow_id,
            status="fail",
            final_text=_workflow_summary_text(
                title="PR Review Claim",
                status="failed",
                main_result=summary,
                persisted=[],
            ),
            memory_used=False,
            recall_debug={},
            steps=[],
            error={"message": error_text},
            correlation_id=correlation_id,
            metadata=metadata,
        )

    request = PrReviewClaimRequestV1(
        pr_number=pr_number,
        requested_by=f"workflow:{workflow_id}",
        correlation_id=str(correlation_id or "")[:128],
    )
    published = True
    error_text = ""
    listeners: int | None = None
    try:
        numsub = await bus.redis.pubsub_numsub(PR_REVIEW_CLAIM_REQUEST_CHANNEL)
        listeners = int(numsub[0][1]) if numsub else 0
    except Exception as exc:  # noqa: BLE001 -- unknown, not zero
        logger.info("pr_review_claim_listener_count_unavailable corr=%s error=%s", correlation_id, str(exc)[:200])
    if listeners == 0:
        published = False
        error_text = (
            "Hub is not listening for PR review claim requests (Hub down, or its review-claim listener is off)"
        )
    try:
        if not published:
            raise RuntimeError(error_text)
        await bus.publish(
            PR_REVIEW_CLAIM_REQUEST_CHANNEL,
            BaseEnvelope(
                kind=PR_REVIEW_CLAIM_REQUEST_KIND,
                source=source,
                correlation_id=correlation_id,
                payload=request.model_dump(mode="json"),
            ),
        )
    except Exception as exc:  # noqa: BLE001
        published = False
        error_text = str(exc)[:300]
        logger.warning("pr_review_claim_publish_failed corr=%s error=%s", correlation_id, error_text)
    if published:
        summary = (
            f"Asked Hub to claim PR #{pr_number} for Orion's code review. Hub decides whether it starts now: "
            "session-thread capacity, an in-flight round, or durable-runs health can still hold it."
        )
    else:
        summary = f"Could not request a PR review claim: {error_text or 'bus publish failed'}."
    status = "completed" if published else "failed"
    metadata = _workflow_metadata_base(request=_workflow_request(req), status=status)
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "PR Review Claim",
        "status": status,
        "executed": published,
        "routed_to": PR_REVIEW_CLAIM_REQUEST_CHANNEL,
        "listeners": listeners,
        "persisted": [],
        "scheduled": [],
        "main_result": summary,
        "pr_number": pr_number,
    }
    return CortexClientResult(
        ok=published,
        mode="brain",
        verb=workflow_id,
        status="success" if published else "fail",
        final_text=_workflow_summary_text(
            title="PR Review Claim",
            status=status,
            main_result=summary,
            persisted=[],
        ),
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None if published else {"message": error_text or "pr_review_claim_publish_failed"},
        correlation_id=correlation_id,
        metadata=metadata,
    )


def _state_summary(snapshot: SparkStateSnapshotV1 | dict[str, Any] | None) -> str | None:
    if snapshot is None:
        return None
    raw = snapshot if isinstance(snapshot, dict) else snapshot.model_dump(mode="json")
    coherence = raw.get("coherence")
    novelty = raw.get("novelty")
    focus = raw.get("focus")
    parts = []
    if coherence is not None:
        parts.append(f"coherence={coherence}")
    if novelty is not None:
        parts.append(f"novelty={novelty}")
    if focus is not None:
        parts.append(f"focus={focus}")
    return ", ".join(parts) if parts else None


def _resolve_concept_profile_backend_for_consumer(settings: Any, *, consumer: str) -> ConceptProfileBackendKind:
    global_backend = str(getattr(settings, "concept_profile_repository_backend", "local") or "local").strip().lower()
    if global_backend not in {"local", "graph", "shadow", "substrate"}:
        global_backend = "local"
    if consumer == "concept_induction_pass":
        override = str(getattr(settings, "concept_profile_backend_concept_induction_pass", "") or "").strip().lower()
        if override in {"local", "graph", "shadow", "substrate"}:
            return override  # type: ignore[return-value]
    return global_backend  # type: ignore[return-value]


def _resolve_graph_cutover_fallback_policy(settings: Any) -> CutoverFallbackPolicyKind:
    policy = str(getattr(settings, "concept_profile_graph_cutover_fallback_policy", "fail_open_local") or "fail_open_local")
    policy = policy.strip().lower()
    if policy not in {"fail_open_local", "fail_closed"}:
        return "fail_open_local"
    return policy  # type: ignore[return-value]


def _log_concept_profile_resolution(
    *,
    consumer: str,
    requested_backend: str,
    resolved_backend: str,
    fallback_policy: str,
    fallback_used: bool,
    unavailable_reason: str | None,
    subjects_requested: list[str],
    profiles_returned: int,
    correlation_id: str,
    session_id: str | None,
) -> None:
    logger.info(
        "concept_profile_repository_resolution %s",
        json.dumps(
            {
                "consumer": consumer,
                "requested_backend": requested_backend,
                "resolved_backend": resolved_backend,
                "fallback_policy": fallback_policy,
                "fallback_used": fallback_used,
                "unavailable_reason": unavailable_reason,
                "subjects_requested": len(subjects_requested),
                "profiles_returned": profiles_returned,
                "correlation_id": correlation_id,
                "session_id": session_id or None,
            },
            sort_keys=True,
        ),
    )


def _concept_item_payload(concept: Any) -> Dict[str, Any]:
    evidence_count = len(getattr(concept, "evidence", []) or [])
    return {
        "concept_id": getattr(concept, "concept_id", None),
        "label": getattr(concept, "label", None),
        "type": getattr(concept, "type", None),
        "aliases": list(getattr(concept, "aliases", []) or []),
        "salience": getattr(concept, "salience", None),
        "confidence": getattr(concept, "confidence", None),
        "evidence_count": evidence_count,
    }


_NOISE_LABEL_PATTERNS = (
    re.compile(r"^\d+$"),
    re.compile(r"^\d+\s+(?:concept|concepts|cluster|clusters)$"),
    re.compile(r"^(?:concept|concepts|cluster|clusters)$"),
)
_NOISE_LABEL_SNIPPETS = (
    "concept induction pass status",
    "workflow status",
    "status",
    "summary",
)


def _is_low_information_label(value: Any) -> bool:
    label = str(value or "").strip().lower()
    if not label:
        return True
    if label in {"none", "n/a", "na", "null", "--", "unknown"}:
        return True
    if any(pattern.match(label) for pattern in _NOISE_LABEL_PATTERNS):
        return True
    return any(snippet in label for snippet in _NOISE_LABEL_SNIPPETS)


def _semantic_sort_key(item: Dict[str, Any]) -> tuple[float, float, int, str]:
    salience = item.get("salience")
    confidence = item.get("confidence")
    evidence_count = item.get("evidence_count")
    return (
        float(salience) if isinstance(salience, (int, float)) else 0.0,
        float(confidence) if isinstance(confidence, (int, float)) else 0.0,
        int(evidence_count) if isinstance(evidence_count, int) else 0,
        len(str(item.get("label") or "").strip()),
    )


def _cluster_item_payload(cluster: Any, *, concepts: list[dict[str, Any]]) -> Dict[str, Any]:
    concept_ids = list(getattr(cluster, "concept_ids", []) or [])
    labels_by_id = {str(item.get("concept_id") or ""): item.get("label") for item in concepts}
    representative_labels = [labels_by_id.get(cid) for cid in concept_ids[:5] if labels_by_id.get(cid)]
    return {
        "cluster_id": getattr(cluster, "cluster_id", None),
        "label": getattr(cluster, "label", None),
        "summary": getattr(cluster, "summary", None),
        "concept_ids": concept_ids,
        "representative_labels": representative_labels,
        "cohesion_score": getattr(cluster, "cohesion_score", None),
    }


def _profile_detail_payload(lookup: Any) -> Dict[str, Any] | None:
    profile = lookup.profile
    if profile is None:
        return None
    created_at = getattr(profile, "created_at", None)
    window_start = getattr(profile, "window_start", None)
    window_end = getattr(profile, "window_end", None)
    created_at_iso = created_at.isoformat() if hasattr(created_at, "isoformat") else (
        window_end.isoformat() if hasattr(window_end, "isoformat") else None
    )
    window_start_iso = window_start.isoformat() if hasattr(window_start, "isoformat") else None
    window_end_iso = window_end.isoformat() if hasattr(window_end, "isoformat") else None
    concepts = [_concept_item_payload(item) for item in list(profile.concepts or [])[:25]]
    clusters = [_cluster_item_payload(cluster, concepts=concepts) for cluster in list(profile.clusters or [])[:15]]
    return {
        "subject": lookup.subject,
        "profile_id": profile.profile_id,
        "revision": profile.revision,
        "created_at": created_at_iso,
        "window_start": window_start_iso,
        "window_end": window_end_iso,
        "concept_count": len(profile.concepts),
        "cluster_count": len(profile.clusters),
        "concepts": concepts,
        "clusters": clusters,
        "state_estimate": _state_summary(profile.state_estimate),
        "provenance": {
            "materialization_ref": str((getattr(profile, "metadata", {}) or {}).get("materialization_ref") or ""),
            "source_kind": str((getattr(profile, "metadata", {}) or {}).get("source_kind") or ""),
        },
    }


def _filter_profile_semantic_artifacts(*, profile: Dict[str, Any], max_concepts: int = 25, max_clusters: int = 15) -> Dict[str, Any]:
    concepts = [dict(item) for item in (profile.get("concepts") or []) if isinstance(item, dict)]
    clusters = [dict(item) for item in (profile.get("clusters") or []) if isinstance(item, dict)]
    kept_concepts = [item for item in concepts if not _is_low_information_label(item.get("label"))]
    kept_cluster_items = [item for item in clusters if not _is_low_information_label(item.get("label"))]
    kept_concepts.sort(key=_semantic_sort_key, reverse=True)
    kept_clusters = kept_cluster_items[:]
    kept_clusters.sort(
        key=lambda item: (
            float(item.get("cohesion_score")) if isinstance(item.get("cohesion_score"), (float, int)) else 0.0,
            len([lbl for lbl in (item.get("representative_labels") or []) if str(lbl or "").strip()]),
            len(str(item.get("label") or "").strip()),
        ),
        reverse=True,
    )
    suppressed = {
        "concepts": max(0, len(concepts) - len(kept_concepts)),
        "clusters": max(0, len(clusters) - len(kept_clusters)),
    }
    return {
        **profile,
        "concepts": kept_concepts[:max_concepts],
        "clusters": kept_clusters[:max_clusters],
        "suppressed_artifacts": suppressed,
    }


def _sanitize_concept_induction_details(*, details: Dict[str, Any]) -> Dict[str, Any]:
    sanitized_profiles: list[dict[str, Any]] = []
    suppressed_totals = {"concepts": 0, "clusters": 0}
    for item in (details.get("profiles") or []):
        if not isinstance(item, dict):
            continue
        filtered = _filter_profile_semantic_artifacts(profile=item)
        suppression = filtered.get("suppressed_artifacts") if isinstance(filtered.get("suppressed_artifacts"), dict) else {}
        suppressed_totals["concepts"] += int(suppression.get("concepts") or 0)
        suppressed_totals["clusters"] += int(suppression.get("clusters") or 0)
        sanitized_profiles.append(filtered)
    trace = details.get("trace") if isinstance(details.get("trace"), dict) else {}
    trace = {
        **trace,
        "suppressed_artifacts": {
            "concepts": suppressed_totals["concepts"],
            "clusters": suppressed_totals["clusters"],
        },
    }
    return {
        "generated_at": details.get("generated_at"),
        "profiles": sanitized_profiles[:6],
        "trace": trace,
    }


def _concept_induction_trace_payload(*, lookups: list[Any], observer: dict[str, str], repository_status: Any, requested_backend: str, resolved_backend: str, fallback_used: bool, fallback_policy: str, unavailable_reason: str | None) -> Dict[str, Any]:
    profile_rows = []
    for lookup in lookups[:8]:
        row = {
            "subject": lookup.subject,
            "availability": lookup.availability,
            "unavailable_reason": lookup.unavailable_reason,
        }
        if lookup.profile is not None:
            row["profile_id"] = lookup.profile.profile_id
            row["revision"] = lookup.profile.revision
        profile_rows.append(row)
    return {
        "repository_resolution": {
            "observer": dict(observer),
            "requested_backend": requested_backend,
            "resolved_backend": resolved_backend,
            "fallback_used": fallback_used,
            "fallback_policy": fallback_policy,
            "unavailable_reason": unavailable_reason,
            "source_path": repository_status.source_path,
        },
        "artifacts": {
            "lookup_rows": profile_rows,
        },
    }


def _concept_induction_grounding_payload(*, details: Dict[str, Any], workflow_id: str, resolved_backend: str) -> Dict[str, Any]:
    profiles = [item for item in (details.get("profiles") or []) if isinstance(item, dict)]
    trace = details.get("trace") if isinstance(details.get("trace"), dict) else {}
    reviewed_subjects = [str(item.get("subject") or "").strip() for item in profiles if str(item.get("subject") or "").strip()]
    return {
        "workflow_id": workflow_id,
        "reviewed_subjects": reviewed_subjects,
        "generated_at": details.get("generated_at"),
        "profiles": profiles,
        "trace": trace,
        "provenance": {
            "repository_backend": resolved_backend,
            "synthesis_mode": "brain_grounded",
            "synthesis_prompt_version": "concept_induction_journal_grounded.v1",
        },
    }


def _extract_concept_induction_artifact_terms(*, grounding_payload: Dict[str, Any]) -> set[str]:
    allowed: set[str] = set()
    for subject in grounding_payload.get("reviewed_subjects") or []:
        normalized = str(subject or "").strip().lower()
        if normalized:
            allowed.add(normalized)
    for profile in grounding_payload.get("profiles") or []:
        if not isinstance(profile, dict):
            continue
        for key in ("subject", "profile_id"):
            value = str(profile.get(key) or "").strip().lower()
            if value:
                allowed.add(value)
        for concept in profile.get("concepts") or []:
            if not isinstance(concept, dict):
                continue
            for key in ("concept_id", "label"):
                value = str(concept.get(key) or "").strip().lower()
                if value:
                    allowed.add(value)
        for cluster in profile.get("clusters") or []:
            if not isinstance(cluster, dict):
                continue
            for key in ("cluster_id", "label"):
                value = str(cluster.get(key) or "").strip().lower()
                if value:
                    allowed.add(value)
    return allowed


def _grounding_violations(*, text: str, grounding_payload: Dict[str, Any]) -> list[str]:
    allowed = _extract_concept_induction_artifact_terms(grounding_payload=grounding_payload)
    if not allowed:
        return []
    violations: list[str] = []
    for line in (text or "").splitlines():
        lower = line.strip().lower()
        if "concept " in lower and ":" in lower:
            token = lower.split("concept ", 1)[1].split(":", 1)[0].strip(" -_*`")
            if token and token not in allowed:
                violations.append(f"unsupported_concept:{token}")
        if "cluster " in lower and ":" in lower:
            token = lower.split("cluster ", 1)[1].split(":", 1)[0].strip(" -_*`")
            if token and token not in allowed:
                violations.append(f"unsupported_cluster:{token}")
    return violations[:8]


async def _run_concept_induction_grounded_journal_synthesis(
    *,
    call_verb_runtime,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    workflow_id: str,
    grounding_payload: Dict[str, Any],
) -> JournalEntryDraftV1:
    synth_req = req.model_copy(deep=True)
    synth_req.mode = "brain"
    synth_req.route_intent = "none"
    synth_req.verb = "concept_induction_journal_synthesize"
    synth_req.packs = []
    synth_req.context.messages = []
    synth_req.context.raw_user_text = "Synthesize reviewed concept-induction payload into grounded journal entry."
    synth_req.context.user_message = synth_req.context.raw_user_text
    synth_req.context.metadata = dict(synth_req.context.metadata or {})
    synth_req.context.metadata["workflow_subverb"] = "concept_induction_journal_synthesize"
    synth_req.context.metadata["workflow_id"] = workflow_id
    synth_req.context.metadata["concept_induction_journal_grounding"] = grounding_payload
    synth_req.context.metadata.update(
        _workflow_execution_envelope(
            req=req,
            correlation_id=correlation_id,
            workflow_id=workflow_id,
            workflow_subverb="concept_induction_journal_synthesize",
        )
    )
    synth_req.context.metadata["workflow_request"] = {
        "workflow_id": workflow_id,
        "action": "synthesize_to_journal",
    }
    synth_req.recall.enabled = False
    synth_req.recall.required = False
    synth_req.recall.max_items = 0
    synth_req.options = dict(synth_req.options or {})
    synth_req.options.update(
        {
            "workflow_execution": True,
            "response_format": {"type": "json_object"},
            "return_json": True,
            "reasoning": {"effort": "none"},
        }
    )
    verb_result = await call_verb_runtime(
        bus,
        source=source,
        client_request=synth_req,
        correlation_id=correlation_id,
        causality_chain=causality_chain,
        trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
        timeout_sec=float((synth_req.options or {}).get("timeout_sec", 120.0)),
    )
    payload = _extract_result_payload(verb_result)
    draft = draft_from_cortex_result(payload)
    title = coerce_journal_title(
        raw_title=draft.title,
        fallback_summary="Concept Induction Review",
        correlation_id=correlation_id,
    )
    body = str(draft.body or "").strip()
    if not body:
        raise WorkflowExecutionError("concept_induction_synthesis_empty_body")
    violations = _grounding_violations(text=body, grounding_payload=grounding_payload)
    if violations:
        raise WorkflowExecutionError(f"concept_induction_synthesis_grounding_violation:{','.join(violations)}")
    return draft.model_copy(update={"title": title, "body": body}, deep=True)


def _coerce_reviewed_concept_details(value: Any) -> Dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    profiles = value.get("profiles")
    if not isinstance(profiles, list):
        return None
    bounded_profiles = [item for item in profiles if isinstance(item, dict)][:6]
    trace = value.get("trace") if isinstance(value.get("trace"), dict) else {}
    coerced = {
        "generated_at": value.get("generated_at"),
        "profiles": bounded_profiles,
        "trace": trace,
    }
    return _sanitize_concept_induction_details(details=coerced)


async def _execute_concept_induction_pass(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    call_verb_runtime,
) -> CortexClientResult:
    workflow_id = "concept_induction_pass"
    settings = build_orch_concept_profile_settings(get_settings())
    consumer = "concept_induction_pass"
    requested_backend = _resolve_concept_profile_backend_for_consumer(settings, consumer=consumer)
    fallback_policy = _resolve_graph_cutover_fallback_policy(settings)
    repository = build_concept_profile_repository(settings, backend_override=requested_backend)
    repository_status = repository.status()
    resolved_backend = repository_status.backend
    fallback_used = False
    fallback_reason: str | None = None
    using_placeholder_store = repository_status.placeholder_default_in_use
    subjects = list(settings.subjects or ["orion", "juniper", "relationship"])
    session_id = str(req.context.session_id or "")
    observer = {
        "consumer": consumer,
        "correlation_id": correlation_id,
        "session_id": session_id,
    }
    lookups = repository.list_latest(
        subjects,
        observer=observer,
    )
    # "substrate" shares the same fail-open/fail-closed cutover semantics as
    # "graph" here: both are live remote-read backends that can legitimately
    # be down, unlike "local" (a file read that just returns empty/missing).
    graph_unavailable = requested_backend in {"graph", "substrate"} and any(
        lookup.availability == "unavailable" for lookup in lookups
    )
    if graph_unavailable:
        fallback_reason = next((lookup.unavailable_reason for lookup in lookups if lookup.availability == "unavailable"), None)
        if fallback_policy == "fail_open_local":
            fallback_repository = build_concept_profile_repository(settings, backend_override="local")
            fallback_status = fallback_repository.status()
            lookups = fallback_repository.list_latest(subjects, observer=observer)
            repository_status = fallback_status
            resolved_backend = fallback_status.backend
            fallback_used = True
            using_placeholder_store = fallback_status.placeholder_default_in_use
        else:
            status = "failed"
            main_result = (
                "Concept profile graph retrieval is unavailable and cutover policy is fail_closed "
                f"(reason={fallback_reason or 'unknown'})."
            )
            metadata = _workflow_metadata_base(request=_workflow_request(req), status=status)
            metadata["workflow"] = {
                "workflow_id": workflow_id,
                "display_name": "Concept Induction Pass",
                "status": status,
                "executed": True,
                "subverb": None,
                "persisted": [],
                "scheduled": [],
                "main_result": main_result,
                "profile_store_path": settings.store_path,
                "profile_store_placeholder_path": using_placeholder_store,
                "profile_store_env_var": "CONCEPT_STORE_PATH",
                "profiles_reviewed": [],
                "concept_profile_resolution": {
                    "consumer": consumer,
                    "requested_backend": requested_backend,
                    "resolved_backend": resolved_backend,
                    "fallback_policy": fallback_policy,
                    "fallback_used": False,
                    "unavailable_reason": fallback_reason,
                },
            }
            _log_concept_profile_resolution(
                consumer=consumer,
                requested_backend=requested_backend,
                resolved_backend=resolved_backend,
                fallback_policy=fallback_policy,
                fallback_used=False,
                unavailable_reason=fallback_reason,
                subjects_requested=subjects,
                profiles_returned=0,
                correlation_id=correlation_id,
                session_id=session_id,
            )
            return CortexClientResult(
                ok=False,
                mode="brain",
                verb=workflow_id,
                status="fail",
                final_text=_workflow_summary_text(
                    title="Concept Induction Pass",
                    status=status,
                    main_result=main_result,
                    persisted=[],
                ),
                memory_used=False,
                recall_debug={},
                steps=[],
                error={"message": main_result, "code": "concept_profiles_graph_unavailable"},
                correlation_id=correlation_id,
                metadata=metadata,
            )

    unavailable_reason = next((lookup.unavailable_reason for lookup in lookups if lookup.availability == "unavailable"), None)
    logger.info(
        "concept_profile_repository_status %s",
        json.dumps(
            {
                "backend": repository_status.backend,
                "source_path": repository_status.source_path,
                "placeholder_default_in_use": repository_status.placeholder_default_in_use,
                "subjects_requested": len(subjects),
                "profiles_returned": sum(1 for lookup in lookups if lookup.profile is not None),
            },
            sort_keys=True,
        ),
    )
    reviews: List[Dict[str, Any]] = []
    profile_details: List[Dict[str, Any]] = []
    for lookup in lookups:
        subject = lookup.subject
        profile = lookup.profile
        if profile is None:
            continue
        detail = _profile_detail_payload(lookup)
        if detail is not None:
            profile_details.append(detail)
        reviews.append(
            {
                "subject": subject,
                "profile_id": profile.profile_id,
                "revision": profile.revision,
                "concept_count": len(profile.concepts),
                "cluster_count": len(profile.clusters),
                "top_concepts": [concept.label for concept in profile.concepts[:5]],
                "cluster_labels": [cluster.label for cluster in profile.clusters[:3]],
                "state_estimate": _state_summary(profile.state_estimate),
                "window_start": profile.window_start.isoformat(),
                "window_end": profile.window_end.isoformat(),
            }
        )
    ok = bool(reviews)
    status = "completed" if ok else "failed"
    if reviews:
        main_result = "; ".join(
            f"{item['subject']} rev {item['revision']} with {item['concept_count']} concepts / {item['cluster_count']} clusters"
            for item in reviews
        )
    elif using_placeholder_store:
        main_result = (
            "Concept induction profiles are not configured in this environment. "
            f"Set CONCEPT_STORE_PATH to a real profile store path (current placeholder: {DEFAULT_CONCEPT_STORE_PATH})."
        )
    else:
        main_result = f"Concept induction profiles are not available in the configured store ({settings.store_path})."
    metadata = _workflow_metadata_base(request=_workflow_request(req), status=status)
    computed_details = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profiles": profile_details,
        "trace": _concept_induction_trace_payload(
            lookups=lookups,
            observer=observer,
            repository_status=repository_status,
            requested_backend=requested_backend,
            resolved_backend=resolved_backend,
            fallback_used=fallback_used,
            fallback_policy=fallback_policy,
            unavailable_reason=fallback_reason or unavailable_reason,
        ),
    }
    workflow_request = _workflow_request(req)
    requested_details = _coerce_reviewed_concept_details(workflow_request.get("concept_induction_details"))
    concept_induction_details = requested_details or _sanitize_concept_induction_details(details=computed_details)
    suppression = (
        concept_induction_details.get("trace", {}).get("suppressed_artifacts")
        if isinstance(concept_induction_details.get("trace"), dict)
        else {}
    )
    suppressed_concepts = int((suppression or {}).get("concepts") or 0)
    suppressed_clusters = int((suppression or {}).get("clusters") or 0)
    suppression_detected = suppressed_concepts > 0 or suppressed_clusters > 0
    synthesize_requested = str(workflow_request.get("action") or "").strip().lower() == "synthesize_to_journal"
    persisted: list[str] = []
    synthesis_status: Dict[str, Any] | None = None
    if synthesize_requested and ok:
        logger.info(
            "concept_induction_journal_handoff %s",
            json.dumps(
                {
                    "stage": "synth_action_requested",
                    "workflow_id": workflow_id,
                    "correlation_id": correlation_id,
                    "journal_content_source": "payload_garbage" if suppression_detected else "llm_synthesis",
                    "suppressed_artifacts": {
                        "concepts": suppressed_concepts,
                        "clusters": suppressed_clusters,
                    },
                },
                sort_keys=True,
            ),
        )
        grounding_payload = _concept_induction_grounding_payload(
            details=concept_induction_details,
            workflow_id=workflow_id,
            resolved_backend=resolved_backend,
        )
        try:
            logger.info(
                "concept_induction_journal_handoff %s",
                json.dumps(
                    {
                        "stage": "synth_llm_requested",
                        "workflow_id": workflow_id,
                        "correlation_id": correlation_id,
                        "journal_content_source": "llm_synthesis",
                        "suppressed_artifacts": {
                            "concepts": suppressed_concepts,
                            "clusters": suppressed_clusters,
                        },
                    },
                    sort_keys=True,
                ),
            )
            synthesis_draft = await _run_concept_induction_grounded_journal_synthesis(
                call_verb_runtime=call_verb_runtime,
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                req=req,
                workflow_id=workflow_id,
                grounding_payload=grounding_payload,
            )
            logger.info(
                "concept_induction_journal_handoff %s",
                json.dumps(
                    {
                        "stage": "synth_llm_succeeded",
                        "workflow_id": workflow_id,
                        "correlation_id": correlation_id,
                        "journal_content_source": "llm_synthesis",
                    },
                    sort_keys=True,
                ),
            )
            logger.info(
                "concept_induction_journal_handoff %s",
                json.dumps(
                    {
                        "stage": "synth_draft_parsed",
                        "workflow_id": workflow_id,
                        "correlation_id": correlation_id,
                        "journal_content_source": "llm_synthesis",
                    },
                    sort_keys=True,
                ),
            )
            logger.info(
                "concept_induction_journal_handoff %s",
                json.dumps(
                    {
                        "stage": "synth_draft_grounding_passed",
                        "workflow_id": workflow_id,
                        "correlation_id": correlation_id,
                        "journal_content_source": "llm_synthesis",
                    },
                    sort_keys=True,
                ),
            )
        except Exception as exc:
            message = str(exc)
            stage = "grounding_check_failed" if "grounding_violation" in message else "synth_result_parse_failed"
            logger.warning(
                "concept_induction_journal_handoff %s",
                json.dumps(
                    {
                        "stage": stage,
                        "workflow_id": workflow_id,
                        "correlation_id": correlation_id,
                        "error": message,
                        "journal_content_source": "summary_fallback",
                    },
                    sort_keys=True,
                    default=str,
                ),
            )
            raise
        reviewed_refs = [
            f"{item.get('subject')}:{item.get('profile_id')}@{item.get('revision')}"
            for item in (profile_details or [])
        ]
        trigger = build_manual_trigger(
            summary="Concept induction review synthesis",
            source_ref=f"concept_induction_pass:{','.join(reviewed_refs[:6])}",
        )
        write = build_write_payload(
            synthesis_draft,
            trigger=trigger,
            correlation_id=correlation_id,
            author=req.context.user_id or "orion",
        )
        logger.info(
            "concept_induction_journal_handoff %s",
            json.dumps(
                {
                    "stage": "journal_write_requested",
                    "workflow_id": workflow_id,
                    "correlation_id": correlation_id,
                    "kind": JOURNAL_WRITE_KIND,
                    "channel": JOURNAL_WRITE_CHANNEL,
                    "entry_id": write.entry_id,
                    "journal_content_source": "llm_synthesis",
                    "draft_mode": synthesis_draft.mode,
                    "draft_title": synthesis_draft.title,
                },
                sort_keys=True,
            ),
        )
        try:
            await _publish_journal_entry_write_or_fail(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                workflow_id=workflow_id,
                write=write,
            )
        except WorkflowExecutionError as exc:
            logger.exception(
                "concept_induction_journal_handoff %s",
                json.dumps(
                    {
                        "stage": "journal_write_publish_failed",
                        "workflow_id": workflow_id,
                        "correlation_id": correlation_id,
                        "kind": JOURNAL_WRITE_KIND,
                        "channel": JOURNAL_WRITE_CHANNEL,
                        "entry_id": write.entry_id,
                        "error": str(exc),
                        "journal_content_source": "summary_fallback",
                    },
                    sort_keys=True,
                    default=str,
                ),
            )
            raise WorkflowExecutionError("concept_induction_journal_write_publish_failed") from exc
        logger.info(
            "concept_induction_journal_handoff %s",
            json.dumps(
                {
                    "stage": "journal_write_emitted",
                    "workflow_id": workflow_id,
                    "correlation_id": correlation_id,
                    "kind": JOURNAL_WRITE_KIND,
                    "channel": JOURNAL_WRITE_CHANNEL,
                    "entry_id": write.entry_id,
                    "journal_content_source": "llm_synthesis",
                },
                sort_keys=True,
            ),
        )
        persisted.append(f"journal.entry.write.v1:{write.entry_id}")
        synthesis_status = {
            "ok": True,
            "synthesis_completed": True,
            "journal_write_emitted": True,
            "journal_write_confirmed": False,
            "journal_entry": write.model_dump(mode="json"),
            "provenance": {
                "source_workflow_id": workflow_id,
                "reviewed_subjects": [item.get("subject") for item in profile_details],
                "reviewed_profiles": [
                    {
                        "subject": item.get("subject"),
                        "profile_id": item.get("profile_id"),
                        "revision": item.get("revision"),
                    }
                    for item in profile_details
                ],
                "repository_backend": resolved_backend,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "synthesis_mode": "brain_grounded",
                "synthesis_prompt_version": "concept_induction_journal_grounded.v1",
                "journal_content_source": "llm_synthesis",
            },
        }
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "Concept Induction Pass",
        "status": status,
        "executed": True,
        "subverb": None,
        "persisted": persisted,
        "scheduled": [],
        "main_result": main_result,
        "profile_store_path": settings.store_path,
        "profile_store_placeholder_path": using_placeholder_store,
        "profile_store_env_var": "CONCEPT_STORE_PATH",
        "profiles_reviewed": reviews,
        "concept_induction_details": concept_induction_details,
        "concept_profile_resolution": {
            "consumer": consumer,
            "requested_backend": requested_backend,
            "resolved_backend": resolved_backend,
            "fallback_policy": fallback_policy,
            "fallback_used": fallback_used,
            "unavailable_reason": fallback_reason or unavailable_reason,
        },
        "synthesis_to_journal": synthesis_status,
    }
    _log_concept_profile_resolution(
        consumer=consumer,
        requested_backend=requested_backend,
        resolved_backend=resolved_backend,
        fallback_policy=fallback_policy,
        fallback_used=fallback_used,
        unavailable_reason=fallback_reason or unavailable_reason,
        subjects_requested=subjects,
        profiles_returned=len(reviews),
        correlation_id=correlation_id,
        session_id=session_id,
    )
    return CortexClientResult(
        ok=ok,
        mode="brain",
        verb=workflow_id,
        status="success" if ok else "fail",
        final_text=_workflow_summary_text(
            title="Concept Induction Pass",
            status=status,
            main_result=main_result,
            persisted=[],
        ),
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None if ok else {"message": main_result, "code": "concept_profiles_unavailable"},
        correlation_id=correlation_id,
        metadata=metadata,
    )


def _resolve_github_compactor_lookback_days(req: CortexClientRequest) -> int:
    request = _workflow_request(req)
    raw = request.get("lookback_days")
    if raw is not None:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            pass
    return DEFAULT_LOOKBACK_DAYS


def _durable_digest_from_request(req: CortexClientRequest, workflow_id: str) -> CompactorDigestResultV1 | None:
    """The finished digest a ``compactor.digest`` durable run sent back (finalize path), or None
    on a normal dispatch. A present-but-invalid one fails loudly: the durable run retries finalize."""
    raw = _workflow_request(req).get(DURABLE_DIGEST_KEY)
    if raw is None:
        return None
    try:
        result = CompactorDigestResultV1.model_validate(raw)
    except Exception as exc:
        raise WorkflowExecutionError(f"compactor_durable_digest_invalid:{exc}") from exc
    if result.workflow_id != workflow_id:
        raise WorkflowExecutionError(f"compactor_durable_digest_workflow_mismatch:{result.workflow_id}")
    return result


def _request_for_metadata(request: Dict[str, Any]) -> Dict[str, Any]:
    """The workflow request echoed into result metadata, minus a durable digest payload (the
    digest is reported field by field; echoing it would double the reply)."""
    echoed = dict(request)
    durable = echoed.pop(DURABLE_DIGEST_KEY, None)
    if isinstance(durable, dict):
        echoed[DURABLE_DIGEST_KEY] = {"run_id": durable.get("run_id")}
    return echoed


def _compactor_finalize_policy(req: CortexClientRequest, workflow_id: str) -> Dict[str, Any]:
    """The notify policy the durable run hands back to finalize. Deterministic (no schedule spec,
    no dispatch ids), so re-dispatching the same window yields the same run_id."""
    policy = _execution_policy(req, workflow_id).model_dump(mode="json")
    policy["invocation_mode"] = "immediate"
    policy.pop("schedule", None)
    return policy


def _compactor_deadline_at(window_end: datetime) -> datetime:
    """Window end + COMPACTOR_RUN_DEADLINE_AFTER_WINDOW_SEC: derived from the window, never from
    now, so re-dispatching the same window builds a byte-identical request (same run_id)."""
    return window_end.astimezone(timezone.utc) + timedelta(seconds=COMPACTOR_RUN_DEADLINE_AFTER_WINDOW_SEC)


def _compactor_run_id_base(brief: CompactorDigestRunBriefV1, body: Dict[str, Any]) -> str:
    """``compactor:<workflow>:<window>[:<repo>]:<input hash>``. Same window + same input (same
    items, same notify policy, same deadline) -> same run_id, so a re-dispatch finds the existing
    run (in flight or completed) instead of starting a second one. Changed input -> a new run."""
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]
    parts = ["compactor", brief.workflow_id, brief.window_label]
    repo = brief.finalize.get("repo") if brief.kind == "github" else None
    if repo:
        parts.append(re.sub(r"[^A-Za-z0-9._-]+", "-", str(repo)))
    parts.append(digest)
    return ":".join(parts)


async def _submit_compactor_digest_run(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    brief: CompactorDigestRunBriefV1,
    deadline_at: datetime,
) -> Dict[str, Any]:
    """Submit the day's digest calls as an admitted ``compactor.digest`` durable run (agent class,
    background priority) and return once orion-durable-runs has durably registered it.

    Receipt status decides: in flight -> ``accepted``; already ``completed`` (this window was
    finalized before; a re-dispatch after a missed completion event) -> ``completed``; ended
    ``failed``/``cancelled`` -> the next generation (``<run_id>:g2``...) is submitted, bounded by
    COMPACTOR_MAX_RUN_GENERATIONS. No receipt (durable-runs down, admission disabled at orch) raises:
    the scheduler records a failed dispatch and retries with its own backoff. Nothing runs in-process.
    """
    settings = get_settings()
    # Past the window's deadline a NEW run could only fail at once, but an existing one may have
    # completed (its terminal row missed by orion-actions): still submit -- the identical request is
    # idempotent and reports that run -- and refuse only when the receipt shows a fresh row (which
    # the durable driver fails on its first deadline check).
    expired = deadline_at <= datetime.now(timezone.utc)
    admission = ResourceRequirementV1(
        resource=f"llm.route.{brief.llm_route}",
        preferred_lane=brief.llm_route,
        priority="background",
        deadline_at=deadline_at,
    )
    body = {"brief": brief.model_dump(mode="json"), "admission": admission.model_dump(mode="json")}
    base = _compactor_run_id_base(brief, body)
    for generation in range(1, int(COMPACTOR_MAX_RUN_GENERATIONS) + 1):
        run_id = base if generation == 1 else f"{base}:g{generation}"
        request = DurableRunRequestV1(
            run_id=run_id,
            workflow=COMPACTOR_DIGEST_WORKFLOW,
            correlation_id=str(uuid5(NAMESPACE_URL, f"orion:durable:{run_id}")),
            brief=brief,
            admission=admission,
        )
        kickoff = CortexClientRequest(
            mode="brain",
            route_intent="none",
            verb=None,
            packs=[],
            options={"source": "cortex-orch-workflow"},
            recall=RecallDirective(enabled=False, required=False, profile=None),
            context=CortexClientContext(
                messages=[],
                raw_user_text=f"{brief.workflow_id} digest ({brief.window_label})",
                user_message=f"{brief.workflow_id} digest ({brief.window_label})",
                session_id=brief.session_id,
                user_id=brief.user_id,
                trace_id=correlation_id,
                metadata={DURABLE_RUN_METADATA_KEY: request.model_dump(mode="json", exclude_none=True)},
            ),
        )
        result = await dispatch_durable_run(
            bus=bus,
            source=source,
            req=kickoff,
            correlation_id=correlation_id,
            admission_enabled=settings.durable_admission_enabled,
            receipt_timeout_sec=settings.durable_receipt_timeout_sec,
        )
        if not result.ok:
            message = (result.error or {}).get("message") if isinstance(result.error, dict) else result.error
            raise WorkflowExecutionError(f"compactor_durable_submit_failed:{run_id}:{message}")
        receipt_status = str(((result.metadata or {}).get("durable_run") or {}).get("status") or "")
        logger.info(
            "compactor_durable_run_submitted corr=%s workflow_id=%s run_id=%s generation=%s receipt_status=%s chunks=%s",
            correlation_id,
            brief.workflow_id,
            run_id,
            generation,
            receipt_status,
            len(brief.inputs),
        )
        if receipt_status in ("failed", "cancelled"):
            continue
        if expired and receipt_status != "completed":
            raise WorkflowExecutionError(f"compactor_window_deadline_passed:{deadline_at.isoformat()}:{run_id}")
        return {
            "run_id": run_id,
            "status": "completed" if receipt_status == "completed" else "accepted",
            "receipt_status": receipt_status,
            "generation": generation,
            "deadline_at": deadline_at.isoformat(),
            "chunk_count": len(brief.inputs),
        }
    raise WorkflowExecutionError(f"compactor_durable_generations_exhausted:{base}")


def _compactor_submitted_result(
    *,
    req: CortexClientRequest,
    correlation_id: str,
    workflow_id: str,
    display_name: str,
    submission: Dict[str, Any],
    window_fields: Dict[str, Any],
    coverage: Dict[str, Any],
) -> CortexClientResult:
    """The workflow result when the digest runs durably: ``accepted`` (in flight; the durable run
    finalizes and notifies) or ``completed`` (this exact window was already finalized)."""
    status = submission["status"]
    if status == "completed":
        main_result = (
            f"{display_name} for {window_fields.get('window_label')} was already finalized by durable run "
            f"{submission['run_id']}; nothing re-run."
        )
    else:
        main_result = (
            f"{display_name} for {window_fields.get('window_label')}: {submission['chunk_count']} digest call(s) "
            f"submitted as durable run {submission['run_id']} (waits for a GPU pool hold; deadline "
            f"{submission['deadline_at']})."
        )
    request = _workflow_request(req)
    metadata = _workflow_metadata_base(request=_request_for_metadata(request), status=status)
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": display_name,
        "status": status,
        "executed": status == "completed",
        "persisted": [],
        "scheduled": [],
        "main_result": main_result,
        "durable_run": dict(submission),
        **window_fields,
        "total_count": int(coverage.get("total_count") or 0),
        "covered_count": int(coverage.get("covered_count") or 0),
        "input_truncated": bool(coverage.get("input_truncated")),
    }
    return CortexClientResult(
        ok=True,
        mode="brain",
        verb=workflow_id,
        status="success" if status == "completed" else "accepted",
        final_text=_workflow_summary_text(title=display_name, status=status, main_result=main_result, persisted=[]),
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None,
        correlation_id=correlation_id,
        metadata=metadata,
    )


def _digest_run_fields(durable: CompactorDigestResultV1 | None) -> Dict[str, Any]:
    """Evidence for how the digest was made (both passes' result metadata)."""
    if durable is None:
        return {
            "digest_chunk_count": 0,
            "digest_merge_mode": None,
            "digest_merge_skipped_reason": None,
            "digest_llm_route": None,
            "digest_attempts": [],
            "digest_gpu_roles": [],
            "durable_run_id": None,
        }
    return {
        "digest_chunk_count": durable.chunk_count,
        "digest_merge_mode": durable.merge_mode,
        "digest_merge_skipped_reason": durable.merge_skipped_reason,
        "digest_llm_route": durable.llm_route,
        "digest_attempts": list(durable.attempts),
        "digest_gpu_roles": list(durable.gpu_roles),
        "durable_run_id": durable.run_id,
    }


async def _execute_github_compactor_pass(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    call_verb_runtime,
) -> CortexClientResult:
    """Fetch + chunk here; the LLM digest runs as an admitted ``compactor.digest`` durable run,
    which calls back with ``workflow_request.durable_digest`` to finalize (card + journal).
    A quiet day needs no LLM and finalizes inline."""
    workflow_id = "github_compactor_pass"
    durable = _durable_digest_from_request(req, workflow_id)
    if durable is not None:
        return await _finalize_github_compactor(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=trace,
            req=req,
            ctx=dict(durable.finalize),
            digest=GithubCompactorDigestV1.model_validate(durable.digest),
            durable=durable,
        )
    lookback_days = _resolve_github_compactor_lookback_days(req)
    try:
        window = resolve_github_compactor_window(
            workflow_request=_workflow_request(req),
            now=datetime.now(timezone.utc),
            lookback_days=lookback_days,
        )
    except ValueError as exc:
        raise WorkflowExecutionError(f"github_compactor_window_invalid:{exc}") from exc
    window_label = window.window_label
    fetch_lookback_days = lookback_days
    if window.mode == "day":
        # An exec that predates window-bounded fetch ignores window_start_utc and
        # fetches now - lookback_days; at 06:10 the day starts ~30h back, so a
        # 1-day rolling fetch would silently miss yesterday's first hours.
        fetch_lookback_days = max(
            lookback_days,
            math.ceil((datetime.now(timezone.utc) - window.window_start).total_seconds() / 86400.0),
        )
    skill_args = {
        "lookback_days": fetch_lookback_days,
        "window_start_utc": window.window_start.isoformat(),
        "window_end_utc": window.window_end.isoformat(),
    }
    fetch_req = CortexClientRequest(
        mode="brain",
        route_intent="none",
        verb="skills.repo.github_recent_prs.v1",
        packs=[],
        options={
            "source": "cortex-orch-workflow",
            "policy_dispatch_only": True,
            "workflow_execution": True,
            "workflow_id": workflow_id,
            "timeout_sec": float(GITHUB_FETCH_ORCH_RPC_TIMEOUT_SEC),
        },
        recall=RecallDirective(enabled=False, required=False, profile=None),
        context=CortexClientContext(
            messages=[],
            raw_user_text=req.context.raw_user_text or req.context.user_message or "GitHub compactor pass",
            user_message=req.context.raw_user_text or req.context.user_message,
            session_id=req.context.session_id or f"github-compactor:{correlation_id}",
            user_id=req.context.user_id,
            trace_id=req.context.trace_id or correlation_id,
            metadata={
                **(req.context.metadata if isinstance(req.context.metadata, dict) else {}),
                "skill_args": skill_args,
                "workflow_subverb": "skills.repo.github_recent_prs.v1",
                "workflow_id": workflow_id,
            },
        ),
    )
    fetch_req.context.metadata.update(
        _workflow_execution_envelope(
            req=fetch_req,
            correlation_id=correlation_id,
            workflow_id=workflow_id,
            workflow_subverb="skills.repo.github_recent_prs.v1",
        )
    )
    fetch_result = await call_verb_runtime(
        bus,
        source=source,
        client_request=fetch_req,
        correlation_id=_workflow_sub_correlation_id(correlation_id, "github_fetch"),
        causality_chain=causality_chain,
        trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
        timeout_sec=float((fetch_req.options or {}).get("timeout_sec", GITHUB_FETCH_ORCH_RPC_TIMEOUT_SEC)),
    )
    fetch_payload = _parse_json_text(_extract_result_payload(fetch_result).get("final_text"))
    if not isinstance(fetch_payload, dict):
        raise WorkflowExecutionError("github_compactor_fetch_empty_payload")
    if not fetch_payload.get("available"):
        reason = str(fetch_payload.get("reason") or "unknown")
        if reason == "github_repo_not_configured":
            raise WorkflowExecutionError("github_repo_not_configured")
        raise WorkflowExecutionError(f"github_fetch_unavailable:{reason}")

    repo = str(fetch_payload.get("repo") or "unknown repo").strip()
    fetch_payload = dict(fetch_payload)
    if window.mode == "day":
        # Re-apply the calendar day here: an exec that predates window-bounded
        # fetch returns a rolling now-N-days list, which must not leak into (or
        # fall short of) the day. Rolling windows stay owned by the fetch.
        fetch_payload["items"] = filter_items_to_window(
            list(fetch_payload.get("items") or []),
            window_start=window.window_start,
            window_end=window.window_end,
        )
    else:
        fetch_payload["items"] = list(fetch_payload.get("items") or [])
    fetch_window_echo = fetch_payload.get("window_mode")
    fetch_payload["window_mode"] = window.mode
    fetch_payload["window_start_utc"] = window.window_start.isoformat()
    fetch_payload["window_end_utc"] = window.window_end.isoformat()
    if window.calendar_date:
        fetch_payload["calendar_date"] = window.calendar_date
    merged_pr_count = len(fetch_payload["items"])
    digest_inputs, coverage = build_github_compactor_digest_inputs(fetch_payload)
    if fetch_payload.get("page_cap_hit"):
        # The GitHub walk stopped at GITHUB_PULLS_MAX_PAGES before reaching the
        # window start: merges may be missing, so coverage is not complete.
        coverage["input_truncated"] = True
    if window.mode == "day" and fetch_window_echo != "window":
        # Old exec (no window echo): single page, rolling. The widened
        # lookback above usually covers the day, but pagination is absent.
        coverage["input_truncated"] = True
        coverage["fetch_window_unconfirmed"] = True
    ctx: Dict[str, Any] = {
        "repo": repo,
        "window_label": window_label,
        "window_mode": window.mode,
        "window_start_utc": window.window_start.isoformat(),
        "window_end_utc": window.window_end.isoformat(),
        "calendar_date": window.calendar_date,
        "timezone_name": window.timezone_name,
        "lookback_days": lookback_days,
        "merged_pr_count": merged_pr_count,
        "coverage": {
            "total_count": int(coverage.get("total_count") or 0),
            "covered_count": int(coverage.get("covered_count") or 0),
            "input_truncated": bool(coverage.get("input_truncated")),
            "truncated_pr_numbers": list(coverage.get("truncated_pr_numbers") or []),
            "fetch_window_unconfirmed": bool(coverage.get("fetch_window_unconfirmed")),
        },
        "github_pages_fetched": fetch_payload.get("pages_fetched"),
        "github_page_cap_hit": bool(fetch_payload.get("page_cap_hit")),
        "author": req.context.user_id or "orion",
        "execution_policy": _compactor_finalize_policy(req, workflow_id),
    }
    if merged_pr_count == 0:
        return await _finalize_github_compactor(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=trace,
            req=req,
            ctx=ctx,
            digest=build_quiet_day_digest(repo=repo, window_label=window_label),
            durable=None,
        )
    brief = CompactorDigestRunBriefV1(
        kind="github",
        workflow_id=workflow_id,
        window_label=window_label,
        inputs=digest_inputs,
        llm_route=DIGEST_LLM_ROUTE,
        timeout_sec=float(DIGEST_ORCH_RPC_TIMEOUT_SEC),
        session_id=req.context.session_id or workflow_id,
        user_id=req.context.user_id,
        finalize=ctx,
    )
    submission = await _submit_compactor_digest_run(
        bus=bus,
        source=source,
        correlation_id=correlation_id,
        brief=brief,
        deadline_at=_compactor_deadline_at(window.window_end),
    )
    return _compactor_submitted_result(
        req=req,
        correlation_id=correlation_id,
        workflow_id=workflow_id,
        display_name="GitHub Compactor",
        submission=submission,
        window_fields={
            "repo": repo,
            "window_label": window_label,
            "window_mode": window.mode,
            "window_start_utc": window.window_start.isoformat(),
            "window_end_utc": window.window_end.isoformat(),
            "merged_pr_count": merged_pr_count,
        },
        coverage=coverage,
    )


async def _finalize_github_compactor(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    ctx: Dict[str, Any],
    digest: GithubCompactorDigestV1,
    durable: CompactorDigestResultV1 | None,
) -> CortexClientResult:
    """Memory card + journal entry + result for a digested (or quiet) GitHub day. Runs inline for a
    quiet day and on the durable run's finalize call; both ids are stable per day, so a replayed
    finalize upserts rather than duplicates."""
    workflow_id = "github_compactor_pass"
    repo = str(ctx.get("repo") or "unknown repo")
    window_label = str(ctx.get("window_label") or "")
    window_mode = str(ctx.get("window_mode") or "rolling")
    merged_pr_count = int(ctx.get("merged_pr_count") or 0)
    lookback_days = int(ctx.get("lookback_days") or DEFAULT_LOOKBACK_DAYS)
    coverage = dict(ctx.get("coverage") or {})
    card_id: str | None = None
    card_persist_skipped_reason: str | None = None

    if merged_pr_count > 0:
        try:
            persisted_card_id = await persist_github_compactor_memory_card(
                digest=digest,
                repo=repo,
                window_label=window_label,
                merged_pr_count=merged_pr_count,
            )
            card_id = str(persisted_card_id) if persisted_card_id is not None else None
        except RuntimeError as exc:
            if "recall_pg_dsn_unavailable" not in str(exc):
                raise
            card_persist_skipped_reason = "recall_pg_dsn_unavailable"
            logger.warning(
                "github_compactor_card_persist_skipped corr=%s reason=%s",
                correlation_id,
                card_persist_skipped_reason,
            )

    draft = JournalEntryDraftV1(
        mode="digest",
        title=digest.journal_title,
        body=digest.journal_body,
    )
    trigger = build_manual_trigger(
        summary=f"GitHub compactor digest for {window_label}",
        source_ref=f"github_compactor_pass:{window_label}:{repo}",
    )
    entry_id = stable_github_compactor_journal_entry_id(
        workflow_id=workflow_id,
        calendar_date=window_label,
        repo=repo,
    )
    write = build_write_payload(
        draft,
        trigger=trigger,
        correlation_id=correlation_id,
        author=str(ctx.get("author") or req.context.user_id or "orion"),
        entry_id=entry_id,
    )
    await _publish_journal_entry_write_or_fail(
        bus=bus,
        source=source,
        correlation_id=correlation_id,
        causality_chain=causality_chain,
        trace=trace,
        workflow_id=workflow_id,
        write=write,
    )

    persisted: List[str] = [f"journal.entry.write.v1:{write.entry_id}"]
    if card_id:
        persisted.insert(0, f"memory_card:{card_id}")

    window_phrase = (
        f"on {ctx.get('calendar_date')} ({ctx.get('timezone_name')})"
        if window_mode == "day"
        else f"in the last {lookback_days} day(s)"
    )
    if merged_pr_count == 0:
        main_result = (
            f"No merged PRs for {repo} {window_phrase}. "
            f"Journal entry {write.entry_id} recorded; repo snapshot card unchanged."
        )
    else:
        main_result = (
            f"Compacted {merged_pr_count} merged PR(s) for {repo}. "
            f"Journal entry {write.entry_id}."
        )
        if card_id:
            main_result = f"{main_result} Memory card {card_id}."

    metadata = _workflow_metadata_base(request=_request_for_metadata(_workflow_request(req)), status="completed")
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "GitHub Compactor",
        "status": "completed",
        "executed": True,
        "subverb": "github_compactor_digest_v1" if merged_pr_count > 0 else "skills.repo.github_recent_prs.v1",
        "persisted": persisted,
        "scheduled": [],
        "main_result": main_result,
        "merged_pr_count": merged_pr_count,
        "lookback_days": lookback_days,
        "repo": repo,
        "window_label": window_label,
        "window_mode": window_mode,
        "window_start_utc": ctx.get("window_start_utc"),
        "window_end_utc": ctx.get("window_end_utc"),
        "total_count": int(coverage.get("total_count") or 0),
        "covered_count": int(coverage.get("covered_count") or 0),
        "input_truncated": bool(coverage.get("input_truncated")),
        "truncated_pr_numbers": list(coverage.get("truncated_pr_numbers") or []),
        "fetch_window_unconfirmed": bool(coverage.get("fetch_window_unconfirmed")),
        "github_pages_fetched": ctx.get("github_pages_fetched"),
        "github_page_cap_hit": bool(ctx.get("github_page_cap_hit")),
        **_digest_run_fields(durable),
        "journal_body_chars": len(digest.journal_body or ""),
        "card_id": card_id,
        "card_summary_preview": digest.card_summary[:200],
        "journal_entry": write.model_dump(mode="json"),
    }
    if card_persist_skipped_reason:
        metadata["workflow"]["card_persist_skipped_reason"] = card_persist_skipped_reason
    return CortexClientResult(
        ok=True,
        mode="brain",
        verb=workflow_id,
        status="success",
        final_text=_workflow_summary_text(
            title="GitHub Compactor",
            status="completed",
            main_result=main_result,
            persisted=persisted,
        ),
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None,
        correlation_id=correlation_id,
        metadata=metadata,
    )


def _chat_window_to_ctx(window_spec: ResolvedChatCompactorWindow) -> Dict[str, Any]:
    return {
        "mode": window_spec.mode,
        "compactor_index": window_spec.compactor_index,
        "window_start": window_spec.window_start.isoformat(),
        "window_end": window_spec.window_end.isoformat(),
        "lookback_seconds": int(window_spec.lookback_seconds),
        "lookback_hours": window_spec.lookback_hours,
        "calendar_date": window_spec.calendar_date,
        "timezone_name": window_spec.timezone_name,
    }


def _chat_window_from_ctx(raw: Dict[str, Any]) -> ResolvedChatCompactorWindow:
    return ResolvedChatCompactorWindow(
        mode=raw["mode"],
        compactor_index=str(raw["compactor_index"]),
        window_start=datetime.fromisoformat(str(raw["window_start"])),
        window_end=datetime.fromisoformat(str(raw["window_end"])),
        lookback_seconds=int(raw["lookback_seconds"]),
        lookback_hours=raw.get("lookback_hours"),
        calendar_date=raw.get("calendar_date"),
        timezone_name=str(raw.get("timezone_name") or "UTC"),
    )


async def _execute_chat_history_compactor_pass(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    call_verb_runtime,
) -> CortexClientResult:
    """Fetch + chunk here; the LLM digest runs as an admitted ``compactor.digest`` durable run,
    which calls back with ``workflow_request.durable_digest`` to finalize (card + journal).
    A quiet window needs no LLM and finalizes inline."""
    workflow_id = "chat_history_compactor_pass"
    durable = _durable_digest_from_request(req, workflow_id)
    if durable is not None:
        return await _finalize_chat_history_compactor(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=trace,
            req=req,
            ctx=dict(durable.finalize),
            digest=ChatHistoryCompactorDigestV1.model_validate(durable.digest),
            durable=durable,
        )
    user_text = (req.context.raw_user_text or req.context.user_message or "").strip()
    request = _workflow_request(req)
    try:
        window_spec = resolve_chat_compactor_window(
            window_mode=str(request.get("window_mode") or "") or None,
            lookback_hours=request.get("lookback_hours"),
            now=datetime.now(timezone.utc),
            user_text=user_text,
            workflow_request=request,
        )
    except ValueError as exc:
        raise WorkflowExecutionError(f"chat_compactor_window_invalid:{exc}") from exc
    md = req.context.metadata if isinstance(req.context.metadata, dict) else {}
    dw_req = DiscussionWindowRequestV1(
        lookback_seconds=int(window_spec.lookback_seconds),
        end_time_utc=window_spec.window_end,
        user_id=None,
        source=None,
        # Every turn in the window, not a trailing slice (digest is embedded
        # verbatim in the daily letter). Hitting the ceiling -> input_truncated.
        max_turns=COMPACTOR_MAX_TURNS,
        require_prompt_and_response=True,
        # "Compact the last N hours" means everything organic in that window, not
        # just the trailing unbroken session — a quiet gap (idle overnight, a burst
        # of workflow triggers) must not wall off real conversation on the other
        # side of it. Contrast journal_discussion_window_pass above, which wants
        # "catch me up on the current session" and keeps the default True.
        contiguous_suffix_only=False,
    )
    skill_args = dw_req.model_dump(mode="json", exclude_none=True)
    skill_client = CortexClientRequest(
        mode="brain",
        route_intent="none",
        verb="skills.chat.discussion_window.v1",
        packs=[],
        options={
            "source": "cortex-orch-workflow",
            "policy_dispatch_only": True,
            "workflow_execution": True,
            "workflow_id": workflow_id,
        },
        recall=RecallDirective(enabled=False, required=False, profile=None),
        context=CortexClientContext(
            messages=[],
            raw_user_text=user_text or "Chat history compactor pass",
            user_message=user_text or "Chat history compactor pass",
            session_id=req.context.session_id or f"chat-history-compactor:{correlation_id}",
            user_id=req.context.user_id,
            trace_id=req.context.trace_id or correlation_id,
            metadata={
                **md,
                "skill_args": skill_args,
                "workflow_subverb": "skills.chat.discussion_window.v1",
                "workflow_id": workflow_id,
            },
        ),
    )
    skill_client.context.metadata.update(
        _workflow_execution_envelope(
            req=skill_client,
            correlation_id=correlation_id,
            workflow_id=workflow_id,
            workflow_subverb="skills.chat.discussion_window.v1",
        )
    )
    verb_result = await call_verb_runtime(
        bus,
        source=source,
        client_request=skill_client,
        correlation_id=_workflow_sub_correlation_id(correlation_id, "discussion_window"),
        causality_chain=causality_chain,
        trace=_ensure_trace(trace, correlation_id=correlation_id, workflow_id=workflow_id),
        timeout_sec=float((skill_client.options or {}).get("timeout_sec", 120.0)),
    )
    if not verb_result.ok:
        raise WorkflowExecutionError(f"discussion_window_skill_failed:{verb_result.error}")
    pl = _extract_result_payload(verb_result)
    md_pl = pl.get("metadata") if isinstance(pl.get("metadata"), dict) else {}
    skill_blob = md_pl.get("skill_result") if isinstance(md_pl.get("skill_result"), dict) else None
    if skill_blob is None:
        skill_blob = pl.get("skill_result") if isinstance(pl.get("skill_result"), dict) else _parse_json_text(pl.get("final_text"))
    if pl.get("ok") is False:
        raise WorkflowExecutionError(f"discussion_window_skill_failed:{pl.get('error') or pl.get('status')}")
    if not isinstance(skill_blob, dict):
        raise WorkflowExecutionError("discussion_window_skill_empty_payload")
    if skill_blob.get("error"):
        raise WorkflowExecutionError(f"discussion_window_skill_error:{skill_blob.get('error')}")
    window = DiscussionWindowResultV1.model_validate(skill_blob)
    window = exclude_workflow_notification_turns(window)

    window_label = window_spec.calendar_date or window_spec.compactor_index
    digest_inputs, coverage = build_chat_history_compactor_digest_inputs(
        window, fetch_limit=COMPACTOR_MAX_TURNS
    )
    quiet = window.turn_count <= 0 or not (window.transcript_text or "").strip()
    ctx: Dict[str, Any] = {
        "window": _chat_window_to_ctx(window_spec),
        "window_label": window_label,
        "turn_count": int(window.turn_count),
        "selection_strategy": window.selection_strategy,
        "coverage": {
            "total_count": int(coverage.get("total_count") or 0),
            "covered_count": int(coverage.get("covered_count") or 0),
            "input_truncated": bool(coverage.get("input_truncated")),
        },
        "author": req.context.user_id or "orion",
        "execution_policy": _compactor_finalize_policy(req, workflow_id),
    }
    if quiet:
        return await _finalize_chat_history_compactor(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=trace,
            req=req,
            ctx=ctx,
            digest=build_quiet_day_chat_digest(window_label=window_label),
            durable=None,
        )
    brief = CompactorDigestRunBriefV1(
        kind="chat",
        workflow_id=workflow_id,
        window_label=window_label,
        inputs=digest_inputs,
        llm_route=DIGEST_LLM_ROUTE,
        timeout_sec=float(DIGEST_ORCH_RPC_TIMEOUT_SEC),
        session_id=req.context.session_id or workflow_id,
        user_id=req.context.user_id,
        finalize=ctx,
    )
    submission = await _submit_compactor_digest_run(
        bus=bus,
        source=source,
        correlation_id=correlation_id,
        brief=brief,
        deadline_at=_compactor_deadline_at(window_spec.window_end),
    )
    return _compactor_submitted_result(
        req=req,
        correlation_id=correlation_id,
        workflow_id=workflow_id,
        display_name="Chat History Compactor",
        submission=submission,
        window_fields={
            "window_label": window_label,
            "compactor_index": window_spec.compactor_index,
            "window_mode": window_spec.mode,
            "lookback_hours": window_spec.lookback_hours,
            "turn_count": int(window.turn_count),
        },
        coverage=coverage,
    )


async def _finalize_chat_history_compactor(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    req: CortexClientRequest,
    ctx: Dict[str, Any],
    digest: ChatHistoryCompactorDigestV1,
    durable: CompactorDigestResultV1 | None,
) -> CortexClientResult:
    """Memory card + journal entry + result for a digested (or quiet) chat window. Runs inline for
    a quiet window and on the durable run's finalize call (stable ids: a replay upserts)."""
    workflow_id = "chat_history_compactor_pass"
    window_spec = _chat_window_from_ctx(dict(ctx.get("window") or {}))
    turn_count = int(ctx.get("turn_count") or 0)
    coverage = dict(ctx.get("coverage") or {})
    quiet = durable is None
    card_id: str | None = None
    card_persist_skipped_reason: str | None = None
    persisted: List[str] = []
    journal_entry: dict | None = None

    if not quiet:
        try:
            persisted_card_id = await persist_chat_history_compactor_memory_card(
                digest=digest,
                window=window_spec,
                turn_count=turn_count,
            )
            card_id = str(persisted_card_id) if persisted_card_id is not None else None
        except Exception as exc:
            # Degrade instead of discarding the digest: the journal write below
            # still records it, and the indexed upsert self-heals on a re-run.
            card_persist_skipped_reason = (
                "recall_pg_dsn_unavailable"
                if "recall_pg_dsn_unavailable" in str(exc)
                else f"card_persist_error:{type(exc).__name__}"
            )
            logger.warning(
                "chat_history_compactor_card_persist_skipped corr=%s reason=%s",
                correlation_id,
                card_persist_skipped_reason,
                exc_info=True,
            )

    # Quiet-window behavior (kept deliberately): a window with no organic turns
    # writes NO journal entry and NO memory card -- only the workflow result
    # records the quiet day. This differs from github_compactor_pass, which does
    # journal its quiet day. Consumers (the daily letter) must treat a missing
    # chat entry for a date as "no Hub chat that day", confirmed by this run's
    # workflow metadata (turn_count=0), not as a failed run.
    if not quiet and (digest.journal_body or "").strip():
        draft = JournalEntryDraftV1(
            mode="digest",
            title=(digest.journal_title or f"Chat digest — {window_spec.compactor_index}")[:120] or "Chat digest",
            body=digest.journal_body,
        )
        entry_id = stable_chat_compactor_journal_entry_id(
            workflow_id=workflow_id,
            compactor_index=window_spec.compactor_index,
        )
        write = build_write_payload(
            draft,
            trigger=build_manual_trigger(
                summary=f"Chat history compactor {window_spec.compactor_index}",
                source_ref=f"chat_history_compactor_pass:{window_spec.compactor_index}",
            ),
            correlation_id=correlation_id,
            author=str(ctx.get("author") or req.context.user_id or "orion"),
            entry_id=entry_id,
        )
        await _publish_journal_entry_write_or_fail(
            bus=bus,
            source=source,
            correlation_id=correlation_id,
            causality_chain=causality_chain,
            trace=trace,
            workflow_id=workflow_id,
            write=write,
        )
        persisted.append(f"journal.entry.write.v1:{write.entry_id}")
        journal_entry = write.model_dump(mode="json")

    if card_id:
        persisted.insert(0, f"memory_card:{card_id}")

    if quiet:
        main_result = (
            f"No Hub chat turns for {window_spec.compactor_index}. "
            "Indexed chat digest card and journal entry skipped."
        )
    else:
        main_result = f"Compacted {turn_count} chat turn(s) for {window_spec.compactor_index}."
        if digest.card_summary:
            main_result = f"{main_result}\n\n{digest.card_summary}"
        if journal_entry:
            main_result = f"{main_result}\n\nJournal entry {journal_entry.get('entry_id')}."
        if card_id:
            main_result = f"{main_result} Memory card {card_id}."

    metadata = _workflow_metadata_base(request=_request_for_metadata(_workflow_request(req)), status="completed")
    metadata["workflow"] = {
        "workflow_id": workflow_id,
        "display_name": "Chat History Compactor",
        "status": "completed",
        "executed": True,
        "subverb": (
            "skills.chat.discussion_window.v1" if quiet else "chat_history_compactor_digest_v1"
        ),
        "persisted": persisted,
        "scheduled": [],
        "main_result": main_result,
        "turn_count": turn_count,
        "compactor_index": window_spec.compactor_index,
        "card_id": card_id,
        "card_summary_preview": digest.card_summary[:200],
        **_digest_run_fields(durable),
        "total_count": int(coverage.get("total_count") or 0),
        "covered_count": int(coverage.get("covered_count") or 0),
        "input_truncated": bool(coverage.get("input_truncated")),
        "journal_body_chars": len(digest.journal_body or "") if not quiet else 0,
        "window_mode": window_spec.mode,
        "lookback_hours": window_spec.lookback_hours,
        "selection_strategy": ctx.get("selection_strategy"),
    }
    if journal_entry is not None:
        metadata["workflow"]["journal_entry"] = journal_entry
    if card_persist_skipped_reason:
        metadata["workflow"]["card_persist_skipped_reason"] = card_persist_skipped_reason
    return CortexClientResult(
        ok=True,
        mode="brain",
        verb=workflow_id,
        status="success",
        final_text=_workflow_summary_text(
            title="Chat History Compactor",
            status="completed",
            main_result=main_result,
            persisted=persisted,
        ),
        memory_used=False,
        recall_debug={},
        steps=[],
        error=None,
        correlation_id=correlation_id,
        metadata=metadata,
    )


async def execute_chat_workflow(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    req: CortexClientRequest,
    correlation_id: str,
    causality_chain: list | None,
    trace: dict | None,
    call_verb_runtime,
) -> CortexClientResult:
    request = _workflow_request(req)
    workflow_id = str(request.get("workflow_id") or "").strip()
    definition = get_workflow_definition(workflow_id)
    if definition is None:
        raise WorkflowExecutionError(f"unknown_workflow:{workflow_id or 'missing'}")

    policy = _execution_policy(req, workflow_id)
    logger.info("workflow_requested corr=%s workflow_id=%s alias=%s session_id=%s mode=%s notify_on=%s", correlation_id, workflow_id, request.get("matched_alias"), req.context.session_id, policy.invocation_mode, policy.notify_on)
    logger.info(
        "workflow_path_decision corr=%s workflow_id=%s invocation_mode=%s schedule_kind=%s",
        correlation_id,
        workflow_id,
        policy.invocation_mode,
        policy.schedule.kind if policy.schedule else None,
    )
    if policy.invocation_mode == "scheduled":
        logger.info("workflow_scheduled corr=%s workflow_id=%s schedule=%s", correlation_id, workflow_id, policy.schedule.model_dump(mode="json") if policy.schedule else {})
        return await _schedule_workflow_dispatch(
            bus=bus,
            source=source,
            req=req,
            correlation_id=correlation_id,
            workflow_request=request,
            policy=policy,
        )
    logger.info("workflow_started corr=%s workflow_id=%s", correlation_id, workflow_id)
    try:
        if workflow_id == "dream_cycle":
            result = await _execute_dream_cycle(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                req=req,
                call_verb_runtime=call_verb_runtime,
            )
        elif workflow_id == "journal_pass":
            result = await _execute_journal_pass(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                req=req,
                call_verb_runtime=call_verb_runtime,
            )
        elif workflow_id == "journal_discussion_window_pass":
            result = await _execute_journal_discussion_window_pass(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                req=req,
                call_verb_runtime=call_verb_runtime,
            )
        elif workflow_id == "self_review":
            result = await _execute_self_review(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                req=req,
            )
        elif workflow_id == "pr_review_claim":
            result = await _execute_pr_review_claim(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                req=req,
            )
        elif workflow_id == "concept_induction_pass":
            result = await _execute_concept_induction_pass(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                req=req,
                call_verb_runtime=call_verb_runtime,
            )
        elif workflow_id == "github_compactor_pass":
            result = await _execute_github_compactor_pass(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                req=req,
                call_verb_runtime=call_verb_runtime,
            )
        elif workflow_id == "chat_history_compactor_pass":
            result = await _execute_chat_history_compactor_pass(
                bus=bus,
                source=source,
                correlation_id=correlation_id,
                causality_chain=causality_chain,
                trace=trace,
                req=req,
                call_verb_runtime=call_verb_runtime,
            )
        else:
            raise WorkflowExecutionError(f"unimplemented_workflow:{workflow_id}")
    except Exception as exc:
        logger.exception("workflow_failed corr=%s workflow_id=%s", correlation_id, workflow_id)
        finalize_retry = DURABLE_DIGEST_KEY in request
        logger.info(
            "workflow_execution_truth %s",
            json.dumps(
                {
                    "correlation_id": correlation_id,
                    "workflow_id": workflow_id,
                    "executed": False,
                    "persisted": False,
                    "persistence_kind": [],
                },
                sort_keys=True,
                default=str,
            ),
        )
        if finalize_retry:
            # A durable run's finalize call failed: the durable driver retries it (bounded), so a
            # notice per try would spam. The run's terminal failure is reported once, by
            # orion-actions when it settles the schedule run.
            raise
        await _emit_workflow_notify(
            source=source,
            req=req,
            workflow_id=workflow_id,
            workflow_name=definition.display_name,
            correlation_id=correlation_id,
            ok=False,
            final_text="Workflow failed before completion.",
            notify_on=policy.notify_on,
            recipient_group=policy.recipient_group,
            execution_source="immediate",
            error=str(exc),
        )
        raise
    submitted = ((result.metadata or {}).get("workflow") or {}).get("durable_run") if isinstance(result.metadata, dict) else None
    if submitted:
        # Handed to a durable run (compactor.digest). Accepted: it has not finished, and its
        # finalize call re-enters this function with the real result and notifies then. Receipt
        # "completed": that finalize already notified -- a second notice would duplicate it.
        logger.info("workflow_durable_submitted corr=%s workflow_id=%s status=%s",
                    correlation_id, workflow_id, result.status)
    else:
        await _emit_workflow_notify(
            source=source,
            req=req,
            workflow_id=workflow_id,
            workflow_name=definition.display_name,
            correlation_id=correlation_id,
            ok=result.ok,
            final_text=result.final_text or "",
            notify_on=policy.notify_on,
            recipient_group=policy.recipient_group,
            execution_source="immediate",
        )
    logger.info("workflow_completed corr=%s workflow_id=%s ok=%s", correlation_id, workflow_id, result.ok)
    workflow_meta = (result.metadata or {}).get("workflow") if isinstance(result.metadata, dict) else {}
    usefulness = _shape_workflow_result_summary(workflow_meta=workflow_meta if isinstance(workflow_meta, dict) else {}, result=result)
    logger.info(
        "workflow_result_usefulness %s",
        json.dumps(
            {
                "correlation_id": correlation_id,
                "workflow_id": workflow_id,
                **usefulness,
            },
            sort_keys=True,
            default=str,
        ),
    )
    logger.info(
        "workflow_execution_truth %s",
        json.dumps(
            {
                "correlation_id": correlation_id,
                "workflow_id": workflow_id,
                "executed": bool((workflow_meta or {}).get("executed", True)),
                "persisted": bool((workflow_meta or {}).get("persisted")),
                "persistence_kind": (workflow_meta or {}).get("persisted") or [],
            },
            sort_keys=True,
            default=str,
        ),
    )
    logger.info(
        "workflow_response_shape corr=%s workflow_id=%s status=%s scheduled_count=%s persisted_count=%s",
        correlation_id,
        workflow_id,
        (result.metadata.get("workflow") or {}).get("status") if isinstance(result.metadata, dict) else None,
        len(((result.metadata.get("workflow") or {}).get("scheduled") or [])) if isinstance(result.metadata, dict) else 0,
        len(((result.metadata.get("workflow") or {}).get("persisted") or [])) if isinstance(result.metadata, dict) else 0,
    )
    return result
