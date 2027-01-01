from __future__ import annotations

import asyncio
import logging
import os
import time
import weakref
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import UUID, uuid4

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.not_kept import from_here_on, handling, nothing_is_kept
from orion.common_ground.fence import FENCED_RUN_REQUEST_CHANNEL, fence_run_request, fenced_cortex_client, is_fenced
from orion.common_ground.keep_nothing import quiet, quiet_cortex_client
from orion.common_ground.prompt import door_lines
from orion.core.bus.resilience import run_subscription
from orion.fcc import interject
from orion.harness.cortex_client import HarnessCortexClient
from orion.observability.otel_ids import valid_span_id, valid_trace_id
from orion.observability.turn_span import motor_span
from orion.harness.cut_short import (
    FCC_CONTEXT_CEILING_ERROR_CODE,
    GOVERNOR_RESTART_CUT_CODE,
    LEGACY_FCC_CONTEXT_CEILING_ERROR_CODE,
    ensure_cut_short_marked,
    is_cut_short_code,
)
from orion.harness.claim_gate import gate_correction_claims, gate_focus_claims
from orion.harness.finalize import (
    DEFAULT_FINALIZE_INTERLOCUTOR,
    HarnessFinalizeFailedError,
    draft_preview_display_text,
    draft_preview_hold_reason,
    emit_post_turn_closure,
    run_harness_finalize_chain,
)
from orion.harness.grammar_emit import (
    HarnessGrammarCollector,
    build_harness_grammar_events,
    build_harness_grammar_finalize_events,
    publish_harness_lifecycle_grammar,
)
from orion.harness.lived_names import (
    load_turn_aliases, name_check_trace, reply_aliases, rewrite_reply, rewrite_request,
)
from orion.harness.repair import map_repair_pressure_contract
from orion.harness.runner import (
    HarnessRunner,
    _record_recall_gate_from_debug,
    stance_contract_artifact_fields,
)
from orion.harness.session_resume import continuation_record, stored_continuation
from orion.harness.step_stream import publish_harness_run_draft_preview
from orion.harness.stop_reason import GOVERNOR_RESTART, turn_stop_reason
from orion.harness.substrate_client import HarnessSubstrateClient
from orion.llm.routes import DEEP_THINKER_ROUTE, turn_route_for_model_label
from orion.schemas.harness_finalize import FIRST_REPLY_MAX_CHARS, HarnessInterjectionV1, HarnessRunRequestV1, HarnessRunV1

from . import feeling_offers
from .not_kept_turns import was_told
from .settings import settings

logger = logging.getLogger("orion-harness-governor.bus")


class SubstrateAppraisalUnavailableError(Exception):
    """Substrate finalize-appraisal RPC timed out (infra outage, not a content failure)."""


class FinalizeReplyDeadlineError(Exception):
    """The caller's reply budget (``HarnessRunRequestV1.reply_budget_sec``) ran out before
    finalize could finish. Caught by the generic ``except Exception`` path (not
    HarnessFinalizeFailedError: the chain was cancelled, so its own failure artifacts and any
    partial appraisal/reflection are not emitted -- the log line and ``grounding_status`` are
    the trace), which replies with ``draft_text`` while the caller is still waiting -- and, for a held curiosity turn,
    while the run still holds its GPU (run a153451fe423 finalized after the hold was gone)."""


def without_waited_time(request: HarnessRunRequestV1, waited_sec: float) -> HarnessRunRequestV1:
    """The motor's limit less the time the request waited for its lane, when the caller stops waiting at a fixed time
    (``reply_budget_sec``). Otherwise a turn that waited thinks it has time its caller no longer gives it."""
    limit = getattr(request, "inference_timeout_sec", None)
    if waited_sec < 1.0 or limit is None or getattr(request, "reply_budget_sec", None) is None:
        return request
    return request.model_copy(update={"inference_timeout_sec": max(1.0, float(limit) - waited_sec)})


def finalize_seconds_left(request: HarnessRunRequestV1, received_monotonic: float) -> float | None:
    """Seconds left of the caller's reply budget, or None when the request set none."""
    budget = getattr(request, "reply_budget_sec", None)
    if budget is None:
        return None
    return float(budget) - (time.monotonic() - received_monotonic)


async def run_bounded_finalize(awaitable: Any, seconds_left: float | None) -> Any:
    """Await the finalize chain within ``seconds_left``; FinalizeReplyDeadlineError past it.
    Only the budget's own expiry is renamed: a TimeoutError raised inside the chain
    (an RPC's own timeout) propagates unchanged."""
    if seconds_left is None:
        return await awaitable
    if seconds_left <= 0:
        if asyncio.iscoroutine(awaitable):
            awaitable.close()
        raise FinalizeReplyDeadlineError("finalize_reply_deadline: no time left after the motor")
    try:
        async with asyncio.timeout(seconds_left) as cm:
            return await awaitable
    except TimeoutError:
        if cm.expired():
            raise FinalizeReplyDeadlineError(
                f"finalize_reply_deadline: finalize cut after {seconds_left:.0f}s"
            ) from None
        raise


# User-facing text for a degraded turn -- deliberately generic. The real exception
# (bus channel name + correlation id) is logged for operators only; this constant is
# what flows into HarnessRunV1.finalize_degraded_reason and the turn_degraded frame
# rendered directly in the chat UI.
_SUBSTRATE_UNAVAILABLE_USER_REASON = "substrate appraisal unavailable (RPC timeout)"

# FCC motor error codes that mean the motor's own deadline killed the subprocess
# (orion/harness/fcc_motor.py run_fcc_turn: whole-turn timeout or per-step stall).
_FCC_TIMEOUT_CODES = frozenset({"fcc_timeout", "fcc_stream_stalled"})
# Codes raised before any subprocess round trip happened -- not transport latency.
# A call the GPU pool refused is no round trip of the lane either: it would teach the baseline a speed no answer has.
_FCC_PRESPAWN_CODES = frozenset({"fcc_bad_model_label", "fcc_lane_context_too_small", "fcc_spawn_failed", "gpu_pool_unavailable"})
# The motor's own output guards killing a still-working stream (orion/harness/fcc_motor.py):
# the elapsed time is truncated by a content limit, neither a round trip nor a
# deadline -- recording it either way would bias the baseline.
# `fcc_draft_length_ceiling_exceeded` is the pre-2026-10-02 name of
# `fcc_context_ceiling_exceeded`; kept so a mixed-version deploy stays excluded.
_FCC_SELF_KILL_CODES = frozenset(
    {"fcc_stream_line_limit", FCC_CONTEXT_CEILING_ERROR_CODE, LEGACY_FCC_CONTEXT_CEILING_ERROR_CODE,
     interject.LATE_CUT_ERROR_CODE}
)


INTERRUPTED_RESUMABLE = "interrupted_resumable"
# All cut turns together get this long to tell their callers.
CUT_REPLY_BUDGET_SEC = 5.0
# Turn tasks whose reply is already out, so a restart never sends a second one.
_replied_tasks: "weakref.WeakSet[asyncio.Task]" = weakref.WeakSet()


def _gate_claims(text: str | None, motor: Any, corr: str) -> str | None:
    """Every text that can reach a reader passes this: a correction_id the turn's
    `record_correction` calls did not return (or a focus_id its `queue_curiosity_focus`
    calls did not return) is replaced and the reply says so
    (orion/harness/claim_gate.py). Returns None for None so it is safe on optional fields."""
    if text is None:
        return None
    results = tuple(getattr(motor, "correction_results", ()) or ())
    gate = gate_correction_claims(text, results)
    if gate.changed:
        logger.warning(
            "harness_unverified_correction_claim corr=%s ids=%s correction_results=%s",
            corr, ",".join(gate.unverified_ids), len(results),
        )
    focus_results = tuple(getattr(motor, "focus_results", ()) or ())
    focus_gate = gate_focus_claims(gate.text, focus_results)
    if focus_gate.changed:
        logger.warning(
            "harness_unverified_focus_claim corr=%s ids=%s focus_results=%s",
            corr, ",".join(focus_gate.unverified_ids), len(focus_results),
        )
    # Epic 1b: a former name spoken as a living name becomes the current name the records hold
    # (orion/harness/lived_names.py). The aliases ride on the motor result for this turn.
    text, name_hits = rewrite_reply(focus_gate.text, list(getattr(motor, "name_aliases", None) or ()))
    if name_hits:
        logger.info("harness_lived_name_rewritten corr=%s names=%s", corr,
                    ",".join(f"{h['former']}->{h['current']}x{h['count']}" for h in name_hits))
    return text


def interrupted_for_resume(request: HarnessRunRequestV1, motor: Any) -> bool:
    """A durable turn the motor's process lost to an outside signal (a cancel's
    SIGKILL, a restart, an OOM kill): negative exit code, not one of the motor's
    own cut-short kills. Its draft stops wherever the process was, so finalizing
    it would speak a half-finished thought as Orion's answer. The caller instead
    gets a failure and retries under the same `resume_key`, which picks the
    `claude` session back up (orion/harness/session_resume.py)."""
    if not getattr(request, "resume_key", None):
        return False
    exit_code = getattr(motor, "exit_code", None)
    if not isinstance(exit_code, int) or exit_code >= 0:
        return False
    code = str(getattr(motor, "grounding_status", "") or "")
    # The draft behind a late message's cut is the whole answer from before it: said now, not worked out again.
    return code != interject.LATE_CUT_ERROR_CODE and not is_cut_short_code(code)


def fcc_hop_key(serving_role: str | None, fcc_route: str | None = None, fcc_backend: str | None = None) -> str:
    """RPC-health hop key for the FCC motor leg (orion/core/bus/rpc_health.py conventions).

    - ``fcc:<role>``: the turn held a GPU pool lease (a durable run's hold), so every call ran on
      that granted role -- ``fcc:agent``, ``fcc:agent-gpu2``, ``fcc:chat``.
    - ``fcc:route:<route>``: no hold. Each call was placed by the pool on its own and the harness
      never sees those grants, so only the requested gateway route is known. The ``route:`` prefix
      keeps "asked for agent" from sharing a baseline with "ran on agent".
    - ``fcc:backend:<backend>``: a non-pool backend (e.g. ``MODEL_HAIKU`` -> ``nvidia_nim``), a
      remote API with its own latency population.
    - ``fcc:unknown``: none is known.

    Replaces ``fcc:<served_model>`` (retired 2026-09-29): the model name the CLI echoed split one
    lane into several keys whenever the pool spilled a call to another card, and also minted
    junk keys such as ``fcc:<synthetic>`` (the CLI's own label for a message it made up itself,
    e.g. an API error). Cardinality is now bounded by config/gpu_pool.yaml's roles + routes.
    Spec: docs/superpowers/specs/2026-09-24-gpu-pool-design.md, reader impacts item 2."""
    role = str(serving_role or "").strip()
    if role:
        return f"fcc:{role}"
    route = str(fcc_route or "").strip()
    if route:
        return f"fcc:route:{route}"
    backend = str(fcc_backend or "").strip()
    if backend:
        return f"fcc:backend:{backend}"
    return "fcc:unknown"


def record_fcc_hop(bus: Any, motor: Any) -> None:
    """Record the FCC motor leg of one run on ``bus`` (the dispatch bus the RPC-health
    publisher drains) as hop ``fcc_hop_key(motor.serving_role, motor.fcc_route)``.

    Measures ``fcc_elapsed_sec`` -- the motor leg's wall time (placement probe, prior
    tool-fetch read, the claude subprocess, lifecycle grammar publish), not the bare
    subprocess. Success on a normal exit (any exit code >= 0, the round trip completed),
    timeout on the motor's own timeout-kill. Skipped: no elapsed time, pre-spawn refusal,
    MCP preflight failure, the motor's own output-limit kills, and signal kills
    (negative exit code, e.g. a Hub cancel's SIGKILL -- the runner carries that exit code
    from the fcc_nonzero_exit error event).

    The key is known before the subprocess starts (the hold's role, else the requested
    route), so a run that stalls before its first assistant event keys the same as its
    successes. Never raises."""
    try:
        elapsed_sec = getattr(motor, "fcc_elapsed_sec", None)
        if elapsed_sec is None:
            return
        code = str(getattr(motor, "grounding_status", "") or "")
        hop = fcc_hop_key(
            getattr(motor, "serving_role", None),
            getattr(motor, "fcc_route", None),
            getattr(motor, "fcc_backend", None),
        )
        elapsed_ms = float(elapsed_sec) * 1000.0
        if code in _FCC_TIMEOUT_CODES:
            bus.record_hop_timeout(hop, elapsed_ms)
            return
        if code in _FCC_PRESPAWN_CODES or code in _FCC_SELF_KILL_CODES or code.startswith("fcc_mcp_"):
            return
        exit_code = getattr(motor, "exit_code", None)
        if isinstance(exit_code, int) and exit_code < 0:
            return
        bus.record_hop_success(hop, elapsed_ms)
    except Exception:
        logger.debug("fcc_hop_record_failed", exc_info=True)


def _source() -> ServiceRef:
    return ServiceRef(
        name=settings.service_name,
        node=settings.node_name,
        version=settings.service_version,
    )


def _envelope_correlation_id(raw: str | None) -> UUID:
    if raw:
        try:
            return UUID(str(raw))
        except ValueError:
            pass
    return uuid4()


def validate_harness_run_request(request: HarnessRunRequestV1) -> str | None:
    """Return a refusal reason when the motor must not run; None when eligible."""
    thought = request.thought_event
    if thought.disposition == "refuse":
        return "thought_refused"
    if thought.disposition == "defer":
        return "thought_deferred"
    return None


def _grammar_event_ids(receipts: list[Any]) -> list[str]:
    return [r.grammar_event_id for r in receipts if getattr(r, "grammar_event_id", None)]


def _new_harness_grammar_collector(*, correlation_id: str, mode: str = "orion") -> HarnessGrammarCollector:
    return HarnessGrammarCollector(
        node_name=settings.node_name,
        correlation_id=correlation_id,
        observed_at=datetime.now(timezone.utc),
        mode=mode,
    )


async def _publish_harness_lifecycle(
    bus: OrionBusAsync,
    *,
    collector: HarnessGrammarCollector,
) -> None:
    try:
        await publish_harness_lifecycle_grammar(
            bus,
            channel=settings.channel_grammar_event,
            events=build_harness_grammar_events(collector),
        )
    except Exception:
        logger.warning(
            "harness lifecycle grammar publish failed corr=%s",
            collector.correlation_id,
            exc_info=True,
        )


async def _emit_refused_lifecycle_grammar(
    bus: OrionBusAsync,
    *,
    correlation_id: str,
    recall_debug: dict[str, Any] | None,
    mode: str = "orion",
) -> None:
    collector = _new_harness_grammar_collector(correlation_id=correlation_id, mode=mode)
    collector.record_request_received()
    collector.record_plan_started(step_count=0)
    _record_recall_gate_from_debug(collector, recall_debug)
    collector.record_result_assembled(
        status="refused",
        final_text_present=False,
        step_count=0,
        grammar_receipt_count=0,
        reflection_ran=False,
        quick_lane_skipped_5b=True,
        compliance_verdict="refused",
    )
    collector.record_result_emitted(reply_present=True, status="refused")
    await _publish_harness_lifecycle(bus, collector=collector)


async def _emit_finalize_lifecycle_grammar(
    bus: OrionBusAsync,
    *,
    collector: HarnessGrammarCollector,
    step_count: int,
    grammar_receipt_count: int,
    reflection_ran: bool,
    quick_lane_skipped_5b: bool,
    final_text_present: bool,
    status: str,
    compliance_verdict: str = "unknown",
    step_char_sum: int = 0,
    step_char_max: int = 0,
    tool_failure_streak_max: int = 0,
    reasoning_output_tokens: int = 0,
    context_gathering_step_count: int = 0,
    execution_step_count: int = 0,
    emit_result: bool = True,
) -> None:
    # record_result_assembled() is idempotent per atom_id (same collector -> same
    # deterministic atom_id), so this call REPLACES the motor's own earlier lifecycle
    # publish for this correlation_id -- callers must re-pass the real
    # compliance_verdict/verbosity/streak values (from HarnessMotorResult) here, not
    # rely on the motor-side publish having already recorded them. See
    # HarnessMotorResult's field comments in orion/harness/runner.py.
    collector.record_result_assembled(
        status=status,
        final_text_present=final_text_present,
        step_count=step_count,
        grammar_receipt_count=grammar_receipt_count,
        reflection_ran=reflection_ran,
        quick_lane_skipped_5b=quick_lane_skipped_5b,
        compliance_verdict=compliance_verdict,
        step_char_sum=step_char_sum,
        step_char_max=step_char_max,
        tool_failure_streak_max=tool_failure_streak_max,
        reasoning_output_tokens=reasoning_output_tokens,
        context_gathering_step_count=context_gathering_step_count,
        execution_step_count=execution_step_count,
    )
    if emit_result:
        collector.record_result_emitted(reply_present=True, status=status)
    await publish_harness_lifecycle_grammar(
        bus,
        channel=settings.channel_grammar_event,
        events=build_harness_grammar_finalize_events(collector),
    )


def _recall_fields_from_thought(thought: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Derive Hub inspect-modal recall fields from the PCR-sourced grounding capsule.

    Returns (recall_debug, memory_digest). Returns (None, None) when there is no capsule or
    no actual recalled content, so the modal Recall tab stays empty rather than a hollow shell
    (no empty-shell cognition)."""
    capsule = getattr(thought, "grounding_capsule", None)
    if capsule is None:
        return None, None
    memory_digest = capsule.memory_digest or capsule.continuity_digest
    if not (memory_digest or capsule.belief_digest):
        return None, None
    provenance = capsule.provenance or {}
    recall_debug = {
        "source": "pcr_phase3",
        "pcr_ran": bool(provenance.get("pcr_ran")),
        "continuity_digest": capsule.continuity_digest,
        "belief_digest": capsule.belief_digest,
        "memory_digest": capsule.memory_digest,
    }
    # Epic 4: continuity thread authorship + self-echo bound, measured where recall composed it.
    authorship = provenance.get("continuity_authorship")
    if isinstance(authorship, dict):
        recall_debug["continuity_authorship"] = authorship
        if "not_measured" in (authorship.get("block_holds") or []) and str(capsule.continuity_digest or "").strip():
            # Recall stamped the block but nobody measured who wrote its text (Orion r1 q2 on
            # PR #4810): the same alarm as a lost stamp, so it is counted on the same rail.
            recall_debug["continuity_authorship_missing"] = True
            logger.warning(
                "continuity_authorship_missing corr_id=%s continuity_chars=%s reason=not_measured",
                getattr(thought, "correlation_id", None),
                len(str(capsule.continuity_digest or "")),
            )
    elif str(capsule.continuity_digest or "").strip() and not provenance.get("pcr_ran"):
        # The bound and its stamp run only inside PCR recall (recall worker: RECALL_PCR_ENABLED
        # and the continuity phase). A thread without pcr_ran came from a path with no bound at
        # all: a different alarm from a lost stamp, so it gets its own flag (Orion r3 on PR #4741, q3).
        recall_debug["continuity_without_pcr"] = True
        logger.warning(
            "continuity_without_pcr corr_id=%s continuity_chars=%s",
            getattr(thought, "correlation_id", None),
            len(str(capsule.continuity_digest or "")),
        )
    elif str(capsule.continuity_digest or "").strip():
        # A continuity thread reached the prompt with no record of who wrote it. That is how the
        # PR #4679 deploy went dark for hours (recall sent the stamp on diagnostic replies only).
        # Loud on two rails: a warning log, and a flag in run_artifact a query can count.
        recall_debug["continuity_authorship_missing"] = True
        logger.warning(
            "continuity_authorship_missing corr_id=%s continuity_chars=%s",
            getattr(thought, "correlation_id", None),
            len(str(capsule.continuity_digest or "")),
        )
    return recall_debug, memory_digest


async def _maybe_publish_draft_preview(
    bus: Any,
    request: HarnessRunRequestV1,
    motor: Any,
    *,
    repair_overlay: Any,
    corr: str,
    received_monotonic: float,
) -> tuple[str | None, str | None]:
    """Draft-first display (spec L8): publish the grounded draft before the judge.

    Returns (published_text, held_reason). Both None when the caller did not
    ask. Best-effort: a publish failure costs the early display, never the turn.
    """
    if not getattr(request, "draft_preview", False):
        return None, None
    held = draft_preview_hold_reason(
        thought=request.thought_event,
        repair_overlay=repair_overlay,
        preserve_structured_output=bool(request.reading_only),
        cut_short=bool(getattr(motor, "cut_short_reason", None)),
    )
    if held is not None:
        logger.info("harness_draft_preview_held corr=%s reason=%s", corr, held)
        return None, held
    text = _gate_claims(draft_preview_display_text(motor.draft_text, motor.reading_receipts), motor, corr)
    if not text.strip():
        return None, "empty_draft"
    try:
        await publish_harness_run_draft_preview(
            bus,
            correlation_id=corr,
            text=text,
            channel=settings.channel_harness_run_draft_preview,
            source_name=settings.service_name,
        )
    except Exception:  # noqa: BLE001 -- display is optional; the judge still runs
        logger.warning("harness_draft_preview_publish_failed corr=%s", corr, exc_info=True)
        return None, "publish_failed"
    logger.info(
        "harness_draft_preview_published corr=%s chars=%s since_request_ms=%.0f",
        corr,
        len(text),
        (time.monotonic() - received_monotonic) * 1000.0,
    )
    return text, None


def _hydrated_definition_kwargs(motor: Any) -> dict[str, Any]:
    """The definition the motor's prompt was built under, or nothing.

    Copied onto HarnessRunV1 so harness_turn_trace.run_artifact names the entry
    the turn hydrated. A refusal before the motor has no stamp."""
    entry = getattr(motor, "self_definition_entry_id", None)
    version = getattr(motor, "self_definition_hydrated_version", None)
    out: dict[str, Any] = {}
    if isinstance(entry, str) and entry.strip():
        out["self_definition_entry_id"] = entry.strip()
    if isinstance(version, int) and not isinstance(version, bool):
        out["self_definition_hydrated_version"] = version
    for key in ("self_definition_status", "self_definition_read_error"):
        value = getattr(motor, key, None)
        if isinstance(value, str) and value.strip():
            out[key] = value.strip()
    # Same spread as the definition stamp: every motor-backed HarnessRunV1 copies
    # this helper. A second call site is how a field gets left off one path.
    # The cut reply does not use this helper. When that request has a resume_key
    # it writes its own record, with the key and no CLI ids.
    kept = stored_continuation(getattr(motor, "session_continuation", None))
    if kept is not None:
        out["session_continuation"] = kept
    cap = getattr(motor, "reply_cap", None)
    if isinstance(cap, dict) and cap:
        out["reply_cap"] = dict(cap)
    return out


def _finalize_notes(request: Any) -> str | None:
    """What the finalize judge is told the motor saw: the Prime block (living Prime Part 1) first, so
    the judge's notes clip (FINALIZE_SITUATION_NOTES_MAX_CHARS) can never cut it, then the Situation block. Without the Prime
    block a correct "I'm holding X [prime_concern:..]" would read as ungrounded to the judge."""
    parts = [p for p in (getattr(request, "prime_block", None), request.situation_prompt_fragment,
                         *door_lines(getattr(request, "at_the_door", None) if is_fenced(getattr(request, "listener", None)) else None)) if p]
    return "\n\n".join(parts) if parts else None


async def handle_harness_run_request(
    bus: OrionBusAsync,
    request: HarnessRunRequestV1,
    *,
    reply_to: str,
    correlation_id: str | None = None,
    causality_chain: list[str] | None = None,
    runner: HarnessRunner | None = None,
    cortex_client: HarnessCortexClient | None = None,
    substrate_client: HarnessSubstrateClient | None = None,
    otel_trace_id: str | None = None,
    otel_span_id: str | None = None,
    received_monotonic: float | None = None,
) -> HarnessRunV1:
    """Orion capability: governor saga for one unified-turn run.

    Joins the motor to finalization: validates or refuses the request, runs
    the HarnessRunner motor, then the 5a/5b/5c finalize chain, and replies
    with HarnessRunV1 over bus RPC while publishing the run artifact. The
    reply and artifact are emitted even when the motor or a finalize phase
    fails — finalize_ran and compliance_verdict mark how far the run got.

    Runtime evidence: HarnessRunV1 on the RPC reply and run-artifact channels
    plus lifecycle grammar events. Start here when Hub received nothing back,
    or an error frame whose failing phase is unclear.
    """
    # From when the request arrived, not from when its lane let it start: the caller's budgets run from there.
    received_monotonic = time.monotonic() if received_monotonic is None else received_monotonic
    request = without_waited_time(request, time.monotonic() - received_monotonic)
    corr = correlation_id or request.correlation_id or str(uuid4())
    causality = list(causality_chain or [])
    fenced = is_fenced(request.listener)
    if fenced:
        request = fence_run_request(request, request.listener, gate="governor")
    # Asked again at every record: "Don't keep" can be pressed while this runs (app/not_kept_turns.py).
    unkept = _keeps_nothing(request)
    from_here_on(unkept)
    # The step records go on: Hub reads them as a sign of life, and they hold no words (orion/harness/runner.py).
    bus = quiet(bus, answers=frozenset({reply_to, settings.channel_harness_run_step}), when=unkept)
    recall_debug, memory_digest = _recall_fields_from_thought(request.thought_event)

    refusal = validate_harness_run_request(request)
    if refusal is not None:
        run = HarnessRunV1(
            correlation_id=corr,
            final_text=None,
            finalize_ran=False,
            step_count=0,
            compliance_verdict="refused",
            grounding_status=refusal,
            recall_debug=recall_debug,
            memory_digest=memory_digest,
        )
        await _emit_refused_lifecycle_grammar(
            bus,
            correlation_id=corr,
            recall_debug=recall_debug,
            mode=str(getattr(request, "mode", None) or "orion").strip().lower(),
        )
        await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                                  workflow=request.workflow, request=request)
        return run

    repair_overlay = map_repair_pressure_contract(request.repair_pressure_contract)
    motor_runner = runner or HarnessRunner(
        bus,
        grammar_channel=settings.channel_grammar_event,
        step_channel=settings.channel_harness_run_step,
        fcc_timeout_sec=settings.fcc_timeout_sec,
        node_name=settings.node_name,
    )
    bound_trace_id = valid_trace_id(otel_trace_id)
    bound_span_id = valid_span_id(otel_span_id)
    cortex = cortex_client or HarnessCortexClient(
        bus,
        request_channel=settings.channel_cortex_exec_request,
        result_prefix=settings.channel_cortex_exec_result_prefix,
        source_name=settings.service_name,
        timeout_sec=settings.finalize_reflect_timeout_sec,
        response_repair_timeout_sec=settings.response_repair_timeout_sec,
        otel_trace_id=bound_trace_id,
    )
    if cortex_client is not None and hasattr(cortex, "otel_trace_id"):
        cortex.otel_trace_id = bound_trace_id
    cortex = quiet_cortex_client(cortex, when=unkept)
    substrate = substrate_client or HarnessSubstrateClient(
        bus,
        request_channel=settings.channel_finalize_appraisal_request,
        result_prefix=settings.channel_finalize_appraisal_result_prefix,
        source_name=settings.service_name,
        timeout_sec=settings.substrate_finalize_timeout_sec,
    )

    # Epic 1b: the record-derived current names, applied to the memory the motor reads (here: digests,
    # core pages, relationship/identity bullets, lived answers, the queued focus question) and to the
    # reply that leaves through _gate_claims. Traced on run_artifact.lived_name_check.
    name_aliases, name_status = await load_turn_aliases()
    request, digest_name_hits = rewrite_request(request, name_aliases)
    # Turn-end review (issue #4769): the Stop hook's per-turn record, written before the motor starts.
    # Skipped for wonder sittings (section 9: no prompt or reply words leave wonder_turn).
    # A turn that is not kept leaves none of these behind either: each is a file with its words.
    leaves_records = not fenced and not unkept()
    if getattr(request, "wonder_binding", None) is None and leaves_records:
        await _write_turn_end_record(request)
    await _open_mailbox(request)
    if leaves_records:
        await feeling_offers.register(request)
    logger.info(
        "harness_motor_span corr=%s otel_trace_id=%s otel_span_id=%s",
        corr,
        bound_trace_id or "-",
        bound_span_id or "-",
    )
    with motor_span(
        trace_id=otel_trace_id,
        parent_span_id=otel_span_id,
        correlation_id=corr,
    ):
        motor = await motor_runner.run(
            request,
            repair_overlay=repair_overlay,
            recall_debug=recall_debug,
        )
    if not interrupted_for_resume(request, motor):
        # What she said while the motor worked is part of the question from here on: the checks and the judge read it.
        request = await _heard_during_the_turn(request, motor)
    # The reply gate's pairs: none when Juniper's own message says a former name (a turn about the name).
    reply_name_aliases = reply_aliases(name_aliases, _her_message(request))
    user_named_former = bool(name_aliases) and not reply_name_aliases
    with suppress(Exception):   # a fake motor without attributes: the rewrite just does not run
        motor.name_aliases = reply_name_aliases
    def _name_trace_for(failed_run: HarnessRunV1) -> dict[str, Any]:
        # A path with no final reply still hands Hub the gated draft (draft_text): count its rewrites.
        draft = motor.draft_text if failed_run.draft_text else None
        return name_check_trace(name_status, name_aliases, digest=digest_name_hits, reply_before=draft,
                                reply_aliases_used=reply_name_aliases, user_named_former=user_named_former)
    record_fcc_hop(bus, motor)
    if interrupted_for_resume(request, motor):
        logger.warning(
            "harness_turn_interrupted_resumable corr=%s key=%s exit_code=%s steps=%s draft_chars=%s",
            corr, request.resume_key, motor.exit_code, motor.step_count, len(motor.draft_text or ""),
        )
        run = HarnessRunV1(
            correlation_id=corr,
            final_text=None,
            # No draft on the reply: Hub's urgent path salvages `partial_draft` into
            # text, which would turn a half-finished thought into a success and
            # suppress the retry. The work lives in the resumable session.
            draft_text=None,
            finalize_ran=False,
            step_count=motor.step_count,
            exit_code=motor.exit_code,
            stop_reason=getattr(motor, "stop_reason", None), outside_content=getattr(motor, "outside_content", None), second_hand=getattr(motor, "second_hand", None),
            compliance_verdict="failed",
            grounding_status=INTERRUPTED_RESUMABLE,
            grammar_event_ids=_grammar_event_ids(motor.grammar_receipts),
            recall_debug=recall_debug,
            memory_digest=memory_digest,
            fcc_served_model=motor.fcc_served_model,
            lived_block=getattr(motor, "lived_block", None),
            **_hydrated_definition_kwargs(motor),
            fcc_elapsed_sec=motor.fcc_elapsed_sec,
            reading_receipts=motor.reading_receipts,
            source_fetches=motor.source_fetches,
        )
        if run.lived_name_check is None:
            run.lived_name_check = _name_trace_for(run)
        await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                                  workflow=request.workflow, request=request)
        return run
    if not motor.draft_text or motor.draft_molecule is None:
        run = HarnessRunV1(
            correlation_id=corr,
            final_text=None,
            draft_text=None,
            finalize_ran=False,
            step_count=motor.step_count,
            exit_code=motor.exit_code,
            stop_reason=getattr(motor, "stop_reason", None), outside_content=getattr(motor, "outside_content", None), second_hand=getattr(motor, "second_hand", None),
            compliance_verdict=motor.compliance_verdict if motor.compliance_verdict != "completed" else "failed",
            grounding_status=motor.grounding_status,
            grammar_event_ids=_grammar_event_ids(motor.grammar_receipts),
            recall_debug=recall_debug,
            memory_digest=memory_digest,
            fcc_served_model=motor.fcc_served_model,
            lived_block=getattr(motor, "lived_block", None),
            **_hydrated_definition_kwargs(motor),
            fcc_elapsed_sec=motor.fcc_elapsed_sec,
            reading_receipts=motor.reading_receipts,
            source_fetches=motor.source_fetches,
        )
        if run.lived_name_check is None:
            run.lived_name_check = _name_trace_for(run)
        await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                                  workflow=request.workflow, request=request)
        return run

    # Wonder sitting (design sections 7 & 9): finish-time judge is off (it may use chat's card and
    # is an evidence check); pass motor.draft_text straight back on reply_to while publishing a
    # pointer-only artifact to harness_turn_trace.
    if getattr(request, "wonder_binding", None) is not None:
        run = HarnessRunV1(
            correlation_id=corr,
            final_text=motor.draft_text,
            draft_text=motor.draft_text,
            finalize_ran=False,
            step_count=motor.step_count,
            exit_code=motor.exit_code,
            stop_reason=getattr(motor, "stop_reason", None),
            compliance_verdict=motor.compliance_verdict,
            grounding_status=motor.grounding_status,
            grammar_event_ids=_grammar_event_ids(motor.grammar_receipts),
            fcc_served_model=motor.fcc_served_model,
            fcc_elapsed_sec=motor.fcc_elapsed_sec,
        )
        await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                                  workflow=request.workflow, request=request)
        return run

    preview_text, preview_held = await _maybe_publish_draft_preview(
        bus,
        request,
        motor,
        repair_overlay=repair_overlay,
        corr=corr,
        received_monotonic=received_monotonic,
    )

    async def _substrate_client(molecule: Any) -> Any:
        try:
            return await substrate.finalize_appraisal(molecule, correlation_id=corr)
        except TimeoutError as exc:
            raise SubstrateAppraisalUnavailableError(str(exc)) from exc

    try:
        chain = await run_bounded_finalize(run_harness_finalize_chain(
            correlation_id=corr,
            draft_text=_gate_claims(motor.draft_text, motor, corr),
            draft_molecule=motor.draft_molecule,
            thought=request.thought_event,
            grammar_receipts=motor.grammar_receipts,
            reading_receipts=motor.reading_receipts,
            preserve_structured_output=bool(request.reading_only),
            gpu_lease=request.gpu_lease,
            fcc_model_label=request.fcc_model_label,
            situation_notes=_finalize_notes(request),
            # Intention ledger D1: Hub's view of open promises / pending offers, for the judge only.
            pending_offers=list(getattr(request, "pending_offers", None) or []),
            first_reply=getattr(request, "first_reply", None),
            earlier_lines=list(getattr(request, "earlier_lines", None) or []),
            open_promises=list(getattr(request, "open_promises", None) or []),
            # Every reader of a stored promise carries it for Juniper. One made to somebody else is asked for and kept by nobody.
            promise_ledger=False if fenced else None,
            cut_short=bool(getattr(motor, "cut_short_reason", None)),
            # The perception re-check (finalize._recheck_unsupported_claim_repair)
            # stays inside the reply budget instead of running it out.
            deadline_monotonic=(
                received_monotonic + float(request.reply_budget_sec)
                if getattr(request, "reply_budget_sec", None) is not None else None
            ),
            repair_overlay=repair_overlay,
            user_message=request.user_message,
            heard_message=getattr(request, "heard_message", None),
            voice_contract=request.answer_contract,
            cortex_client=fenced_cortex_client(cortex, request.listener) if fenced else cortex,
            allow_tools=not fenced,
            substrate_client=_substrate_client,
            bus=bus,
            # v1 shortcut (default-off via EMBODIMENT_D_FINALIZE_ENABLED): treat every
            # finalized turn as relational and approach the default human interlocutor.
            # TODO(embodiment): derive `relational` + interlocutor from turn context
            # (request.thought_event / answer_contract) before enabling in a multi-human town.
            embodiment_relational=not fenced,
            embodiment_interlocutor_ref=DEFAULT_FINALIZE_INTERLOCUTOR,
            grammar_channel=settings.channel_grammar_event,
            closure_channel=settings.channel_post_turn_closure,
            system_error_channel=settings.channel_system_error,
        ), finalize_seconds_left(request, received_monotonic))
    except HarnessFinalizeFailedError as exc:
        logger.error("harness finalize chain error corr=%s err=%s", corr, exc)
        partial = exc.partial
        run = HarnessRunV1(
            correlation_id=corr,
            final_text=None,
            draft_text=_gate_claims(motor.draft_text, motor, corr),
            substrate_appraisal=partial.substrate_appraisal,
            reflection=partial.reflection,
            verdict_molecule_id=partial.verdict_molecule_id,
            finalize_ran=False,
            finalize_changed=False,
            # A required repair that failed: the run says it ran (#3686 review).
            response_repair_ran=partial.outcome_molecule.response_repair_ran,
            response_repair_reason=partial.outcome_molecule.response_repair_reason,
            quick_lane_skipped_5b=partial.quick_lane_skipped_5b,
            step_count=motor.step_count,
            exit_code=motor.exit_code,
            stop_reason=getattr(motor, "stop_reason", None), outside_content=getattr(motor, "outside_content", None), second_hand=getattr(motor, "second_hand", None),
            compliance_verdict="failed",
            grounding_status=str(exc),
            grammar_event_ids=_grammar_event_ids(motor.grammar_receipts),
            recall_debug=recall_debug,
            memory_digest=memory_digest,
            fcc_served_model=motor.fcc_served_model,
            lived_block=getattr(motor, "lived_block", None),
            **_hydrated_definition_kwargs(motor),
            fcc_elapsed_sec=motor.fcc_elapsed_sec,
            reading_receipts=motor.reading_receipts,
            source_fetches=motor.source_fetches,
            draft_preview_text=preview_text,
            draft_preview_held_reason=preview_held,
        )
        if run.lived_name_check is None:
            run.lived_name_check = _name_trace_for(run)
        await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                                  workflow=request.workflow, request=request)
        return run
    except SubstrateAppraisalUnavailableError as exc:
        # Log the real exception (bus channel + correlation id) for operators only --
        # finalize_degraded_reason below is a sanitized constant because it flows
        # verbatim into the user-visible turn_degraded frame (orion/hub/turn_orchestrator.py)
        # and must not leak internal RPC plumbing to the chat UI.
        logger.warning(
            "harness finalize substrate unavailable corr=%s err=%s — passing draft through as final",
            corr,
            exc,
        )
        # No emit_harness_finalize_system_error here: that channel's one tension-rate-limit
        # bucket (cap=3/60s, shared across every failure_event in the mesh -- see
        # orion/autonomy/tension_ratelimit.py's kind+drive_names signature) would be
        # exhausted within 2-3 turns of a sustained substrate outage, silently starving
        # out unrelated failure visibility mesh-wide for the rest of each window. The
        # warning log above is the durable operator-facing trace for this path instead.
        #
        # No turn_outcome_molecule/post_turn_closure emission here either: those require
        # a real substrate_appraisal + reflection (emit_turn_outcome_molecule's params are
        # non-optional and its surprise_resolved computation reads both) -- fabricating
        # placeholder ones to force the emission would be exactly the empty-shell-cognition
        # anti-pattern this repo prohibits. The grammar lifecycle event below is the honest,
        # no-fabrication-required trace for this path.
        _degraded_compliance_verdict = (
            "partial" if motor.compliance_verdict == "completed" else motor.compliance_verdict
        )
        if motor.grammar_collector is not None:
            await _emit_finalize_lifecycle_grammar(
                bus,
                collector=motor.grammar_collector,
                step_count=motor.step_count,
                grammar_receipt_count=len(motor.grammar_receipts),
                reflection_ran=False,
                quick_lane_skipped_5b=False,
                final_text_present=True,
                status="degraded_passthrough",
                compliance_verdict=_degraded_compliance_verdict,
                step_char_sum=motor.step_char_sum,
                step_char_max=motor.step_char_max,
                tool_failure_streak_max=motor.tool_failure_streak_max,
                reasoning_output_tokens=motor.reasoning_output_tokens,
                context_gathering_step_count=motor.context_gathering_step_count,
                execution_step_count=motor.execution_step_count,
            )
        run = HarnessRunV1(
            correlation_id=corr,
            # When a grounded draft was already shown, deliver that same text:
            # swapping it for the raw draft would read as a revision no judge made.
            final_text=_gate_claims(preview_text if preview_text is not None else motor.draft_text, motor, corr),
            lived_name_check=name_check_trace(
                name_status, name_aliases, digest=digest_name_hits, user_named_former=user_named_former,
                reply_before=preview_text if preview_text is not None else motor.draft_text,
                reply_aliases_used=reply_name_aliases),
            draft_text=_gate_claims(motor.draft_text, motor, corr),
            finalize_ran=False,
            finalize_degraded_reason=_SUBSTRATE_UNAVAILABLE_USER_REASON,
            step_count=motor.step_count,
            exit_code=motor.exit_code,
            stop_reason=getattr(motor, "stop_reason", None), outside_content=getattr(motor, "outside_content", None), second_hand=getattr(motor, "second_hand", None),
            # Finalize/reflection genuinely did not complete for this turn even though the
            # motor stage did -- downgrade a "completed" motor verdict to "partial" so
            # compliance_verdict=="completed" never coexists with finalize_ran=False here,
            # matching every other branch in this function forcing a non-full-success verdict.
            compliance_verdict=_degraded_compliance_verdict,
            grounding_status=motor.grounding_status,
            grammar_event_ids=_grammar_event_ids(motor.grammar_receipts),
            recall_debug=recall_debug,
            memory_digest=memory_digest,
            fcc_served_model=motor.fcc_served_model,
            lived_block=getattr(motor, "lived_block", None),
            **_hydrated_definition_kwargs(motor),
            fcc_elapsed_sec=motor.fcc_elapsed_sec,
            reading_receipts=motor.reading_receipts,
            source_fetches=motor.source_fetches,
            draft_preview_text=preview_text,
            draft_preview_held_reason=preview_held,
        )
        if run.lived_name_check is None:
            run.lived_name_check = _name_trace_for(run)
        await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                                  workflow=request.workflow, request=request)
        return run
    except Exception as exc:
        logger.error("harness finalize chain error corr=%s err=%s", corr, exc)
        run = HarnessRunV1(
            correlation_id=corr,
            final_text=None,
            draft_text=_gate_claims(motor.draft_text, motor, corr),
            finalize_ran=False,
            step_count=motor.step_count,
            exit_code=motor.exit_code,
            stop_reason=getattr(motor, "stop_reason", None), outside_content=getattr(motor, "outside_content", None), second_hand=getattr(motor, "second_hand", None),
            compliance_verdict="failed",
            grounding_status=str(exc),
            grammar_event_ids=_grammar_event_ids(motor.grammar_receipts),
            recall_debug=recall_debug,
            memory_digest=memory_digest,
            fcc_served_model=motor.fcc_served_model,
            lived_block=getattr(motor, "lived_block", None),
            **_hydrated_definition_kwargs(motor),
            fcc_elapsed_sec=motor.fcc_elapsed_sec,
            reading_receipts=motor.reading_receipts,
            source_fetches=motor.source_fetches,
            draft_preview_text=preview_text,
            draft_preview_held_reason=preview_held,
        )
        if run.lived_name_check is None:
            run.lived_name_check = _name_trace_for(run)
        await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                                  workflow=request.workflow, request=request)
        return run

    final_text = chain.final_text
    if getattr(motor, "cut_short_reason", None):
        # Backstop only: the chain already skips repair for cut-short drafts
        # (run_harness_finalize_chain(cut_short=True)) and passes the marked
        # findings through. This keeps the marker if that ever regresses.
        final_text = ensure_cut_short_marked(final_text)
    reply_before_gate = final_text
    final_text = _gate_claims(final_text, motor, corr)
    run = HarnessRunV1(
        correlation_id=corr,
        final_text=final_text,
        draft_text=_gate_claims(motor.draft_text, motor, corr),
        substrate_appraisal=chain.substrate_appraisal,
        reflection=chain.reflection,
        verdict_molecule_id=chain.verdict_molecule_id,
        finalize_ran=True,
        finalize_changed=chain.finalize_changed,
        response_repair_ran=chain.response_repair_ran,
        response_repair_reason=chain.response_repair_reason,
        quick_lane_skipped_5b=chain.quick_lane_skipped_5b,
        step_count=motor.step_count,
        exit_code=motor.exit_code,
        stop_reason=getattr(motor, "stop_reason", None), outside_content=getattr(motor, "outside_content", None), second_hand=getattr(motor, "second_hand", None),
        compliance_verdict=motor.compliance_verdict,
        grounding_status=motor.grounding_status,
        grammar_event_ids=_grammar_event_ids(motor.grammar_receipts),
        recall_debug=recall_debug,
        memory_digest=memory_digest,
        fcc_served_model=motor.fcc_served_model,
        lived_block=getattr(motor, "lived_block", None),
        **_hydrated_definition_kwargs(motor),
        fcc_elapsed_sec=motor.fcc_elapsed_sec,
        reading_receipts=motor.reading_receipts,
        source_fetches=motor.source_fetches,
        draft_preview_text=preview_text,
        draft_preview_held_reason=preview_held,
        lived_name_check=name_check_trace(name_status, name_aliases, digest=digest_name_hits,
                                          reply_before=reply_before_gate, reply_aliases_used=reply_name_aliases,
                                          user_named_former=user_named_former),
    )
    if preview_text is not None and (run.final_text or "").strip() != preview_text.strip():
        logger.info(
            "harness_draft_preview_revised corr=%s reason=%s repair_ran=%s",
            corr,
            (run.response_repair_ran and run.response_repair_reason) or "finalize_changed",
            run.response_repair_ran,
        )
    if motor.grammar_collector is not None and run.final_text:
        await _emit_finalize_lifecycle_grammar(
            bus,
            collector=motor.grammar_collector,
            step_count=motor.step_count,
            grammar_receipt_count=len(motor.grammar_receipts),
            reflection_ran=chain.reflection is not None,
            quick_lane_skipped_5b=chain.quick_lane_skipped_5b,
            final_text_present=True,
            status="success",
            compliance_verdict=motor.compliance_verdict,
            step_char_sum=motor.step_char_sum,
            step_char_max=motor.step_char_max,
            tool_failure_streak_max=motor.tool_failure_streak_max,
            reasoning_output_tokens=motor.reasoning_output_tokens,
            context_gathering_step_count=motor.context_gathering_step_count,
            execution_step_count=motor.execution_step_count,
        )
    await _reply_and_artifact(bus, run, reply_to=reply_to, corr=corr, causality=causality,
                              workflow=request.workflow, request=request)

    closure = await emit_post_turn_closure(
        correlation_id=corr,
        outcome_molecule=chain.outcome_molecule,
        verdict_molecule_id=chain.verdict_molecule_id,
        grammar_event_ids=run.grammar_event_ids,
        # What an unresolved surprise was about is carried into Juniper's next turns. Not from a turn somebody else heard.
        user_message="" if fenced else _her_message(request),
        thought_event=None if fenced else request.thought_event,
        reflection_imperative="" if fenced else chain.reflection.imperative,
        channel=settings.channel_post_turn_closure,
        bus=bus,
    )
    logger.info(
        "harness_post_turn_closure_emitted corr=%s channel=%s surprise_unresolved=%s outcome_id=%s",
        corr,
        settings.channel_post_turn_closure,
        closure.surprise_unresolved,
        closure.outcome_molecule_id,
    )
    return run


def _her_message(request: Any) -> str:
    """What Juniper typed. ``user_message`` also carries Orion's own cut text on a retry of a cut-short chat reply."""
    heard = getattr(request, "heard_message", None)
    return str((heard if heard is not None else getattr(request, "user_message", "")) or "")


def _chat_id(request: Any) -> str:
    """The id of Juniper's message. A durable attempt has another id of its own."""
    return str(getattr(request, "chat_correlation_id", None) or getattr(request, "correlation_id", None) or "")


def _keeps_nothing(request: Any) -> Callable[[], bool]:
    """Whether nothing of this turn may be stored, as a question for right before something is."""
    from_the_start = getattr(request, "keep_nothing", False) is True or nothing_is_kept()
    chat_id = _chat_id(request)
    return lambda: from_the_start or was_told(chat_id)


def _reads_interjections(request: Any) -> bool:
    from orion.fcc.turn_end_review_hook import REVIEWED_KINDS

    if is_fenced(getattr(request, "listener", None)):
        return False    # a message of Juniper's is not read into a turn somebody else hears
    if getattr(request, "keep_nothing", False) is True:
        return False    # the mailbox is a file, and her messages stand in it. Pressed later: this turn still hands them back and drops it
    return (getattr(request, "workflow", None) in REVIEWED_KINDS and getattr(request, "wonder_binding", None) is None
            and bool(_chat_id(request)) and bool(getattr(request, "correlation_id", None)))


async def _open_mailbox(request: Any) -> None:
    """From here on a message Juniper sends can reach this turn (orion/fcc/interject.py). Never raises: without a mailbox
    her message waits and runs as its own turn."""
    if not _reads_interjections(request) or _keeps_nothing(request)():
        return
    try:
        await asyncio.to_thread(interject.open_mailbox, str(request.correlation_id), _chat_id(request))
    except Exception:  # noqa: BLE001
        logger.warning("interject_mailbox_failed corr=%s", request.correlation_id, exc_info=True)


def _answered_by(motor: Any) -> str | None:
    """Which of the messages the motor read its answer covers. None when the answer never came to an end: a message must not
    count as answered then, or she would get no reply to it at all."""
    from orion.fcc.turn_end_review_hook import REVIEW_CEILING_ERROR_CODE

    if not getattr(motor, "draft_text", None) or getattr(motor, "cut_short_reason", None):
        return None
    code = str(getattr(motor, "grounding_status", "") or "")
    if code == interject.LATE_CUT_ERROR_CODE:
        return interject.BEFORE_THE_HOLD
    # A cut code without a cut-short draft: the CLI had said that the turn is complete, and only hung on its way out. The
    # review's ceiling keeps the whole answer from before the review.
    if (getattr(motor, "compliance_verdict", None) == "completed" or is_cut_short_code(code)
            or code == REVIEW_CEILING_ERROR_CODE):
        return interject.ALL
    return None


async def _heard_during_the_turn(request: HarnessRunRequestV1, motor: Any) -> HarnessRunRequestV1:
    """The motor is done: nothing more is taken, and what its answer covers stands under the message it started with."""
    if not _reads_interjections(request):
        return request
    try:
        answered = await asyncio.to_thread(
            interject.settle, str(request.correlation_id), _chat_id(request), _answered_by(motor))
    except Exception:  # noqa: BLE001 -- Hub runs every one of them as its own turn
        logger.warning("interject_settle_failed corr=%s", request.correlation_id, exc_info=True)
        return request
    later = [str(m["text"]).strip() for m in answered]
    if not later:
        return request
    logger.info("interject_taken corr=%s chat=%s messages=%s", request.correlation_id, _chat_id(request), len(later))
    update = {"user_message": "\n\n".join([request.user_message, *later])}
    if request.heard_message is not None:
        update["heard_message"] = "\n\n".join([request.heard_message, *later])
    # Each of them got a line on autopilot too, and the motor read it with the message. The judge says of all together if they are settled.
    said = [s for s in (request.first_reply, *(str(m.get("ack") or "").strip() for m in answered)) if s]
    if said:
        update["first_reply"] = "\n".join(said)[:FIRST_REPLY_MAX_CHARS]
    return request.model_copy(update=update)


async def _hand_back_interjections(run: HarnessRunV1, request: Any) -> None:
    """Tell Hub which messages this turn answered (_heard_during_the_turn), and drop the mailbox. An interrupted durable attempt keeps it: the next
    attempt offers the same messages again. Never raises."""
    if request is None or run.grounding_status == INTERRUPTED_RESUMABLE or not _reads_interjections(request):
        return
    turn_id, chat_id = str(request.correlation_id), _chat_id(request)
    try:
        run.interjections = [HarnessInterjectionV1.model_validate(m)
                             for m in await asyncio.to_thread(interject.answered_messages, turn_id, chat_id)]
    except Exception:  # noqa: BLE001
        logger.warning("interject_read_failed corr=%s", turn_id, exc_info=True)
    with suppress(Exception):
        await asyncio.to_thread(interject.forget, turn_id, chat_id)


async def _write_turn_end_record(request: Any) -> None:
    """The turn-end review hook's per-turn record (orion/fcc/turn_end_review_hook.py). Never raises.

    Keyed by the motor's correlation id, which the hook reads from its env (spawned turns) or from the
    warm slot's per-turn env file. Juniper's text, the dirty-file set and the folder are recorded only
    for reviewed kinds (Juniper chat, which always runs in the shared checkout).
    """
    from orion.fcc.turn_end_review_hook import (
        REVIEWED_KINDS, build_turn_record, git_dirty_paths, write_turn_record,
    )

    # Written with the review off too: the check on Orion's GitHub writes reads her message from it.
    corr = str(getattr(request, "correlation_id", "") or "")
    if not corr:
        return
    try:
        kind = getattr(request, "workflow", None)
        reviewed = kind in REVIEWED_KINDS
        cwd = os.environ.get("HARNESS_FCC_WORKSPACE") or "/mnt/orion-fcc/repo"
        budget = float(getattr(request, "inference_timeout_sec", None) or settings.fcc_timeout_sec)
        dirty = await asyncio.to_thread(git_dirty_paths, cwd) if reviewed else None
        record = build_turn_record(
            correlation_id=corr, turn_kind=kind,
            juniper_text=_her_message(request) if reviewed else "",
            budget_sec=budget, cwd=cwd if reviewed else None, shared_checkout=reviewed, dirty=dirty,
            # Reading-only turns cannot call Task.
            agent_tool_available=not bool(getattr(request, "reading_only", False)),
        )
        await asyncio.to_thread(write_turn_record, record)
        logger.info("turn_end_review_record corr=%s kind=%s dirty_at_start=%s", corr, kind,
                    None if dirty is None else len(dirty))
    except Exception:  # noqa: BLE001 - the hook skips a turn with no record; the turn itself runs on
        logger.warning("turn_end_review_record_failed corr=%s", corr, exc_info=True)


async def _collect_turn_end_review(run: HarnessRunV1, *, key: str) -> None:
    """Join this turn's decision lines onto run.turn_end_review and delete the record. Never raises."""
    if run.turn_end_review is not None:
        return
    try:
        from orion.fcc.turn_end_review_hook import collect_turn_review

        review = await asyncio.to_thread(collect_turn_review, key, stop_reason=run.stop_reason)
    except Exception:  # noqa: BLE001
        logger.warning("turn_end_review_collect_failed corr=%s", key, exc_info=True)
        return
    if review:
        run.turn_end_review = review
        logger.info(
            "turn_end_review corr=%s kind=%s arm=%s action=%s outcome=%s kev=%s kev_error=%s skipped=%s",
            key, review.get("turn_kind"), review.get("arm"), review.get("action"), review.get("outcome"),
            review.get("kev_choice"), review.get("kev_error"), review.get("skipped"),
        )


from orion.schemas.wonder import redact_wonder_run_artifact  # noqa: E402


def _wonder_trace_pointer(request: Any) -> str | None:
    wb = getattr(request, "wonder_binding", None)
    if not isinstance(wb, dict):
        return None
    return f"wonder_turn:{wb.get('sitting_id') or ''}:{wb.get('turn_n') or 1}"


async def _reply_and_artifact(
    bus: OrionBusAsync,
    run: HarnessRunV1,
    *,
    reply_to: str,
    corr: str,
    causality: list[str],
    workflow: str | None = None,
    request: Any | None = None,
) -> None:
    await _collect_turn_end_review(
        run, key=str(getattr(request, "correlation_id", "") or corr) if request is not None else corr)
    await _hand_back_interjections(run, request)
    await feeling_offers.unregister(request)
    # The caller's own label for what kind of turn this was (HarnessRunRequestV1.workflow),
    # copied onto the artifact so sql-writer can store it beside the stop reason (#3255).
    if workflow and run.workflow is None:
        run.workflow = workflow
    for name in ("prime_block_dropped_lines", "prime_block_dropped_concerns", "prime_block_cut_concerns"):
        if getattr(run, name) is None:
            setattr(run, name, getattr(request, name, None))
    if is_fenced(getattr(request, "listener", None)):
        run.listener_applied = request.listener.kind
    if request is not None and run.earlier_lines_told is None:
        run.earlier_lines_told = len(getattr(request, "earlier_lines", None) or [])
    if request is not None:
        run.heard_message_read = getattr(request, "heard_message", None) is not None
    # Which chat message a durable attempt answered (issue #5655), failed and refused attempts included.
    if request is not None and run.chat_correlation_id is None:
        run.chat_correlation_id = getattr(request, "chat_correlation_id", None)
    # Epic 3: which stance contract the motor ran under, readable later by
    # correlation_id. The log line is the deploy proof: it exists only on a
    # governor with Epic 3, and invites_emergence=True in it means thought and
    # hub carried the flag this far.
    if request is not None and run.invites_emergence is None:
        contract = stance_contract_artifact_fields(request)
        if contract:
            run.invites_emergence = bool(contract["invites_emergence"])
            run.motor_discipline = str(contract["motor_discipline"])
            supplied = contract["invites_emergence_supplied"]
            run.invites_emergence_supplied = None if supplied is None else bool(supplied)
            logger.info(
                "harness_stance_contract corr=%s invites_emergence=%s supplied=%s needs_self_model_check=%s "
                "motor_discipline=%s",
                corr,
                run.invites_emergence,
                run.invites_emergence_supplied,
                contract["needs_self_model_check"],
                run.motor_discipline,
            )
    payload = run.model_dump(mode="json")
    envelope = BaseEnvelope(
        kind="harness.run.v1",
        source=_source(),
        correlation_id=_envelope_correlation_id(corr),
        causality_chain=causality,
        payload=payload,
    )
    wonder_ptr = _wonder_trace_pointer(request)
    if wonder_ptr:
        artifact_envelope = BaseEnvelope(
            kind="harness.run.v1",
            source=_source(),
            correlation_id=_envelope_correlation_id(corr),
            causality_chain=causality,
            payload=redact_wonder_run_artifact(run, wonder_ptr).model_dump(mode="json"),
        )
    else:
        artifact_envelope = envelope
    # Marked before the publish: a restart's cancel can land on that await after the reply went
    # out, and a second, failed reply for the same turn must not follow it.
    task = asyncio.current_task()
    if task is not None:
        _replied_tasks.add(task)
    await bus.publish(reply_to, envelope)
    # The whole run, with the prompt and the answer (harness_turn_trace). Asked here and not only when the turn started, and on every path
    # that ends a turn: a failed one and one that a restart cut come here with the plain bus.
    kept = not _keeps_nothing(request)()
    if kept:
        await bus.publish(settings.channel_harness_run_artifact, artifact_envelope)
    logger.info(
        "harness run complete corr=%s reply=%s artifact=%s finalize_ran=%s",
        corr,
        reply_to,
        settings.channel_harness_run_artifact if kept else "not_kept",
        run.finalize_ran,
    )


# Single source of truth for lane -> default channel, so a real caller (main.py)
# can pick a lane by NAME and never has to independently spell out the matching
# channel by hand -- there is then nothing for the two to disagree about. Explicit
# `channel=` (tests use this with synthetic channel names) always overrides.
_LANE_DEFAULT_CHANNELS: dict[str, Callable[[], str]] = {
    "chat": lambda: settings.channel_harness_run_request,
    "agent": lambda: settings.channel_harness_run_request_agent,
    # Turns somebody other than Juniper hears: a queue of their own, which only a governor with the fence reads.
    "fenced": lambda: FENCED_RUN_REQUEST_CHANNEL,
}


async def run_bus_worker(
    channel: str | None = None,
    stop_event: asyncio.Event | None = None,
    *,
    lane: str = "chat",
    bus: OrionBusAsync | None = None,
) -> None:
    """Consume one harness-run-request channel to completion, one turn at a time.

    When `stop_event` is set the loop stops taking requests and cancels running turns at once:
    a deploy never waits for a turn. Each cut turn's caller gets a failed reply, or Hub would
    wait out its own timeout (8300 s live) for an answer that cannot come.

    `main.py`'s lifespan runs three of these concurrently -- one per lane, and one for turns that somebody other than
    Juniper hears (orion/common_ground/fence.py) -- so a
    long agent-lane turn (curiosity, Mode=Agent+Compute=Agent) can never make a
    chat-lane turn wait behind it, or vice versa. Confirmed live 2026-09-07 that
    a single shared loop let a 40-minute agent-lane turn block a real chat turn
    for its whole duration. Everything below this line is identical for both
    lanes -- only which channel feeds the loop differs.

    `channel` is normally omitted: it is resolved from `lane` via
    `_LANE_DEFAULT_CHANNELS`, so `main.py`'s call sites can never pass a
    lane/channel pair that disagree with each other. Pass `channel` explicitly
    only for tests that need a synthetic channel name.

    `bus` lets `main.py` share ONE connected `OrionBusAsync` (its own command
    connection, reused for every reply/artifact publish) across both lanes'
    loops -- each still opens its OWN dedicated pubsub connection via
    `bus.subscribe()` below, which is what actually lets the two loops poll
    independently, so sharing costs nothing here. Passing none (tests, or a
    standalone run) makes this function own a private connection end to end,
    closed in `finally` -- same as before this parameter existed.
    """
    if not settings.orion_bus_enabled:
        logger.info("Bus disabled; worker not started lane=%s", lane)
        return
    if not settings.orion_harness_governor_enabled:
        logger.info("Harness governor disabled; worker not started lane=%s", lane)
        return
    if channel is None:
        default_channel_fn = _LANE_DEFAULT_CHANNELS.get(lane)
        channel = default_channel_fn() if default_channel_fn is not None else settings.channel_harness_run_request
    if not channel:
        # A blank CHANNEL_HARNESS_RUN_REQUEST_AGENT (unset, stray override) must
        # never fall back to the chat channel: that channel is single_consumer in
        # channels.yaml, and a second worker silently subscribing to it would
        # double-process every chat turn (double FCC motor run, double reply)
        # with nothing in the logs to explain why. Refuse instead of guessing.
        logger.error("run_bus_worker refusing to start: empty channel lane=%s", lane)
        return

    owns_bus = bus is None
    if bus is None:
        bus = OrionBusAsync(url=settings.orion_bus_url)
    await bus.connect()
    logger.info("starting lane=%s channel=%s", lane, channel)

    legacy_lock = asyncio.Lock()
    # A deep thinker turn arrives on the chat queue but runs entirely on hecate, so it waits only
    # for other deep thinker turns and no chat turn waits for it (issue #5154).
    deep_thinker_lock = asyncio.Lock()
    tasks: dict[asyncio.Task, dict[str, Any]] = {}  # turn -> its request message
    admitted_inflight: dict[str, asyncio.Task] = {}

    async def dispatch(msg: dict[str, Any], admitted: bool, lock: asyncio.Lock, received: float) -> None:
        try:
            if admitted:
                await _handle_bus_message(bus, msg, received_monotonic=received)
            else:
                async with lock:
                    await _handle_bus_message(bus, msg, received_monotonic=received)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("unhandled bus worker error lane=%s", lane)

    def finished(task: asyncio.Task) -> None:
        tasks.pop(task, None)
        for key in [key for key, running in admitted_inflight.items() if running is task]:
            admitted_inflight.pop(key, None)

    def start_turn(msg: dict[str, Any]) -> None:
        # Starts the turn as its own task and returns None: run_subscription awaits
        # whatever this returns, and awaiting the turn would serialize the lane.
        try:
            decoded = bus.codec.decode(msg.get("data"))
            payload = decoded.envelope.payload if decoded.ok else {}
            body = payload if isinstance(payload, dict) else {}
            # A turn under a GPU pool hold is admitted: it runs outside the legacy lock,
            # or it would queue behind unrelated turns while its own card sits reserved for it.
            admitted = isinstance(body.get("gpu_lease"), dict)
            key = None
            if admitted:
                # One outstanding motor per fenced turn. Duplicate
                # pub/sub delivery shares the original reply channel.
                request = HarnessRunRequestV1.model_validate(payload)
                fence = request.gpu_lease
                key = f"{request.correlation_id}:{fence.lease_id}:{fence.generation}"
                if key in admitted_inflight:
                    return
            deep = turn_route_for_model_label(body.get("fcc_model_label")) == DEEP_THINKER_ROUTE
            task = asyncio.create_task(dispatch(msg, admitted, deep_thinker_lock if deep else legacy_lock,
                                                time.monotonic()))
            tasks[task] = msg
            task.add_done_callback(finished)
            if key is not None:
                admitted_inflight[key] = task
        except Exception:
            logger.exception("unhandled bus worker error lane=%s", lane)

    try:
        # Resubscribes with backoff after a Redis drop; in-flight turns, the legacy
        # lock and the dedup map live out here, so they carry across a resubscribe.
        await run_subscription(
            bus, channel, start_turn, stop_event=stop_event, name=f"harness-governor-{lane}-lane"
        )
    except asyncio.CancelledError:
        raise
    finally:
        if tasks:
            logger.warning("governor_shutdown_cancelled_turns lane=%s count=%s", lane, len(tasks))
        cut = dict(tasks)
        for task in cut:
            task.cancel()
        # Before the turns' own cleanup, which can outlast the lane's stop budget.
        await _reply_to_cut_turns(bus, cut)
        await asyncio.gather(*cut, return_exceptions=True)
        if owns_bus:
            with suppress(Exception):
                await bus.close()


async def _reply_to_cut_turns(bus: OrionBusAsync, cut: dict[asyncio.Task, dict[str, Any]]) -> None:
    """Tell each cut turn's caller it failed, unless its reply already went out. Never raises."""
    waiting = [msg for task, msg in cut.items() if task not in _replied_tasks]
    if not waiting:
        return
    # Concurrent, each on its own task: one slow reply does not hold back the others.
    replies = {asyncio.ensure_future(_reply_cut_turn(bus, msg)): msg for msg in waiting}
    try:
        done, late = await asyncio.wait(replies, timeout=CUT_REPLY_BUDGET_SEC)
    except asyncio.CancelledError:
        # The lifespan's own stop wait ran out first: say which callers were left without a reply.
        unsent = [t for t in replies if not t.done()]
        for task in unsent:
            task.cancel()
        logger.error("governor_cut_turn_reply_abandoned turns=%s corrs=%s", len(unsent),
                     ",".join(_msg_corr(bus, replies[t]) for t in unsent))
        raise
    for task in late:
        task.cancel()
    answered = sum(1 for t in done if not t.cancelled() and t.exception() is None and t.result())
    logger.warning("governor_cut_turns_answered replied=%s of=%s", answered, len(waiting))
    if late:
        logger.error("governor_cut_turn_reply_timeout turns=%s budget_sec=%s corrs=%s", len(late),
                     CUT_REPLY_BUDGET_SEC, ",".join(_msg_corr(bus, replies[t]) for t in late))
    for task in done:
        if not task.cancelled() and task.exception() is not None:
            logger.error("governor_cut_turn_reply_failed corr=%s err=%r", _msg_corr(bus, replies[task]), task.exception())


def _msg_corr(bus: OrionBusAsync, raw_msg: dict[str, Any]) -> str:
    with suppress(Exception):
        decoded = bus.codec.decode(raw_msg.get("data"))
        if decoded.ok:
            return str(decoded.envelope.correlation_id or "?")
    return "?"


async def _reply_cut_turn(bus: OrionBusAsync, raw_msg: dict[str, Any]) -> bool:
    """True when the cut turn's caller was told; False (logged) when it has no one to tell."""
    decoded = bus.codec.decode(raw_msg.get("data"))
    if not decoded.ok:
        logger.warning("governor_cut_turn_unanswerable reason=undecodable err=%s", decoded.error)
        return False
    env = decoded.envelope
    payload = env.payload or {}
    reply_channel = env.reply_to or payload.get("reply_channel")
    if not reply_channel:
        logger.warning("governor_cut_turn_unanswerable reason=no_reply_channel corr=%s", env.correlation_id)
        return False
    corr = str(env.correlation_id or uuid4())
    request = HarnessRunRequestV1.model_validate(payload)
    if not request.correlation_id:
        request = request.model_copy(update={"correlation_id": corr})
    # No recall_debug / memory_digest: the turn ran nothing, so no reader may take them as used recall.
    # A durable cut has no CLI result. The key pairs this row to the run, not to
    # one attempt. The request has no generation, and two cuts of one run store
    # the same continuation record. The rows are separate turns.
    cut_record = None
    if request.resume_key:
        cut_record = continuation_record(
            None,
            None,
            asked_to_resume=None,
            resume_key=str(request.resume_key),
        )
    run = HarnessRunV1(
        correlation_id=corr,
        final_text=None,
        finalize_ran=False,
        step_count=0,
        compliance_verdict="failed",
        # A durable run retries under the same resume_key and picks its session back up.
        grounding_status=INTERRUPTED_RESUMABLE if request.resume_key else GOVERNOR_RESTART_CUT_CODE,
        # Also on a durable cut: tells a deploy cut from a GPU-pool recall in harness_turn_trace.
        stop_reason=turn_stop_reason(cancel_reason=GOVERNOR_RESTART, error_code=None),
        session_continuation=cut_record,
    )
    logger.warning("governor_cut_turn_replied corr=%s resumable=%s", corr, bool(request.resume_key))
    with handling(env):
        await _reply_and_artifact(bus, run, reply_to=reply_channel, corr=corr,
                                  causality=list(env.causality_chain or []), workflow=request.workflow, request=request)
    return True


async def _handle_bus_message(bus: OrionBusAsync, raw_msg: dict[str, Any], *,
                              received_monotonic: float | None = None) -> None:
    decoded = bus.codec.decode(raw_msg.get("data"))
    if not decoded.ok:
        logger.warning("decode failed: %s", decoded.error)
        return
    with handling(decoded.envelope):
        await _handle_envelope(bus, decoded.envelope, received_monotonic=received_monotonic)


async def _handle_envelope(bus: OrionBusAsync, env: BaseEnvelope, *, received_monotonic: float | None = None) -> None:
    reply_channel = env.reply_to or (env.payload or {}).get("reply_channel")
    if not reply_channel:
        logger.warning("missing reply_to corr=%s", env.correlation_id)
        return

    kind = env.kind or ""
    if kind not in ("harness.run.request.v1", "legacy.message"):
        logger.warning("unsupported kind=%s", kind)
        return

    corr = str(env.correlation_id or uuid4())
    payload = env.payload or {}
    causality = list(env.causality_chain or [])

    request: HarnessRunRequestV1 | None = None
    try:
        request = HarnessRunRequestV1.model_validate(payload)
        if not request.correlation_id:
            request = request.model_copy(update={"correlation_id": corr})
        trace = env.trace if isinstance(env.trace, dict) else {}
        await handle_harness_run_request(
            bus,
            request,
            reply_to=reply_channel,
            correlation_id=corr,
            causality_chain=causality,
            otel_trace_id=trace.get("otel_trace_id") if isinstance(trace.get("otel_trace_id"), str) else None,
            otel_span_id=trace.get("otel_span_id") if isinstance(trace.get("otel_span_id"), str) else None,
            received_monotonic=received_monotonic,
        )
    except Exception as exc:
        logger.error("harness run error corr=%s err=%s", corr, exc)
        thought = request.thought_event if request is not None else None
        recall_debug, memory_digest = _recall_fields_from_thought(thought)
        err_run = HarnessRunV1(
            correlation_id=corr,
            final_text=None,
            finalize_ran=False,
            step_count=0,
            compliance_verdict="failed",
            grounding_status=str(exc),
            recall_debug=recall_debug,
            memory_digest=memory_digest,
        )
        await _reply_and_artifact(
            bus,
            err_run,
            reply_to=reply_channel,
            corr=corr,
            causality=causality,
            workflow=request.workflow if request is not None else None,
            request=request,
        )
