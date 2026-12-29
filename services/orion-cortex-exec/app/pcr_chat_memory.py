from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import ServiceRef
from orion.llm.routes import is_thin_turn_route
from orion.memory.recall_skip_gate import RecallSkipGateResult, recall_skip_gate
from orion.memory.retrieval_intent import derive_retrieval_intent
from orion.schemas.cortex.schemas import StepExecutionResult
from orion.schemas.recall_pcr import PcrChatMemoryV1

from orion.cognition.recall_query import retrieval_query_from_ctx

from .executor import _last_user_message, run_recall_step

# ctx key holding the search text PCR phase 0+1 used this turn (None = recall
# condensed the fragment). Present once phase 0+1 ran, even when it skipped.
PCR_RETRIEVAL_QUERY_KEY = "pcr_retrieval_query"
# ctx key holding recall's continuity_authorship stamp (Epic 4) for the grounding capsule.
CONTINUITY_AUTHORSHIP_CTX_KEY = "continuity_authorship"


def pcr_retrieval_query(ctx: Dict[str, Any]) -> str | None:
    """The search text phase 3 sends: phase 0+1's, else the same derivation.

    Returns "" (not None) when phase 0+1 recorded "no caller query": run_recall_step
    treats None as "derive from ctx", so None here would let a ctx rewrite between
    the phases change phase 3's search. "" means "explicitly none" and is sent as None.
    """
    if PCR_RETRIEVAL_QUERY_KEY in ctx:
        value = ctx.get(PCR_RETRIEVAL_QUERY_KEY)
        return value if isinstance(value, str) and value.strip() else ""
    return retrieval_query_from_ctx(ctx)
from .recall_utils import hub_chat_lane_from_ctx
from .settings import Settings, settings

logger = logging.getLogger("orion.cortex.pcr_chat_memory")

CONTINUITY_PROFILE = "chat.continuity.v1"
PROFILE_FOR_INTENT: dict[str, str] = {
    "relational": "chat.belief.relational.v1",
    "semantic": "chat.belief.semantic.v1",
    "procedural": "chat.belief.procedural.v1",
    "open_loop": "chat.belief.open_loop.v1",
    "contradiction": "chat.belief.contradiction.v1",
}


def _extract_turn_change_appraisal(ctx: Dict[str, Any]) -> dict[str, Any] | None:
    direct = ctx.get("turn_change_appraisal")
    if isinstance(direct, dict):
        return direct
    for container_key in ("spark_meta", "metadata"):
        container = ctx.get(container_key)
        if not isinstance(container, dict):
            continue
        appraisal = container.get("turn_change_appraisal")
        if isinstance(appraisal, dict):
            return appraisal
        nested_spark = container.get("spark_meta")
        if isinstance(nested_spark, dict):
            nested_appraisal = nested_spark.get("turn_change_appraisal")
            if isinstance(nested_appraisal, dict):
                return nested_appraisal
    return None


def _has_repair_grammar_signal(ctx: Dict[str, Any]) -> bool:
    if ctx.get("has_repair_grammar_signal") is True:
        return True
    grammar_events = ctx.get("grammar_events")
    if isinstance(grammar_events, list):
        for event in grammar_events:
            if not isinstance(event, dict):
                continue
            atom = event.get("atom")
            if isinstance(atom, dict) and atom.get("semantic_role") == "repair_signal":
                return True
    metadata = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
    if metadata.get("substrate_effect_summary") or metadata.get("repair_pressure_contract"):
        return True
    return False


def _apply_pcr_to_ctx(ctx: Dict[str, Any], pcr: PcrChatMemoryV1) -> None:
    ctx["pcr_memory"] = pcr
    ctx["continuity_digest"] = pcr.continuity_digest
    ctx["belief_digest"] = pcr.belief_digest
    ctx["memory_digest"] = pcr.memory_digest
    debug = ctx.setdefault("debug", {})
    if isinstance(debug, dict):
        debug["pcr"] = {
            "phase": pcr.phase,
            "retrieval_intent": pcr.retrieval_intent,
            "skip_reasons": list(pcr.skip_reasons),
            "continuity_digest_chars": len(pcr.continuity_digest or ""),
            "belief_digest_chars": len(pcr.belief_digest or ""),
            "recall_debug": dict(pcr.recall_debug),
        }


def _pcr_from_ctx(ctx: Dict[str, Any]) -> PcrChatMemoryV1 | None:
    raw = ctx.get("pcr_memory")
    if isinstance(raw, PcrChatMemoryV1):
        return raw
    return None


def pcr_phase01_complete(ctx: Dict[str, Any]) -> bool:
    """True when phase 0+1 continuity recall (or skip) already ran for this turn."""
    pcr = _pcr_from_ctx(ctx)
    if pcr is not None and pcr.phase in ("skip", "continuity", "belief"):
        return True
    if isinstance(ctx.get("continuity_digest"), str) and str(ctx.get("continuity_digest")).strip():
        return True
    debug = ctx.get("debug")
    if isinstance(debug, dict):
        pcr_debug = debug.get("pcr")
        if isinstance(pcr_debug, dict) and pcr_debug.get("phase") in ("skip", "continuity", "belief"):
            return True
    return False


def _skip_gate_from_ctx(ctx: Dict[str, Any]) -> RecallSkipGateResult:
    pcr = _pcr_from_ctx(ctx)
    if pcr is not None and pcr.phase == "skip":
        return RecallSkipGateResult(skip=True, reasons=list(pcr.skip_reasons))
    return RecallSkipGateResult(skip=False, reasons=[])


def _attention_frame_from_ctx(ctx: Dict[str, Any]) -> dict[str, Any] | None:
    for key in ("chat_attention_frame", "attention_frame"):
        frame = ctx.get(key)
        if isinstance(frame, dict):
            return frame
    return None


def _stance_brief_from_ctx(ctx: Dict[str, Any]) -> dict[str, Any]:
    brief = ctx.get("chat_stance_brief")
    return brief if isinstance(brief, dict) else {}


def _merge_memory_digest(continuity_digest: str, belief_digest: str) -> str:
    parts = [part.strip() for part in (continuity_digest, belief_digest) if part and part.strip()]
    return "\n\n".join(parts)


def _empty_pcr(*, phase: str, retrieval_intent: str | None, skip_reasons: list[str]) -> PcrChatMemoryV1:
    return PcrChatMemoryV1(
        phase=phase,  # type: ignore[arg-type]
        retrieval_intent=retrieval_intent,  # type: ignore[arg-type]
        continuity_digest="",
        belief_digest="",
        memory_digest="",
        skip_reasons=list(skip_reasons),
        recall_debug={},
    )


async def run_pcr_phase0_and_1(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    ctx: Dict[str, Any],
    correlation_id: str,
    recall_cfg: Dict[str, Any],
    exec_settings: Settings | None = None,
) -> Tuple[PcrChatMemoryV1, StepExecutionResult | None, Dict[str, Any]]:
    """Phase 0 skip gate + optional phase 1 continuity recall for chat_general."""
    cfg = exec_settings or settings
    user_message = _last_user_message(ctx) or str(ctx.get("user_message") or "")
    # One search text per turn: phase 3 reuses exactly this (see
    # pcr_retrieval_query), so a second recall does not re-derive it.
    retrieval_query = retrieval_query_from_ctx(ctx)
    ctx[PCR_RETRIEVAL_QUERY_KEY] = retrieval_query

    if cfg.chat_pcr_skip_on_low_info:
        gate = recall_skip_gate(
            user_message=user_message,
            appraisal=_extract_turn_change_appraisal(ctx),
            has_repair_grammar_signal=_has_repair_grammar_signal(ctx),
            max_novelty=cfg.chat_pcr_skip_max_novelty,
            shift_novelty_floor=cfg.chat_pcr_skip_shift_novelty_floor,
        )
    else:
        from orion.memory.recall_skip_gate import RecallSkipGateResult

        gate = RecallSkipGateResult(skip=False, reasons=[])

    if gate.skip:
        pcr = _empty_pcr(phase="skip", retrieval_intent="none", skip_reasons=gate.reasons)
        _apply_pcr_to_ctx(ctx, pcr)
        logger.info(
            "pcr_phase0_skip corr_id=%s reasons=%s",
            correlation_id,
            gate.reasons,
        )
        return pcr, None, {"pcr_phase": "skip", "skip_reasons": gate.reasons}

    recall_step, recall_debug, continuity_digest = await run_recall_step(
        bus,
        source=source,
        ctx=ctx,
        correlation_id=correlation_id,
        recall_cfg=recall_cfg,
        recall_profile=CONTINUITY_PROFILE,
        step_name="pcr_continuity_recall",
        step_order=-1,
        recall_phase="continuity",
        retrieval_intent="continuity",
        # Lived memory makes model calls (median 2.3 s of this recall's 3.1 s): the thin turn has seconds.
        task_hints={"skip_lived_memory": True} if is_thin_turn_route(ctx.get("llm_route")) else None,
        retrieval_query=retrieval_query,
    )
    continuity_text = (continuity_digest or "").strip()
    pcr = PcrChatMemoryV1(
        phase="continuity",
        retrieval_intent="continuity",
        continuity_digest=continuity_text,
        belief_digest="",
        memory_digest=continuity_text,
        skip_reasons=[],
        recall_debug=dict(recall_debug) if isinstance(recall_debug, dict) else {},
    )
    _apply_pcr_to_ctx(ctx, pcr)
    if isinstance(recall_debug, dict) and "eligible_belief_count" in recall_debug:
        ctx["eligible_belief_count"] = recall_debug["eligible_belief_count"]
    # Epic 4: who wrote this turn's continuity thread, and whether the self-echo bound fired.
    # Phase 3 replaces pcr.recall_debug, so the stamp rides on ctx to the grounding capsule.
    authorship = recall_debug.get("continuity_authorship") if isinstance(recall_debug, dict) else None
    if isinstance(authorship, dict):
        ctx[CONTINUITY_AUTHORSHIP_CTX_KEY] = dict(authorship)
    else:
        ctx.pop(CONTINUITY_AUTHORSHIP_CTX_KEY, None)
    logger.info(
        "pcr_phase1_continuity corr_id=%s profile=%s items=%s digest_chars=%s",
        correlation_id,
        CONTINUITY_PROFILE,
        recall_debug.get("count") if isinstance(recall_debug, dict) else 0,
        len(continuity_text),
    )
    return pcr, recall_step, recall_debug if isinstance(recall_debug, dict) else {}


async def run_pcr_phase3(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    ctx: Dict[str, Any],
    correlation_id: str,
    recall_cfg: Dict[str, Any],
    exec_settings: Settings | None = None,
) -> Tuple[PcrChatMemoryV1, StepExecutionResult | None, Dict[str, Any]]:
    """Phase 3 purposeful recall after stance synthesis for chat_general."""
    cfg = exec_settings or settings
    prior = _pcr_from_ctx(ctx)
    continuity_text = (ctx.get("continuity_digest") or (prior.continuity_digest if prior else "") or "").strip()
    hub_lane = hub_chat_lane_from_ctx(ctx)
    thin_turn = is_thin_turn_route(ctx.get("llm_route"))
    if thin_turn or (hub_lane == "quick" and not cfg.chat_pcr_quick_phase3):
        rule_id = "thin_turn" if thin_turn else "quick_lane_disabled"
        pcr = PcrChatMemoryV1(
            phase="continuity",
            retrieval_intent="continuity",
            continuity_digest=continuity_text,
            belief_digest="",
            memory_digest=continuity_text,
            skip_reasons=list(prior.skip_reasons) if prior and prior.phase == "skip" else [],
            recall_debug={
                "pcr_phase": "phase3_skipped",
                "retrieval_intent": "continuity",
                "rule_id": rule_id,
            },
        )
        _apply_pcr_to_ctx(ctx, pcr)
        logger.info(
            "pcr_phase3_skip corr_id=%s reason=%s lane=%s",
            correlation_id,
            rule_id,
            hub_lane,
        )
        return pcr, None, {"pcr_phase": "phase3_skipped", "rule_id": rule_id}

    skip_gate = _skip_gate_from_ctx(ctx)
    stance_brief = _stance_brief_from_ctx(ctx)
    attention_frame = _attention_frame_from_ctx(ctx)
    user_message = _last_user_message(ctx) or str(ctx.get("user_message") or "")

    intent, rule_id = derive_retrieval_intent(
        skip_gate=skip_gate,
        stance_brief=stance_brief,
        attention_frame=attention_frame,
        appraisal=_extract_turn_change_appraisal(ctx),
        hub_chat_lane=hub_chat_lane_from_ctx(ctx),
        user_message=user_message,
        shift_novelty_floor=cfg.chat_pcr_skip_shift_novelty_floor,
        seed_crystallization_id=str(ctx.get("seed_crystallization_id") or "").strip() or None,
        eligible_belief_count=int((ctx.get("eligible_belief_count") or 0)),
        brain_belief_default_enabled=cfg.memory_cognition_brain_belief_default,
    )

    if intent in ("none", "continuity"):
        phase = "skip" if intent == "none" else "continuity"
        pcr = PcrChatMemoryV1(
            phase=phase,  # type: ignore[arg-type]
            retrieval_intent=intent,  # type: ignore[arg-type]
            continuity_digest=continuity_text,
            belief_digest="",
            memory_digest=continuity_text,
            skip_reasons=list(prior.skip_reasons) if prior and prior.phase == "skip" else [],
            recall_debug={"pcr_phase": "phase3_skipped", "retrieval_intent": intent, "rule_id": rule_id},
        )
        _apply_pcr_to_ctx(ctx, pcr)
        logger.info(
            "pcr_phase3_skip corr_id=%s intent=%s rule_id=%s",
            correlation_id,
            intent,
            rule_id,
        )
        return pcr, None, {"pcr_phase": "phase3_skipped", "retrieval_intent": intent, "rule_id": rule_id}

    profile = PROFILE_FOR_INTENT[str(intent)]
    task_mode = str(stance_brief.get("task_mode") or "").strip()
    conversation_frame = str(stance_brief.get("conversation_frame") or "").strip()
    appraisal = _extract_turn_change_appraisal(ctx) or {}
    task_hints = {
        "task_mode": task_mode,
        "conversation_frame": conversation_frame,
        "rule_id": rule_id,
        "shift_kind": str(appraisal.get("shift_kind") or "NONE"),
        "novelty_score": appraisal.get("novelty_score"),
        "hub_chat_lane": hub_chat_lane_from_ctx(ctx),
        "open_loop_ids": [
            str(loop.get("id"))
            for loop in (attention_frame or {}).get("open_loops") or []
            if isinstance(loop, dict) and loop.get("id")
        ],
    }
    seed_id = str(ctx.get("seed_crystallization_id") or "").strip() or None
    recall_step, recall_debug, belief_digest = await run_recall_step(
        bus,
        source=source,
        ctx=ctx,
        correlation_id=correlation_id,
        recall_cfg=recall_cfg,
        recall_profile=profile,
        step_name="pcr_belief_recall",
        step_order=-1,
        recall_phase="purposeful",
        retrieval_intent=str(intent),
        task_hints=task_hints,
        seed_crystallization_id=seed_id,
        retrieval_query=pcr_retrieval_query(ctx),
    )
    belief_text = (belief_digest or "").strip()
    memory_digest = _merge_memory_digest(continuity_text, belief_text)
    pcr = PcrChatMemoryV1(
        phase="purposeful",
        retrieval_intent=intent,  # type: ignore[arg-type]
        continuity_digest=continuity_text,
        belief_digest=belief_text,
        memory_digest=memory_digest,
        skip_reasons=[],
        recall_debug=dict(recall_debug) if isinstance(recall_debug, dict) else {},
    )
    _apply_pcr_to_ctx(ctx, pcr)
    logger.info(
        "pcr_phase3_purposeful corr_id=%s intent=%s profile=%s rule_id=%s digest_chars=%s",
        correlation_id,
        intent,
        profile,
        rule_id,
        len(belief_text),
    )
    return pcr, recall_step, recall_debug if isinstance(recall_debug, dict) else {}
