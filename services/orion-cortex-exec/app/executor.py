# services/orion-cortex-exec/app/executor.py
from __future__ import annotations

"""
Core execution engine for cortex-exec.
Handles recall, planner-react, agent-chain, and LLM Gateway hops over the bus.
"""

import asyncio
import difflib
import inspect
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, get_args, get_origin
from uuid import uuid4

from orion.cognition.prompt_render import prompt_environment

from pydantic import BaseModel, ValidationError

from orion.llm.routes import (
    CORTEX_OVERRIDE_SYSTEM_ROUTES,
    LLM_ROUTE_ALIASES,
    normalize_llm_route,
)
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import AttachmentRefV1, BaseEnvelope, ChatRequestPayload, LLMMessage, ServiceRef
from orion.core.bus.not_kept import nothing_is_kept
from orion.core.bus.rpc_degraded import note_degraded
from orion.schemas.llm_inference_projection import REFUSAL_CLASSES, REQUEST_INVALID_CLASSES
from orion.core.contracts.recall import RecallQueryV1
from orion.cognition.recall_query import (
    cap_retrieval_query,
    recall_query_mode_from_cfg,
    retrieval_query_from_ctx,
)

from orion.schemas.stance_context_prepare import STANCE_PREPARE_REQUESTED_CTX_KEY
from orion.schemas.agents.schemas import DeliberationRequest
from orion.core.verbs import VerbResultV1
from orion.schemas.collapse_mirror import (
    CollapseMirrorEntryV2,
    find_collapse_entry,
    normalize_collapse_entry,
)
from orion.core.verbs.base import VerbContext
from orion.schemas.cortex.schemas import ExecutionPlan, ExecutionStep, PlanExecutionArgs, PlanExecutionRequest, StepExecutionResult
from orion.schemas.telemetry.metacog_trigger import MetacogTriggerV1
from orion.schemas.telemetry.spark_signal import SparkSignalV1
from orion.schemas.telemetry.spark import SparkStateSnapshotV1, SparkTelemetryPayload
from orion.schemas.telemetry.system_health import EquilibriumSnapshotV1
from orion.schemas.telemetry.turn_effect import summarize_turn_effect
from orion.schemas.telemetry.turn_effect_policy import (
    recommend_actions_from_alerts,
    summarize_recommended_actions,
)
from orion.schemas.telemetry.turn_effect_explanations import (
    explain_alerts,
    summarize_explanations,
)
from orion.schemas.state.contracts import StateGetLatestRequest, StateLatestReply
from orion.schemas.chat_stance import ChatStanceBrief
from orion.llm.resource_lease import (
    GATEWAY_POOL_WAIT_OPTION,
    GPU_LEASE_OPTION,
    GPU_LEASE_ROUTE,
    POOL_WAIT_RPC_MARGIN_SEC,
    normalize_gateway_pool_wait_sec,
    normalize_gpu_lease_ref,
)
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.substrate.appraisal import REPAIR_PRESSURE_CONTRACT_METADATA_KEY
from orion.schemas.metacog_patches import MetacogDraftTextPatchV1
from orion.schemas.metacog_entry import (
    MetacogEntryV1,
    MetacogRealState,
    MetacogRepairEvidence,
    MetacogRepairPressure,
    MetacogWhatChanged,
)
from orion.metacog.service import (
    IS_CAUSALLY_DENSE_THRESHOLD,
    compute_causal_density,
    compute_provenance,
)
from orion.metacog.evidence_map import DEFINITION_TAG as METACOG_DEFINITION_TAG
from orion.metacog.evidence_map import EvidenceMapping, map_trigger as map_metacog_trigger
from orion.schemas.platform import CoreEventV1

from orion.cognition.personality.identity_context import build_identity_context, load_identity_file
from .settings import settings
from .clients import LLMGatewayClient, RecallClient
from .pageindex_client import JournalPageIndexClient
from orion.cognition.fast_chat_verbs import FAST_SINGLE_PASS_CHAT_VERBS

from .recall_utils import (
    apply_fast_chat_recall_profile_clamp,
    apply_hub_chat_lane_recall_clamp,
    hub_chat_lane_from_ctx,
    resolve_profile,
    resolve_recall_bus_rpc_wait_sec,
)
from .core_event_cache import format_recent_turn_effect_alerts, get_core_event_cache
from .trace_cache import get_trace_cache
from .chat_stance import (
    build_chat_stance_debug_payload,
    build_chat_stance_inputs,
    compile_speech_contract,
    enforce_chat_stance_quality,
    fallback_chat_stance_brief,
    identity_kernel_with_fallbacks,
    parse_chat_stance_brief_with_debug,
    publish_chat_stance_classification,
    suppress_chat_general_speech_identity_priming,
    apply_lived_self_to_ctx,
    apply_self_definition_to_ctx,
    strip_self_definition_lines,
)
from .admission_cue import admission_cue_for_settings
from orion.thought.stance_quality import EMERGENCE_HAZARD, EMERGENCE_PRIORITY
from orion.situational.context import build_situation_for_ctx
from .world_context import fetch_latest_world_context_capsule

_EMERGENCE_TAGS = frozenset({EMERGENCE_PRIORITY, EMERGENCE_HAZARD})


def _prior_stance_tags(values: list[str]) -> list[str]:
    """First four priority/hazard tags carried to the next turn, minus Epic 3's per-turn tags."""
    return [v for v in values if v not in _EMERGENCE_TAGS][:4]
from .world_context_capsule_cache import get_world_context_capsule_cache
from .llm_lane import resolve_llm_lane_for_step

logger = logging.getLogger("orion.cortex.exec")

_PRIOR_STANCE_CACHE: dict[str, tuple[float, dict]] = {}
_PRIOR_STANCE_LOCK = threading.Lock()
_PRIOR_STANCE_TTL_SECONDS: float = 1800.0  # 30 minutes; mutable for tests
_PRIOR_STANCE_MAX_ENTRIES: int = 1024  # opportunistic-sweep threshold


def _prior_stance_cache_set(session_id: str, summary: dict) -> None:
    """Store compact brief summary keyed by session_id for next-turn carryforward.

    Opportunistically evicts expired entries when the cache grows past a threshold so
    sessions that are written once and never re-read cannot leak unboundedly."""
    with _PRIOR_STANCE_LOCK:
        now = time.monotonic()
        if len(_PRIOR_STANCE_CACHE) > _PRIOR_STANCE_MAX_ENTRIES:
            for _k in [k for k, (ts, _) in _PRIOR_STANCE_CACHE.items() if now - ts > _PRIOR_STANCE_TTL_SECONDS]:
                del _PRIOR_STANCE_CACHE[_k]
        _PRIOR_STANCE_CACHE[session_id] = (now, dict(summary))


def _prior_stance_cache_get(session_id: str) -> dict | None:
    """Return stored brief summary if present and not expired; evict on expiry."""
    with _PRIOR_STANCE_LOCK:
        entry = _PRIOR_STANCE_CACHE.get(session_id)
        if entry is None:
            return None
        ts, summary = entry
        if time.monotonic() - ts > _PRIOR_STANCE_TTL_SECONDS:
            del _PRIOR_STANCE_CACHE[session_id]
            return None
        return dict(summary)


def _load_prior_stance_into_ctx(ctx: Dict[str, Any]) -> None:
    """Load prior-turn stance summary from the session cache into ctx as a TOP-LEVEL
    key so chat_stance_brief.j2 (rendered via ctx.copy()) can carry the prior
    interaction_regime forward. No-op when no session_id or no cached prior."""
    session_id = str(ctx.get("session_id") or "")
    if not session_id:
        return
    prior = _prior_stance_cache_get(session_id)
    if prior:
        ctx["prior_chat_stance_brief"] = prior
        ctx["prior_stance"] = prior


_SYSTEM_TELEMETRY_KEYS = {
    "turn_effect",
    "turn_effect_summary",
    "turn_effect_evidence",
    "change_type_meta",
    "change_type_scores",
    "recommended_actions",
    "recommended_actions_policy",
    "alert_explanations",
    "alert_explanations_summary",
    "trigger_kind",
    "trigger_payload",
    "trigger_correlation_id",
    "trigger_trace_id",
    "trigger_source_service",
    "trigger_source_node",
    "metacog_draft_mode",
    "metacog_draft_rejected_keys",
    "metacog_draft_error",
    "metacog_draft_raw_trigger_null",
    "metacog_draft_fallback_reason",
    "metacog_enrich_fallback_reason",
    "metacog_prompt_chars",
    "metacog_prompt_limit_chars",
    "metacog_prompt_section_sizes",
    "metacog_what_changed_summary_source",
}


_METACOG_DRAFT_CTX_LEN_KEYS: tuple[str, ...] = (
    "context_summary",
    "spark_state_json",
    "turn_effect_json",
    "recent_turn_effect_alerts_json",
    "turn_effect_policy_json",
    "turn_effect_explanations_json",
    "metacog_biometrics_cue",
    "metacog_substrate_cue",
    "trigger_upstream_json",
    "recent_trend_signals_json",
    "metacog_event_evidence",
)

def _filter_world_context_capsule(
    candidate: dict[str, Any] | None,
    *,
    min_confidence: float,
    max_topics: int,
    max_age_hours: int,
    politics_default: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    diag = {
        "capsule_age_hours": None,
        "capsule_filtered_reason": "none",
        "stance_world_context_items_used": 0,
        "politics_context_suppressed": True,
    }
    if not isinstance(candidate, dict):
        diag["capsule_filtered_reason"] = "missing_capsule"
        return None, diag
    generated_at = candidate.get("generated_at")
    if isinstance(generated_at, str):
        try:
            gen_dt = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
            diag["capsule_age_hours"] = max(0.0, (datetime.now(timezone.utc) - gen_dt).total_seconds() / 3600.0)
        except Exception:
            diag["capsule_filtered_reason"] = "invalid_generated_at"
    topics = candidate.get("salient_topics") if isinstance(candidate.get("salient_topics"), list) else []
    filtered = []
    for topic in topics:
        if not isinstance(topic, dict):
            continue
        if topic.get("expires_at"):
            try:
                if datetime.fromisoformat(str(topic.get("expires_at")).replace("Z", "+00:00")) <= datetime.now(timezone.utc):
                    continue
            except Exception:
                continue
        if bool(topic.get("disputed")):
            continue
        if bool(topic.get("do_not_volunteer")) and politics_default == "only_when_requested":
            diag["politics_context_suppressed"] = True
        confidence = float(topic.get("confidence") or 0.0)
        if confidence < min_confidence:
            continue
        filtered.append(topic)
        if len(filtered) >= max_topics:
            break
    if diag["capsule_age_hours"] is not None and float(diag["capsule_age_hours"]) > float(max_age_hours):
        diag["capsule_filtered_reason"] = "capsule_expired"
        return None, diag
    if not filtered:
        diag["capsule_filtered_reason"] = "no_eligible_topics"
        return None, diag
    out = dict(candidate)
    out["salient_topics"] = filtered
    diag["stance_world_context_items_used"] = len(filtered)
    return out, diag

_SYSTEM_ALERT_TAG_PREFIX = "metacog.alert"

_METACOG_DRAFT_ALLOWED_KEYS = set(MetacogDraftTextPatchV1.model_fields.keys())


def _merge_telemetry_system_owned(base: Any, patch: Any) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    if isinstance(base, dict):
        merged.update(base)
    if isinstance(patch, dict):
        for key, value in patch.items():
            if key in _SYSTEM_TELEMETRY_KEYS:
                continue
            merged[key] = value
    return merged


def _alert_tags_from_recent_alerts(alerts: List[Dict[str, Any]]) -> List[str]:
    if not alerts:
        return []
    tags = set()
    for alert in alerts:
        rule = alert.get("rule")
        severity = alert.get("severity")
        if rule:
            tags.add(f"{_SYSTEM_ALERT_TAG_PREFIX}.{rule}")
        if severity:
            tags.add(f"{_SYSTEM_ALERT_TAG_PREFIX}.sev.{severity}")
    return sorted(tags)


def _merge_system_tags(existing: Any, system_tags: List[str]) -> List[str]:
    tags: List[str] = []
    if isinstance(existing, list):
        for tag in existing:
            if isinstance(tag, str) and tag not in tags:
                tags.append(tag)
    for tag in system_tags:
        if tag not in tags:
            tags.append(tag)
    return tags


def _truncate_text(value: Any, max_chars: int) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


_METACOG_REASONING_EXCERPT_LIMIT = 500


def _metacog_reasoning_excerpt(text: Any, *, limit: int = _METACOG_REASONING_EXCERPT_LIMIT) -> Optional[str]:
    """Truncate raw reasoning_content into MetacogRealState.reasoning_excerpt.

    Same clip pattern as orion/memory/turn_change_classify.py::_clip_pair
    (strip, then hard-truncate with a trailing ellipsis if it overflows).
    """
    s = str(text or "").strip()
    if not s:
        return None
    if len(s) <= limit:
        return s
    return s[: limit - 3] + "..."


def _prior_step_result_count(value: Any) -> int:
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        return len(value)
    return 0


def _detect_internal_scaffolding_markers(text: str) -> List[str]:
    lowered = str(text or "").lower()
    markers: List[str] = []
    checks = {
        "system_directive": ("you are ", "system prompt", "developer instruction"),
        "policy_meta": ("do not reveal", "internal instruction", "non-goals"),
        "planner_meta": ("delegate_tool_execution", "plan_only", "return_trace"),
        "tool_scaffold": ("toolset summary", "return your normal council output contract"),
    }
    for key, needles in checks.items():
        if any(needle in lowered for needle in needles):
            markers.append(key)
    return markers


def _sanitize_final_input_blob(text: str) -> str:
    cleaned_lines: List[str] = []
    for line in str(text or "").splitlines():
        lowered = line.strip().lower()
        if lowered.startswith("you are "):
            continue
        if "return your normal council output contract" in lowered:
            continue
        if "developer instruction" in lowered:
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _log_grounding_snapshot(
    *,
    component: str,
    ctx: Dict[str, Any],
    correlation_id: str,
    text_source: str,
    payload_text: str,
    recall_included: bool,
) -> None:
    snippet = "" if nothing_is_kept() else _truncate_text(payload_text or "", 220) or ""
    scaffolding_markers = _detect_internal_scaffolding_markers(payload_text or "")
    logger.info(
        "grounding_snapshot component=%s corr_id=%s trace_id=%s session_id=%s text_source=%s text_head=%r prior_step_results_count=%s recall_included=%s scaffolding_markers=%s",
        component,
        correlation_id,
        ctx.get("trace_id"),
        ctx.get("session_id"),
        text_source,
        snippet,
        _prior_step_result_count(ctx.get("prior_step_results")),
        recall_included,
        scaffolding_markers,
    )


def _truncate_list(values: Any, max_items: int, max_chars: int) -> List[str]:
    if not isinstance(values, list):
        return []
    truncated: List[str] = []
    for item in values[:max_items]:
        text = _truncate_text(item, max_chars)
        if text:
            truncated.append(text)
    return truncated


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _resolve_llm_chat_max_tokens(step: ExecutionStep, ctx: Dict[str, Any]) -> Tuple[int, Optional[int], str]:
    requested = _safe_int(ctx.get("max_tokens"))
    if requested is not None and requested > 0:
        return requested, requested, "ctx.max_tokens"
    # A verbatim caller (topic foundry, memory classify) names max_tokens inside
    # options. Orch does not hoist that dict onto ctx. Other verbs keep the
    # per-verb cap below: several of them already put a budget in options that
    # this function has been ignoring on purpose.
    if _caller_messages_verbatim(ctx):
        requested = _safe_int(_verbatim_option(ctx, "max_tokens"))
        if requested is not None and requested > 0:
            return requested, requested, "options.max_tokens"

    if step.verb_name == "dream_cycle" and step.step_name == "dream_synthesis":
        return int(settings.llm_dream_max_tokens), requested, "settings.llm_dream_max_tokens"

    if step.verb_name == "chat_quick":
        return int(settings.llm_chat_quick_max_tokens), requested, "settings.llm_chat_quick_max_tokens"

    if step.verb_name == "chat_kids_story":
        return int(settings.llm_chat_quick_max_tokens), requested, "settings.llm_chat_quick_max_tokens"

    if step.verb_name == "chat_general" and step.step_name == "synthesize_chat_stance_brief":
        return int(settings.llm_chat_quick_max_tokens), requested, "settings.llm_chat_quick_max_tokens_stance_brief"

    if step.verb_name == "chat_general" and step.step_name == "llm_chat_general":
        return int(settings.llm_chat_general_max_tokens), requested, "settings.llm_chat_general_max_tokens"

    # journal.compose returns strict JSON; recall-heavy prompts need a general-lane budget or the
    # model hits max_tokens mid-object (finish_reason=length) and structured output is rejected.
    if step.verb_name == "journal.compose" and step.step_name == "draft_journal_entry":
        return int(settings.llm_chat_general_max_tokens), requested, "settings.llm_chat_general_max_tokens_journal_compose"

    if step.verb_name == "github_compactor_digest_v1":
        return int(settings.llm_chat_general_max_tokens), requested, "settings.llm_chat_general_max_tokens_github_compactor_digest"

    if step.verb_name == "curiosity_compactor_digest_v1":
        return 3000, requested, "curiosity_compactor_digest_budget"

    # The supervisor asks for 6000 in options, which are not read here: without this the default (512) applies.
    if step.verb_name == "curiosity_hop_reading":
        return 6000, requested, "curiosity_hop_reading_budget"

    # Orion's standing picture (orion/understanding): up to 8 claims, each with what it expects and what ends it, and up to 6
    # answers to guesses that went wrong. A reply that is cut off is lost whole.
    if step.verb_name == "mind_understanding_v1":
        return 2400, requested, "understanding_budget"

    # Its grader, and the guesses made from it (orion/expecting): the budget they were benchmarked and replayed with.
    if step.verb_name in {"understanding_grade_v1", "mind_expecting_v1"}:
        return 1600, requested, "understanding_budget"

    # Which memories a reply used (orion/living_memory/reading.py): a short list of quotes.
    if step.verb_name == "memory_use_reading_v1":
        return 700, requested, "memory_use_reading_budget"
    # Work Prime commissions (orion/exploration/investigation.py, orion/curiosity/replica/review.py): one small JSON object.
    if step.verb_name in {"investigate_thread", "review_finding"}:
        return 1200, requested, "commission_budget"

    if step.verb_name == "chat_history_compactor_digest_v1":
        return int(settings.llm_chat_general_max_tokens), requested, "settings.llm_chat_general_max_tokens_chat_history_compactor_digest"

    if step.verb_name == "memory_graph_suggest" and step.step_name == "llm_memory_graph_suggest":
        return int(settings.llm_memory_graph_suggest_max_tokens), requested, "settings.llm_memory_graph_suggest_max_tokens"

    # Unified turn 5b/5c return strict JSON; default 512 truncates mid-object (finish_reason=length).
    if step.verb_name in {"harness_finalize_reflect", "orion_response_repair"}:
        return int(settings.llm_chat_general_max_tokens), requested, "settings.llm_chat_general_max_tokens_harness_finalize"

    # stance_react (unified-turn stance evaluation, ThoughtEventV1 strict JSON): same
    # disease as the four verbs above, discovered alongside the 2026-08-20 llm_route
    # gap fix (this verb was ALSO missing from that mapping, silently defaulting to
    # `None` -> gateway's "quick" fallback route). Live-confirmed same incident: even
    # after the route fix, corr=3cafe6db-36b4-476d-9e62-11f88c6c34b8 still hit
    # finish_reason=length/emitted_chars=0 at the 512-token default -- the strict-JSON
    # ThoughtEventV1 payload was truncated mid-object before it could close, so
    # extract_stance_react_payload() (services/orion-thought/app/bus_listener.py) found
    # nothing usable in any checked field and the turn deferred. Same fix as its four
    # siblings above, not a bespoke budget.
    if step.verb_name == "stance_react":
        return int(settings.llm_chat_general_max_tokens), requested, "settings.llm_chat_general_max_tokens_stance_react"

    return int(settings.llm_chat_max_tokens_default), requested, "settings.llm_chat_max_tokens_default"


# Irregular-spacing aliases for patch key normalization, keyed by the raw key
# with internal spaces collapsed to single underscores (see _normalize_patch_key).
# Currently empty: Enrich's score-patch fields (the only ones needing entries
# here) were removed 2026-07-28 along with MetacogEnrichScorePatchV1. Kept as a
# live mechanism, not deleted, for the next patch schema that needs it.
_PATCH_KEY_ALIASES: Dict[str, str] = {}


def _normalize_patch_key(key: Any) -> str:
    raw = str(key or "").strip()
    raw = raw.replace(" ", "_")
    raw = re.sub(r"_+", "_", raw)
    if raw in _PATCH_KEY_ALIASES:
        raw = _PATCH_KEY_ALIASES[raw]
    return raw


def _join_patch_path(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _resolve_patch_model(annotation: Any) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin is Union:
        for arg in get_args(annotation):
            model_cls = _resolve_patch_model(arg)
            if model_cls is not None:
                return model_cls
    return None


def _sanitize_patch_dict(
    raw: Dict[str, Any],
    *,
    model: type[BaseModel],
    path: str = "",
) -> tuple[Dict[str, Any], list[str]]:
    if not isinstance(raw, dict):
        return {}, [path or "<root>"]
    sanitized: Dict[str, Any] = {}
    stripped: list[str] = []
    fields = model.model_fields
    for key, value in raw.items():
        normalized_key = _normalize_patch_key(key)
        field = fields.get(normalized_key)
        if not field:
            stripped.append(_join_patch_path(path, normalized_key))
            continue
        nested_model = _resolve_patch_model(field.annotation)
        if nested_model and isinstance(value, dict):
            nested_path = _join_patch_path(path, normalized_key)
            nested_value, nested_stripped = _sanitize_patch_dict(
                value,
                model=nested_model,
                path=nested_path,
            )
            sanitized[normalized_key] = nested_value
            stripped.extend(nested_stripped)
        else:
            sanitized[normalized_key] = value
    return sanitized, stripped


def _sanitize_patch_payload(
    raw: Any,
    *,
    model: type[BaseModel],
) -> tuple[Dict[str, Any], list[str]]:
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        raw = _loose_json_extract(text) or {}
    if not isinstance(raw, dict):
        return {}, ["<root>"]
    return _sanitize_patch_dict(raw, model=model)


def _set_metacog_draft_telemetry(
    entry_dict: Dict[str, Any],
    *,
    mode: str,
    rejected_keys: list[str] | None = None,
    error: str | None = None,
    raw_trigger_null: bool = False,
    fallback_reason: str | None = None,
    prompt_chars: int | None = None,
    prompt_limit_chars: int | None = None,
    section_sizes: Dict[str, int] | None = None,
    ctx_trim_applied: list[str] | None = None,
    biometrics_cue_chars: int | None = None,
) -> None:
    state_snapshot = entry_dict.get("state_snapshot")
    if not isinstance(state_snapshot, dict):
        state_snapshot = {}
    telemetry = _merge_telemetry_system_owned(state_snapshot.get("telemetry"), None)
    telemetry["metacog_draft_mode"] = mode
    telemetry["metacog_draft_rejected_keys"] = rejected_keys or []
    telemetry["metacog_draft_error"] = error
    telemetry["metacog_draft_raw_trigger_null"] = bool(raw_trigger_null)
    if fallback_reason:
        telemetry["metacog_draft_fallback_reason"] = fallback_reason
    if prompt_chars is not None:
        telemetry["metacog_prompt_chars"] = int(prompt_chars)
    if prompt_limit_chars is not None:
        telemetry["metacog_prompt_limit_chars"] = int(prompt_limit_chars)
    if section_sizes:
        telemetry["metacog_prompt_section_sizes"] = dict(section_sizes)
    if ctx_trim_applied:
        telemetry["metacog_ctx_trim_applied"] = list(ctx_trim_applied)
    if biometrics_cue_chars is not None:
        telemetry["metacog_biometrics_cue_chars"] = int(biometrics_cue_chars)
    state_snapshot["telemetry"] = telemetry
    entry_dict["state_snapshot"] = state_snapshot


def _postprocess_metacog_draft_summary(entry_dict: Dict[str, Any], *, draft_mode: str) -> None:
    if draft_mode == "fallback":
        summary_source = "fallback_generated"
    else:
        summary_source = "draft_missing_summary"
        # The draft no longer authors what_changed (publish computes it from
        # evidence), so the base entry's what_changed is the fallback template's
        # and must not win over the draft's own summary.
        if entry_dict.get("summary"):
            entry_dict["what_changed_summary"] = _truncate_text(entry_dict.get("summary"), 2000)
            summary_source = "summary"
        else:
            entry_dict["what_changed_summary"] = "draft_missing_summary"

    state_snapshot = entry_dict.get("state_snapshot")
    if not isinstance(state_snapshot, dict):
        state_snapshot = {}
    telemetry = _merge_telemetry_system_owned(state_snapshot.get("telemetry"), None)
    telemetry["metacog_what_changed_summary_source"] = summary_source
    state_snapshot["telemetry"] = telemetry
    entry_dict["state_snapshot"] = state_snapshot


def _validate_draft_patch_per_field(
    filtered: Dict[str, Any],
) -> tuple[MetacogDraftTextPatchV1 | None, list[str]]:
    """Validate the draft patch, dropping only the fields that fail.

    One wrong-shaped field (e.g. tags_suggested as a string) must not discard a
    usable summary. But a draft is only real if a non-empty summary survives --
    checked on every path, including a first-try success on an empty patch
    (e.g. the model sent only a stripped what_changed). Otherwise returns
    (None, invalid) so the caller records a real fallback: publish then uses the
    evidence-derived summary, and the baseline firebreak still applies, instead
    of the fallback template's text being published as LLM output.
    """
    invalid: list[str] = []
    try:
        patch = MetacogDraftTextPatchV1.model_validate(filtered)
    except ValidationError as exc:
        invalid = sorted({str(err["loc"][0]) for err in exc.errors() if err.get("loc")}) or ["<root>"]
        try:
            patch = MetacogDraftTextPatchV1.model_validate(
                {k: v for k, v in filtered.items() if k not in invalid}
            )
        except ValidationError:
            return None, invalid
    if not str(patch.summary or "").strip():
        return None, invalid or ["summary:missing"]
    return patch, invalid


def _apply_draft_patch(entry_dict: Dict[str, Any], patch: MetacogDraftTextPatchV1) -> None:
    entry_dict["mantra"] = _truncate_text(patch.mantra, 2000) or entry_dict.get("mantra")
    entry_dict["summary"] = _truncate_text(patch.summary, 2000) or entry_dict.get("summary")

    if patch.tags_suggested:
        state_snapshot = entry_dict.get("state_snapshot")
        if not isinstance(state_snapshot, dict):
            state_snapshot = {}
        telemetry = _merge_telemetry_system_owned(state_snapshot.get("telemetry"), None)
        telemetry["tags_suggested"] = _truncate_list(patch.tags_suggested, 12, 2000)
        state_snapshot["telemetry"] = telemetry
        entry_dict["state_snapshot"] = state_snapshot


def _metacog_trigger_lineage(ctx: Dict[str, Any]) -> Dict[str, Optional[str]]:
    trigger = ctx.get("trigger") if isinstance(ctx.get("trigger"), dict) else {}
    upstream = trigger.get("upstream") if isinstance(trigger.get("upstream"), dict) else {}

    chat_corr = ctx.get("chat_correlation_id")
    trigger_corr = ctx.get("trigger_correlation_id") or chat_corr or ctx.get("correlation_id")
    trigger_trace = ctx.get("trigger_trace_id") or ctx.get("trace_id")

    trigger_kind = str(trigger.get("trigger_kind") or "").strip() or "unknown"
    if chat_corr:
        trigger_kind = "chat_turn"
    elif str(ctx.get("trigger_source") or "").lower() == "heartbeat":
        trigger_kind = "heartbeat"
    elif str(trigger.get("trigger_kind") or "").lower() == "heartbeat":
        trigger_kind = "heartbeat"

    return {
        "trigger_kind": trigger_kind,
        "trigger_correlation_id": str(trigger_corr) if trigger_corr is not None else None,
        "trigger_trace_id": str(trigger_trace) if trigger_trace is not None else None,
        "trigger_source_service": str(ctx.get("trigger_source_service") or upstream.get("source_service") or "")
        or None,
        "trigger_source_node": str(ctx.get("trigger_source_node") or upstream.get("source_node") or "") or None,
    }


def _metacog_trigger_kind(ctx: Dict[str, Any]) -> str:
    trigger_kind = ctx.get("trigger_kind")
    if isinstance(trigger_kind, str) and trigger_kind.strip():
        return trigger_kind
    trigger = ctx.get("trigger") if isinstance(ctx.get("trigger"), dict) else {}
    return str(trigger.get("trigger_kind") or "unknown")


def _ensure_metacog_entry_id(ctx: Dict[str, Any]) -> str:
    entry_id = str(ctx.get("metacog_entry_id") or uuid4())
    trigger_corr = ctx.get("trigger_correlation_id")
    if trigger_corr and str(trigger_corr) == entry_id:
        entry_id = str(uuid4())
    ctx["metacog_entry_id"] = entry_id
    return entry_id


def _apply_metacog_system_fields(entry_dict: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    entry_id = _ensure_metacog_entry_id(ctx)
    entry_dict["id"] = entry_id
    entry_dict["event_id"] = entry_id
    entry_dict["trigger"] = _metacog_trigger_kind(ctx)
    entry_dict.pop("correlation_id", None)

    state_snapshot = entry_dict.get("state_snapshot")
    if not isinstance(state_snapshot, dict):
        state_snapshot = {}
    telemetry = _merge_telemetry_system_owned(state_snapshot.get("telemetry"), None)
    trigger_payload = ctx.get("trigger")
    if isinstance(trigger_payload, dict):
        telemetry["trigger_payload"] = trigger_payload
    lineage = _metacog_trigger_lineage(ctx)
    telemetry["trigger_kind"] = lineage.get("trigger_kind")
    telemetry["trigger_correlation_id"] = lineage.get("trigger_correlation_id")
    telemetry["trigger_trace_id"] = lineage.get("trigger_trace_id")
    if lineage.get("trigger_source_service"):
        telemetry["trigger_source_service"] = lineage.get("trigger_source_service")
    if lineage.get("trigger_source_node"):
        telemetry["trigger_source_node"] = lineage.get("trigger_source_node")
    state_snapshot["telemetry"] = telemetry
    entry_dict["state_snapshot"] = state_snapshot
    return entry_dict


def _default_biometrics_context(*, status: str, reason: str) -> Dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "as_of": None,
        "freshness_s": None,
        "constraint": "NONE",
        "cluster": {
            "composite": {"strain": 0.0, "homeostasis": 0.0, "stability": 1.0},
            "trend": {
                "strain": {"trend": 0.5, "volatility": 0.0, "spike_rate": 0.0},
                "homeostasis": {"trend": 0.5, "volatility": 0.0, "spike_rate": 0.0},
                "stability": {"trend": 0.5, "volatility": 0.0, "spike_rate": 0.0},
            },
        },
        "nodes": {},
        "summary": None,
        "induction": None,
    }


_METACOG_BIOMETRICS_CUE_DRAFT_MAX_CHARS = 350


def _metacog_cluster_composites(biometrics: Dict[str, Any]) -> Dict[str, float]:
    cluster = biometrics.get("cluster") if isinstance(biometrics.get("cluster"), dict) else {}
    composite = cluster.get("composite") if isinstance(cluster.get("composite"), dict) else {}
    composites = cluster.get("composites") if isinstance(cluster.get("composites"), dict) else {}
    merged = dict(composites)
    merged.update({k: v for k, v in composite.items() if k not in merged})
    out: Dict[str, float] = {}
    for key in ("strain", "homeostasis", "stability"):
        raw = merged.get(key)
        if raw is not None:
            try:
                out[key] = round(float(raw), 2)
            except (TypeError, ValueError):
                continue
    return out


def _metacog_cue_freshness_s(biometrics: Dict[str, Any]) -> int | None:
    freshness = biometrics.get("freshness_s")
    if freshness is not None:
        try:
            return int(round(float(freshness)))
        except (TypeError, ValueError):
            pass
    age_ms = biometrics.get("age_ms")
    if age_ms is not None:
        try:
            return int(round(float(age_ms) / 1000.0))
        except (TypeError, ValueError):
            pass
    return None


def _metacog_biometrics_cue(ctx: Dict[str, Any]) -> str:
    """Single-pass pipeline only (Draft; Enrich's richer per-node cue variant
    removed 2026-07-28 along with the Enrich step itself)."""
    biometrics = ctx.get("biometrics")
    if not isinstance(biometrics, dict):
        payload: Dict[str, Any] = {"status": "missing", "reason": "no_biometrics_ctx"}
        return json.dumps(payload, separators=(",", ":"))

    status = str(biometrics.get("status") or "missing")
    cluster = biometrics.get("cluster") if isinstance(biometrics.get("cluster"), dict) else {}
    constraint = str(biometrics.get("constraint") or cluster.get("constraint") or "NONE")
    composites = _metacog_cluster_composites(biometrics)

    draft_payload: Dict[str, Any] = {
        "status": status,
        "constraint": constraint,
        **composites,
    }
    # Fleet power, in watts. Every other number in this cue is a normalised 0-1 pressure --
    # useful for "is something strained", useless for "what does thinking cost". This is the
    # one quantity here that Juniper actually pays, and the only reason it can be surfaced is
    # that the cluster now carries raw units alongside the bands (ROADMAP B1).
    #
    # `_partial` names the nodes excluded from the sum. It ships whenever coverage is
    # incomplete, because a fleet wattage missing a whole machine (circe has no reachable BMC)
    # would otherwise read as the total.
    fleet = cluster.get("measurements") if isinstance(cluster.get("measurements"), dict) else {}
    chassis_watts = fleet.get("chassis_watts")
    if isinstance(chassis_watts, (int, float)):
        draft_payload["fleet_watts"] = round(float(chassis_watts))
        missing = cluster.get("measurements_missing")
        absent = missing.get("chassis_watts") if isinstance(missing, dict) else None
        if absent:
            draft_payload["fleet_watts_partial"] = list(absent)
    # The binding constraint, and where. `strain` in this same cue is the MEAN of seven
    # pressures, so it reports 0.44 on a node whose `power` is pegged at 1.000 -- Orion reading
    # only that would conclude its body is fine while a resource is full. This is the max over
    # all eleven, with the channel and node named so the number can be acted on rather than
    # just felt. `strain` is left in place and unchanged; the two are different reductions of
    # the same pressures and both are shown.
    peak = cluster.get("peak_pressure")
    if isinstance(peak, (int, float)) and not isinstance(peak, bool):
        draft_payload["peak"] = round(float(peak), 2)
        channel = cluster.get("peak_pressure_channel")
        node = cluster.get("peak_pressure_node")
        if isinstance(channel, str) and channel:
            draft_payload["peak_at"] = f"{node}.{channel}" if isinstance(node, str) and node else channel
    # ROADMAP A5: the one number in this cue that is not about the body -- whether Orion's own
    # background thinking was made to wait for a slot, and for how long. Every other signal here
    # is a hardware pressure; this is the opportunity cost, which is what Juniper actually pays
    # (roadmap §2A). `of` ships beside `n` on purpose: "asked 294 times, never waited" and
    # "made no background requests" are different facts and would otherwise be the same zero.
    # The key is absent when the gateway could not be read -- see admission_cue.py.
    admission = ctx.get("admission")
    if isinstance(admission, dict) and admission:
        draft_payload["waited"] = admission
    freshness_s = _metacog_cue_freshness_s(biometrics)
    if freshness_s is not None:
        draft_payload["freshness_s"] = freshness_s
    cue = json.dumps(draft_payload, separators=(",", ":"))
    if len(cue) > _METACOG_BIOMETRICS_CUE_DRAFT_MAX_CHARS:
        # `waited` survives the overrun fallback, unlike `peak`/`fleet_watts`/`freshness_s`.
        # Not favouritism: an ABSENT `waited` key is a load-bearing signal in its own right --
        # admission_cue.py defines it as "the gateway could not be read". Dropping a
        # successfully-read, possibly non-zero deferral count here would manufacture a false
        # "unknown" with no trace, where dropping `peak` merely omits a number. It is also the
        # smallest key in the payload, so it is the cheapest one to keep.
        minimal: Dict[str, Any] = {"status": status, **composites}
        if isinstance(admission, dict) and admission:
            minimal["waited"] = admission
        cue = json.dumps(minimal, separators=(",", ":"))
    if len(cue) > _METACOG_BIOMETRICS_CUE_DRAFT_MAX_CHARS:
        cue = json.dumps({"status": status}, separators=(",", ":"))
    return cue


def _metacog_messages(
    prompt: str,
    *,
    allowed_keys: set[str],
) -> List[Dict[str, Any]]:
    """
    Force "schema-mode": system prompt + explicit user instruction.
    Avoids the model going into explanation/chat mode. Single-pass pipeline
    only (Draft; Enrich removed 2026-07-28) -- no phase branching needed.
    """
    allowed_list = ", ".join(sorted(allowed_keys))
    subkeys = "summary, evidence"
    instruction = (
        "Return ONE JSON object only. "
        f"It must contain ONLY these top-level keys: {allowed_list}. "
        f"For nested structures, only include documented subkeys (e.g., {subkeys}). "
        "No markdown, no code fences, no extra keys."
    )
    return [
        {"role": "system", "content": str(prompt or "").strip() or " "},
        {
            "role": "user",
            "content": instruction,
        },
    ]


def _metacog_event_evidence_cue(mapping: EvidenceMapping) -> str:
    """Compact, deterministic rendering of the event's own evidence for the
    draft prompt (replaces the flat zen_state/pressure lines, which sat at
    zen_score 0.965 +/- 0.01 and drove "zen persists" narration)."""
    lines = [f"severity={mapping.severity} magnitude={mapping.magnitude:.2f}"]
    lines += [f"- {e}" for e in mapping.evidence]
    if mapping.touches:
        lines.append("touches: " + ", ".join(mapping.touches[:8]))
    return "\n".join(lines)


# Anti-echo guard for the metacog draft prompt's one-shot example
# (orion/cognition/prompts/log_orion_metacognition_draft.j2 <example_json>). A small,
# low-temperature model (Qwen3 8B, temperature=0.35 on the atlas-metacog lane) shown
# one example JSON tends to just return it instead of writing something grounded in
# the real trigger evidence. Confirmed live 2026-09-03: 68% of all orion_metacog rows
# (100% of trigger_kind=relational, 74% of telemetry_anomaly, 62% of transport)
# carried the prompt's *previous* example text verbatim, across every trigger_kind and
# every timestamp, despite each trigger's upstream evidence being genuinely distinct
# (the gates that build TRIGGER EVIDENCE -- e.g. orion-equilibrium-service's *_metacog_gate.py --
# already translate real substrate signal correctly; the failure is entirely in this
# LLM step treating the demonstration as the answer).
#
# Kept as constants rather than inlined in the template so this guard and the
# template's example provably cannot drift apart:
# test_metacog_draft_prompt_example_matches_echo_guard_constants (in
# tests/test_metacog_two_pass_draft.py) asserts the .j2 file's <example_json>
# summary/mantra equal these exact strings.
_METACOG_DRAFT_EXAMPLE_SUMMARY = (
    "Clarity band read high while novelty stayed low -- steady, not sedated."
)
_METACOG_DRAFT_EXAMPLE_MANTRA = "Note the calm; don't mistake it for silence."
_METACOG_DRAFT_EXAMPLE_SUMMARY_CF = _METACOG_DRAFT_EXAMPLE_SUMMARY.strip().casefold()
_METACOG_DRAFT_EXAMPLE_MANTRA_CF = _METACOG_DRAFT_EXAMPLE_MANTRA.strip().casefold()

# A model that lightly rewords the example instead of copying it verbatim is still an
# echo, not a real answer -- confirmed live: several of the historical boilerplate
# variants in orion_metacog (e.g. "Observing with calm coherence, a subtle shift
# toward clarity.") are near-paraphrases of a PRIOR version of this same example, not
# independently generated content. difflib's ratio() is a deterministic, stdlib-only
# similarity measure -- no fuzzy-match dependency, no LLM judge -- and 0.75 on BOTH
# fields is empirically wide enough to catch a light reword of the example while
# leaving distinct real content (including other genuinely calm/steady narrations)
# well clear, per the threshold check run against real and synthetic candidates
# during review of this patch.
_METACOG_DRAFT_EXAMPLE_ECHO_SIMILARITY_THRESHOLD = 0.75


def _is_metacog_draft_example_echo(patch: "MetacogDraftTextPatchV1") -> bool:
    """True when the draft patch is an exact-or-near-duplicate echo of the prompt's
    own one-shot example -- i.e. the model returned (or lightly reworded) the
    demonstration, not a real answer grounded in this trigger's evidence."""
    summary = (patch.summary or "").strip().casefold()
    mantra = (patch.mantra or "").strip().casefold()
    if not summary or not mantra:
        return False
    summary_ratio = difflib.SequenceMatcher(None, summary, _METACOG_DRAFT_EXAMPLE_SUMMARY_CF).ratio()
    mantra_ratio = difflib.SequenceMatcher(None, mantra, _METACOG_DRAFT_EXAMPLE_MANTRA_CF).ratio()
    return (
        summary_ratio >= _METACOG_DRAFT_EXAMPLE_ECHO_SIMILARITY_THRESHOLD
        and mantra_ratio >= _METACOG_DRAFT_EXAMPLE_ECHO_SIMILARITY_THRESHOLD
    )


def _fallback_metacog_draft(ctx: Dict[str, Any]) -> CollapseMirrorEntryV2:
    """
    If the LLM returns non-JSON, produce a valid baseline draft so the pipeline continues.
    """
    trig = ctx.get("trigger") or {}
    trigger_kind = _metacog_trigger_kind(ctx)
    reason = str(trig.get("reason") or "unknown")
    pressure = trig.get("pressure")
    zen_state = str(trig.get("zen_state") or "unknown")

    hint = ctx.get("phi_hint") or {}
    vb = str(hint.get("valence_band") or "unknown")
    vd = str(hint.get("valence_dir") or "unknown")
    eb = str(hint.get("energy_band") or "unknown")
    cb = str(hint.get("coherence_band") or "unknown")
    nb = str(hint.get("novelty_band") or "unknown")

    # Type is system-filled, never LLM-chosen (the draft prompt
    # orion/cognition/prompts/log_orion_metacognition_draft.j2 explicitly forbids
    # the LLM from emitting `type`), and this is the *only* construction site for
    # it -- the successful-draft path seeds its base_entry from this function too
    # and only overlays summary/mantra/what_changed/tags_suggested on top. So
    # every published entry's `type`, fallback or not, is decided right here.
    #
    # trigger_kind is consulted FIRST (2026-07-30, Missing Question 6 of
    # docs/superpowers/specs/2026-07-28-collapse-mirror-generative-triggers-design.md):
    # before this, the guess was keyed only on phi bands and ignored trigger_kind
    # entirely, so its only reachable outputs were idle/turbulence/flow and
    # "epiphany" was dead code no branch could produce. The generative insight
    # kind carries a far more direct claim about what the entry *is* than a
    # phi-band coincidence does, so it wins. Its target type already has a
    # real change_type mapping in DEFAULT_CHANGE_TYPE_BY_ENTRY_TYPE
    # (orion/schemas/collapse_mirror.py) -- no schema change needed.
    #
    # A trigger_kind=="flow" branch lived here until 2026-10-10, when its only
    # producer (orion-equilibrium-service's flow gate) was retired -- its
    # plateau was the field's idle rest state. type="flow" is still reachable
    # from the phi-band guess below, as it always was.
    # Normalized on the comparison side: _metacog_trigger_kind returns the raw
    # string unstripped/uncased, so " Insight" from any future producer would
    # otherwise silently miss and fall through to the phi-band guess.
    normalized_kind = trigger_kind.strip().lower()
    if normalized_kind == "insight":
        typ = "epiphany"
    else:
        # crude but stable type guess (unchanged fallback for every other kind)
        typ = "idle"
        if cb == "low" or nb == "high":
            typ = "turbulence"
        elif eb in ("moderate", "high") and cb in ("medium", "high"):
            typ = "flow"

    observer_state = [
        "metacog",
        f"energy:{eb}",
        f"clarity:{cb}",
        f"overload:{nb}",
        f"valence:{vb}",
    ]

    field_res = f"φ:{vb}-{vd}, energy:{eb}, clarity:{cb}, overload:{nb}; zen={zen_state}"

    entry_id = _ensure_metacog_entry_id(ctx)
    entry = CollapseMirrorEntryV2(
        event_id=entry_id,
        id=entry_id,
        observer="orion",
        trigger=trigger_kind,
        observer_state=observer_state,
        field_resonance=field_res,
        type=typ,
        emergent_entity="Fallback Baseline",
        summary=f"Fallback mirror draft. Trigger={trigger_kind} ({reason}); {field_res}.",
        mantra="Compress truth; keep the imprint.",
        causal_echo=None,
        timestamp=None,  # system fills
        environment=None,
        snapshot_kind="baseline",
        what_changed_summary="fallback_generated",
        what_changed={
            "summary": "LLM returned non-JSON; fallback draft constructed.",
            "previous_state": None,
            "new_state": None,
            "evidence": [
                f"trigger={trigger_kind}",
                f"pressure={pressure}",
                f"phi={vb}-{vd} energy={eb} clarity={cb} overload={nb}",
            ],
        },
        pattern_candidate=None,
        resonance_signature=f"{typ}: Fallback Baseline | Δ:fallback_generated | →observe",
        change_type=None,
        change_type_scores={},
        tag_scores={},
        tags=[typ] if typ != "idle" else [],
        numeric_sisters={
            "valence": None,
            "arousal": None,
            "clarity": None,
            "overload": None,
            "risk_score": None,
        },
        causal_density={"label": None, "score": None, "rationale": None},
        is_causally_dense=False,
        epistemic_status="observed",
        visibility="internal",
        redaction_level="low",
        source_service="metacog",
        source_node=None,
    )
    return entry.with_defaults()


def _trace_meta_from_ctx(
    ctx: Dict[str, Any],
    *,
    event_id: str,
    parent_event_id: str | None,
    source: ServiceRef,
) -> Dict[str, Any]:
    trace_id = str(ctx.get("trace_id") or ctx.get("correlation_id") or "")
    return {
        "trace_id": trace_id,
        "event_id": event_id,
        "parent_event_id": parent_event_id,
        "source_service": source.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }



def _inject_identity_context(ctx: Dict[str, Any]) -> None:
    plan_metadata = ctx.get("plan_metadata") if isinstance(ctx.get("plan_metadata"), dict) else {}
    personality_declared_in_metadata = "personality_file" in plan_metadata
    raw_personality_file = ctx.get("personality_file")
    if raw_personality_file is None and personality_declared_in_metadata:
        raw_personality_file = plan_metadata.get("personality_file")
    personality_file = str(raw_personality_file or "").strip()

    required_keys = ("orion_identity_summary", "juniper_relationship_summary", "response_policy_summary")
    if all(k in ctx and isinstance(ctx.get(k), list) and ctx.get(k) for k in required_keys):
        logger.debug("identity_injection skipped: identity context already present")
        apply_self_definition_to_ctx(ctx)
        apply_lived_self_to_ctx(ctx)
        return

    personality_file_loaded = False
    identity_kernel_source = "configured_yaml"
    if personality_file:
        try:
            identity_data = load_identity_file(personality_file)
            identity_context = build_identity_context(identity_data)
            has_yaml_identity = any(
                isinstance(identity_context.get(key), list) and identity_context.get(key)
                for key in required_keys
            )
            if has_yaml_identity:
                personality_file_loaded = True
                for key, value in identity_context.items():
                    if isinstance(value, list) and value:
                        ctx[key] = value
            else:
                identity_kernel_source = "fallback_empty_yaml"
                logger.warning(
                    "identity_injection fallback reason=empty_yaml personality_file=%s",
                    personality_file,
                )
        except Exception:
            identity_kernel_source = "fallback_load_error"
            logger.warning(
                "identity_injection fallback reason=load_error personality_file=%s",
                personality_file,
                exc_info=True,
            )
    else:
        identity_kernel_source = "fallback_missing_metadata"
        logger.warning(
            "identity_injection fallback reason=missing_metadata personality_declared_in_metadata=%s raw_personality_file=%r",
            personality_declared_in_metadata,
            raw_personality_file,
        )

    # Strip Orion's own marker line BEFORE the fallback's 10-line cap, or it
    # counts against the cap and evicts the last authored line (same guard as
    # chat_stance._project_identity_from_beliefs; review finding on #2169).
    if isinstance(ctx.get("orion_identity_summary"), list):
        ctx["orion_identity_summary"] = strip_self_definition_lines(ctx["orion_identity_summary"])
    fallback_identity = identity_kernel_with_fallbacks(ctx)
    ctx.update(fallback_identity)
    if identity_kernel_source == "configured_yaml":
        if all(k in ctx and isinstance(ctx.get(k), list) and ctx.get(k) for k in required_keys):
            identity_kernel_source = "configured_yaml"
        else:
            identity_kernel_source = "fallback_empty_yaml"
    ctx["identity_kernel_source"] = identity_kernel_source
    # Orion's own definition rides on the same key, for every path that gets
    # here -- including chat_quick, which never builds stance inputs.
    apply_self_definition_to_ctx(ctx)
    apply_lived_self_to_ctx(ctx)
    try:
        logger.info(
            "identity_context_ready identity_kernel_source=%s personality_file=%s personality_declared_in_metadata=%s personality_file_loaded=%s orion_count=%s juniper_count=%s policy_count=%s",
            identity_kernel_source,
            personality_file or None,
            personality_declared_in_metadata,
            personality_file_loaded,
            len(ctx.get("orion_identity_summary") or []),
            len(ctx.get("juniper_relationship_summary") or []),
            len(ctx.get("response_policy_summary") or []),
        )
    except Exception:
        logger.debug("identity_context_ready logging failed", exc_info=True)


def _format_message_history_for_chat_prompt(messages: Any) -> str:
    """
    Compact transcript for chat_general / chat_quick Jinja (message_history).
    Skips system rows so the mini-personality stub does not crowd out real turns.
    """
    if not isinstance(messages, list) or not messages:
        return ""
    lines: List[str] = []
    for m in messages[-24:]:
        d: Dict[str, Any] | None = None
        if isinstance(m, dict):
            d = m
        elif isinstance(m, LLMMessage):
            d = m.model_dump(mode="json")
        elif hasattr(m, "model_dump"):
            try:
                raw = m.model_dump(mode="json")
                d = raw if isinstance(raw, dict) else None
            except Exception:
                d = None
        if not d:
            continue
        role = str(d.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(d.get("content") or "").strip()
        if not content:
            continue
        if len(content) > 800:
            content = content[:797] + "..."
        lines.append(f"{role.upper()}: {content}")
    return "\n".join(lines)


def _metacog_ctx_section_sizes(ctx: Dict[str, Any], keys: tuple[str, ...]) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    for key in keys:
        value = ctx.get(key)
        if isinstance(value, str):
            sizes[key] = len(value)
    return sizes


def _metacog_largest_sections(section_sizes: Dict[str, int], *, limit: int = 3) -> Dict[str, int]:
    ranked = sorted(section_sizes.items(), key=lambda item: item[1], reverse=True)
    return dict(ranked[:limit])


def _log_metacog_publish_prompt_diagnostics(
    *,
    service: str,
    phase: str,
    correlation_id: str,
    prompt: str,
    ctx: Dict[str, Any],
    section_keys: tuple[str, ...],
) -> Dict[str, int]:
    section_sizes = _metacog_ctx_section_sizes(ctx, section_keys)
    prompt_chars = len(prompt or "")
    largest = _metacog_largest_sections(section_sizes)
    logger.info(
        "metacog_publish_prompt_diagnostics corr_id=%s service=%s phase=%s prompt_chars=%s section_sizes=%s largest_sections=%s",
        correlation_id,
        service,
        phase,
        prompt_chars,
        section_sizes,
        largest,
    )
    for key, size in section_sizes.items():
        logger.info("[CTX_LEN] %s=%s", key, size)
    logger.info("[PROMPT] service=%s chars=%s", service, prompt_chars)
    return section_sizes


def _enforce_metacog_publish_prompt_budget(
    *,
    service: str,
    phase: str,
    prompt: str,
    ctx: Dict[str, Any],
    correlation_id: str,
    section_keys: tuple[str, ...],
) -> tuple[bool, Dict[str, int], int, int]:
    section_sizes = _metacog_ctx_section_sizes(ctx, section_keys)
    prompt_chars = len(prompt or "")
    # Single-pass pipeline (Draft only, since Enrich's removal 2026-07-28) --
    # "draft" is the only phase any caller ever passes here now.
    char_limit = int(settings.cortex_metacog_draft_prompt_max_chars)
    largest = _metacog_largest_sections(section_sizes)
    logger.info(
        "metacog_publish_prompt_preflight corr_id=%s service=%s phase=%s prompt_chars=%s limit_chars=%s section_sizes=%s largest_sections=%s",
        correlation_id,
        service,
        phase,
        prompt_chars,
        char_limit,
        section_sizes,
        largest,
    )
    if prompt_chars > char_limit:
        logger.warning(
            "metacog_publish_prompt_budget_exceeded corr_id=%s service=%s phase=%s prompt_chars=%s limit_chars=%s largest_sections=%s",
            correlation_id,
            service,
            phase,
            prompt_chars,
            char_limit,
            largest,
        )
        return False, section_sizes, prompt_chars, char_limit
    return True, section_sizes, prompt_chars, char_limit


def _maybe_trim_metacog_prompt_for_worker_ctx(
    *,
    phase: str,
    prompt: str,
    ctx: Dict[str, Any],
    template_str: str,
    correlation_id: str,
) -> tuple[str, str | None, list[str]]:
    # Single-pass pipeline (Draft only, since Enrich's removal 2026-07-28) --
    # "draft" is the only phase any caller ever passes here now.
    budget = int(settings.cortex_metacog_draft_worker_ctx_char_budget)
    trim_applied: list[str] = []
    if len(prompt or "") <= budget:
        return prompt, None, trim_applied

    cue = str(ctx.get("metacog_biometrics_cue") or "")
    if cue.strip() and cue.strip() != '{"status":"trimmed"}':
        logger.warning(
            "metacog_%s_ctx_trim_biometrics_cue corr_id=%s prompt_chars=%s budget=%s cue_chars=%s",
            phase,
            correlation_id,
            len(prompt),
            budget,
            len(cue),
        )
        ctx["metacog_biometrics_cue"] = '{"status":"trimmed"}'
        trim_applied.append("biometrics_cue")
        prompt = _render_prompt(template_str, ctx)
        if len(prompt) <= budget:
            return prompt, None, trim_applied

    trigger_upstream = str(ctx.get("trigger_upstream_json") or "")
    if trigger_upstream.strip() and trigger_upstream.strip() != "{}":
        logger.warning(
            "metacog_%s_ctx_trim_trigger_upstream corr_id=%s prompt_chars=%s budget=%s trigger_upstream_chars=%s",
            phase,
            correlation_id,
            len(prompt),
            budget,
            len(trigger_upstream),
        )
        ctx["trigger_upstream_json"] = "{}"
        trim_applied.append("trigger_upstream_json")
        prompt = _render_prompt(template_str, ctx)
        if len(prompt) <= budget:
            return prompt, None, trim_applied

    spark = str(ctx.get("spark_state_json") or "")
    if spark.strip() and spark.strip() != "{}":
        logger.warning(
            "metacog_%s_ctx_trim_spark_state corr_id=%s prompt_chars=%s budget=%s spark_chars=%s",
            phase,
            correlation_id,
            len(prompt),
            budget,
            len(spark),
        )
        ctx["spark_state_json"] = "{}"
        trim_applied.append("spark_state_json")
        prompt = _render_prompt(template_str, ctx)
        if len(prompt) <= budget:
            return prompt, None, trim_applied

    logger.warning(
        "metacog_%s_ctx_overflow corr_id=%s prompt_chars=%s budget=%s",
        phase,
        correlation_id,
        len(prompt),
        budget,
    )
    return prompt, "prompt_context_overflow", trim_applied


def _resolve_metacog_draft_fallback_reason(
    *,
    draft_error: str | None,
    patch_error: str | None,
    finish_reason: str | None,
    raw_content: str,
    gateway_error: str | None = None,
) -> str | None:
    if draft_error == "prompt_budget_exceeded":
        return "prompt_budget_exceeded"
    if draft_error == "prompt_context_overflow":
        return "prompt_context_overflow"
    # The gateway answered with no text and a named error (refused, shed, deadline, upstream
    # failure; gateway_error_step_failure). That is why the draft fell back -- not a parse
    # failure of an empty reply. Named so the kept entry says the model was never heard
    # (Orion's review of #4265, Q2: a background draft can now be shed).
    if gateway_error:
        return f"gateway:{gateway_error}"
    # Checked before finish_reason=="length": a short, complete JSON echo of the
    # prompt's own example can still get reported with finish_reason="length" by
    # some gateways whenever generation hits max_tokens, even if the content itself
    # isn't truncated. example_echo is the more specific, more diagnostic cause and
    # must not be masked by that.
    if patch_error == "example_echo":
        return "example_echo"
    if finish_reason == "length":
        return "llm_finish_reason_length"
    if draft_error == "no_json":
        return "json_parse_failed"
    if patch_error:
        return "schema_validation_failed"
    if not str(raw_content or "").strip():
        return "empty_response"
    return None


def _extract_llm_finish_reason(llm_res: Any) -> str | None:
    if llm_res is None:
        return None
    if isinstance(llm_res, dict):
        choices = llm_res.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                return str(first.get("finish_reason") or "") or None
    if hasattr(llm_res, "choices") and llm_res.choices:
        try:
            choice = llm_res.choices[0]
            if hasattr(choice, "finish_reason"):
                return str(choice.finish_reason or "") or None
            if isinstance(choice, dict):
                return str(choice.get("finish_reason") or "") or None
        except (AttributeError, IndexError, TypeError):
            return None
    if hasattr(llm_res, "model_dump"):
        try:
            dumped = llm_res.model_dump(mode="json")
            choices = dumped.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    return str(first.get("finish_reason") or "") or None
        except Exception:
            return None
    return None


async def _publish_metacog_firebreak_diagnostic(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    correlation_id: str,
    trigger_kind: str,
    draft_mode: str,
    fallback_reason: str,
    prompt_chars: int | None,
    section_sizes: Dict[str, int] | None,
) -> None:
    largest = _metacog_largest_sections(section_sizes or {})
    logger.error(
        "metacog_publish_firebreak_skip corr_id=%s trigger_kind=%s draft_mode=%s fallback_reason=%s prompt_chars=%s largest_sections=%s",
        correlation_id,
        trigger_kind,
        draft_mode,
        fallback_reason,
        prompt_chars,
        largest,
    )
    try:
        event = CoreEventV1(
            event="metacog.publish.firebreak_skip",
            payload={
                "correlation_id": correlation_id,
                "trigger_kind": trigger_kind,
                "draft_mode": draft_mode,
                "fallback_reason": fallback_reason,
                "prompt_chars": prompt_chars,
                "largest_sections": largest,
                "section_sizes": section_sizes or {},
            },
        )
        env = BaseEnvelope(
            kind="orion.event",
            source=source,
            correlation_id=correlation_id,
            payload=event.model_dump(mode="json"),
        )
        await bus.publish(settings.channel_core_events, env)
    except Exception as exc:
        logger.warning(
            "metacog_publish_firebreak_diagnostic_publish_failed corr_id=%s error=%s",
            correlation_id,
            exc,
        )


def _render_prompt(template_str: str, ctx: Dict[str, Any]) -> str:
    # Dicts and lists print as JSON (orion/cognition/prompt_render.py, issue #3289).
    env = prompt_environment()

    # [FIX] Defensive coding: Prevent Jinja crash on missing globals
    render_ctx = ctx.copy()
    defaults = {
        "prompt_templates": {},
        "collapse_entry": {"event_id": "unknown_missing_draft"},
        "collapse_json": "{}",
        "trigger": {"trigger_kind": "unknown", "reason": "unknown", "pressure": 0.0, "zen_state": "unknown"},
        "trigger_upstream_json": "{}",
        "context_summary": "Context missing.",
        "spark_state_json": "{}",
    }
    for k, v in defaults.items():
        if k not in render_ctx:
            render_ctx[k] = v

    tmpl = env.from_string(template_str or "")
    return tmpl.render(**render_ctx)


def _journal_pageindex_step_consumed_by(*, chat_verb: str, step_name: str) -> str:
    if chat_verb == "chat_general" and step_name == "synthesize_chat_stance_brief":
        return "reflective_summary"
    return "none"


def _journal_pageindex_impl_from_ctx(ctx: Dict[str, Any]) -> str | None:
    payload = ctx.get("journal_pageindex_context") if isinstance(ctx.get("journal_pageindex_context"), dict) else {}
    if not payload:
        return None
    selected_blocks = payload.get("selected_blocks") if isinstance(payload.get("selected_blocks"), list) else []
    for block in selected_blocks:
        if not isinstance(block, dict):
            continue
        provenance = block.get("provenance") if isinstance(block.get("provenance"), dict) else {}
        engine = str(provenance.get("engine") or "").strip()
        if engine:
            return engine
    if bool(payload.get("fallback_invoked")):
        return "native_fallback"
    return "service"


def _attachments_from_ctx(ctx: Dict[str, Any]) -> List[AttachmentRefV1]:
    """Re-validate ctx['attachments'] back into models before the gateway hop.

    ctx crosses the orch->exec boundary as plain JSON, so these arrive as dicts.
    Validating here rather than trusting the shape means a malformed ref fails at
    this seam with a clear log line instead of surfacing as a confusing gateway
    error two hops later. A bad ref is dropped, not fatal: losing one image is
    better than losing the whole turn, and the gateway still refuses loudly if
    nothing usable survives.
    """
    raw = ctx.get("attachments") or []
    if not isinstance(raw, list):
        return []
    refs: List[AttachmentRefV1] = []
    for item in raw:
        if isinstance(item, AttachmentRefV1):
            refs.append(item)
            continue
        try:
            refs.append(AttachmentRefV1.model_validate(item))
        except Exception as exc:  # noqa: BLE001
            logger.warning("dropping malformed attachment ref: %s", exc)
    return refs


def _last_user_message(ctx: Dict[str, Any]) -> str:
    msgs = ctx.get("messages") or []
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "")
            if isinstance(m, LLMMessage) and getattr(m, "role", None) == "user":
                return str(getattr(m, "content", "") or "")
            if hasattr(m, "model_dump"):
                try:
                    d = m.model_dump(mode="json")
                    if isinstance(d, dict) and d.get("role") == "user":
                        return str(d.get("content") or "")
                except Exception:
                    pass
    return str(ctx.get("user_message") or "")


def _extract_reasoning_fields_from_ctx(ctx: Dict[str, Any]) -> tuple[str | None, str | None, str]:
    reasoning_content = ctx.get("reasoning_content")
    inline_think_content = ctx.get("inline_think_content")
    thinking_source = str(ctx.get("thinking_source") or "none")
    if (
        (isinstance(reasoning_content, str) and reasoning_content.strip())
        or (isinstance(inline_think_content, str) and inline_think_content.strip())
    ):
        return (
            reasoning_content.strip() if isinstance(reasoning_content, str) and reasoning_content.strip() else None,
            inline_think_content.strip() if isinstance(inline_think_content, str) and inline_think_content.strip() else None,
            thinking_source,
        )
    prior = ctx.get("prior_step_results")
    if not isinstance(prior, list):
        return None, None, "none"
    for step in reversed(prior):
        if not isinstance(step, dict):
            continue
        result = step.get("result")
        if not isinstance(result, dict):
            continue
        llm_payload = result.get("LLMGatewayService")
        if not isinstance(llm_payload, dict):
            continue
        reasoning_content = llm_payload.get("reasoning_content")
        inline_think_content = llm_payload.get("inline_think_content")
        thinking_source = str(llm_payload.get("thinking_source") or "none")
        if isinstance(reasoning_content, str) and reasoning_content.strip():
            return reasoning_content.strip(), (
                inline_think_content.strip() if isinstance(inline_think_content, str) and inline_think_content.strip() else None
            ), "provider_reasoning"
        if isinstance(inline_think_content, str) and inline_think_content.strip():
            normalized_source = "inline_think_full_block" if thinking_source == "inline_think" else thinking_source
            return None, inline_think_content.strip(), normalized_source
    return None, None, "none"


def _resolve_llm_max_tokens(*, ctx: Dict[str, Any], step: ExecutionStep) -> tuple[int, str, int | None]:
    requested_raw = ctx.get("max_tokens")
    requested: int | None = None
    if isinstance(requested_raw, (int, float)) and int(requested_raw) > 0:
        requested = int(requested_raw)

    if requested is not None:
        return requested, "ctx_override", requested

    if step.verb_name == "dream_cycle" and step.step_name == "dream_synthesis":
        return max(1, int(settings.llm_dream_max_tokens)), "dream_default", requested

    if step.verb_name == "chat_general" and step.step_name == "synthesize_chat_stance_brief":
        return max(1, int(settings.llm_chat_quick_max_tokens)), "quick_default", requested
    if step.verb_name == "chat_quick":
        return max(1, int(settings.llm_chat_quick_max_tokens)), "quick_default", requested
    if step.verb_name == "chat_kids_story":
        return max(1, int(settings.llm_chat_quick_max_tokens)), "quick_default", requested
    if step.verb_name == "chat_general" and step.step_name == "llm_chat_general":
        return max(1, int(settings.llm_chat_general_max_tokens)), "general_default", requested
    if step.verb_name == "memory_graph_suggest" and step.step_name == "llm_memory_graph_suggest":
        return max(1, int(settings.llm_memory_graph_suggest_max_tokens)), "memory_graph_suggest_default", requested
    if step.verb_name in {"harness_finalize_reflect", "orion_response_repair"}:
        return max(1, int(settings.llm_chat_general_max_tokens)), "harness_finalize_default", requested
    return max(1, int(settings.llm_chat_fallback_max_tokens)), "fallback_default", requested


def _json_sanitize(obj: Any, *, _seen: set[int] | None = None, _depth: int = 0, _max_depth: int = 10) -> Any:
    if _seen is None:
        _seen = set()

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    oid = id(obj)
    if oid in _seen:
        return "<circular_ref>"
    if _depth >= _max_depth:
        return "<max_depth>"

    if isinstance(obj, dict):
        _seen.add(oid)
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _json_sanitize(v, _seen=_seen, _depth=_depth + 1, _max_depth=_max_depth)
        _seen.remove(oid)
        return out

    if isinstance(obj, (list, tuple, set)):
        _seen.add(oid)
        out_list = [_json_sanitize(v, _seen=_seen, _depth=_depth + 1, _max_depth=_max_depth) for v in obj]
        _seen.remove(oid)
        return out_list

    if isinstance(obj, LLMMessage):
        return _json_sanitize(obj.model_dump(mode="json"), _seen=_seen, _depth=_depth + 1, _max_depth=_max_depth)

    if hasattr(obj, "model_dump"):
        try:
            return _json_sanitize(obj.model_dump(mode="json"), _seen=_seen, _depth=_depth + 1, _max_depth=_max_depth)
        except Exception:
            return str(obj)

    return str(obj)


#: The user turn added when a verb has its whole task in the system prompt and no user message
#: (Qwen3.5's template refuses a request with no user turn; #3306).
SYSTEM_TASK_TURN = "Carry out the task in the system message."
#: The same turn for a hop that must answer with one JSON object. Measured 2026-11-17 on two real
#: stance_react prompts that failed live as the one-character reply "{" (Strata agent lane,
#: qwen3.8-flash-next): with SYSTEM_TASK_TURN the model put 0.15 and 0.07-0.12 of its probability on
#: ending the turn right after "{"; with this wording 0.012-0.029 and 0.011-0.014.
JSON_TASK_TURN = "Respond now with the JSON object the system message asks for."


def _wants_json_output(ctx: Dict[str, Any]) -> bool:
    """Does this hop ask the gateway for one JSON object? The same keys, read from the same places, that
    call_step_services forwards into gateway_options: response_format / return_json from ctx, and for a
    verbatim caller from ctx["options"] (orch nests them there). structured_output_schema /
    structured_output_method are read from either place for every verb (the gateway turns those into a
    response_format, structured_output.py apply_structured_output_to_payload)."""
    response_format = _verbatim_option(ctx, "response_format")
    return_json = _verbatim_option(ctx, "return_json")
    if isinstance(response_format, dict) or bool(return_json):
        return True
    options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    return any(options.get(key) or ctx.get(key) for key in ("structured_output_schema", "structured_output_method"))


def _build_hop_messages(
    *,
    prompt: str,
    ctx_messages: Any,
    json_output: bool = False,
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []

    raw_msgs = ctx_messages or []
    if isinstance(raw_msgs, list):
        for m in raw_msgs:
            if isinstance(m, dict):
                normalized.append(_json_sanitize(m))
            elif isinstance(m, LLMMessage):
                normalized.append(_json_sanitize(m.model_dump(mode="json")))
            elif hasattr(m, "model_dump"):
                try:
                    normalized.append(_json_sanitize(m.model_dump(mode="json")))
                except Exception:
                    pass

    guardrail = "If no memory is provided, do not claim prior work; say you don't know."
    task_prompt = str(prompt or "").strip()
    prompt_content = task_prompt
    if guardrail.lower() not in prompt_content.lower():
        prompt_content = f"{prompt_content}\n\n{guardrail}".strip()

    if prompt_content:
        sys_msg = {"role": "system", "content": prompt_content}
        if normalized and isinstance(normalized[0], dict) and normalized[0].get("role") == "system":
            normalized[0] = sys_msg
        else:
            normalized = [sys_msg] + normalized

    if not any(isinstance(msg, dict) and msg.get("role") == "user" for msg in normalized):
        if not task_prompt:
            raise ValueError("LLM gateway hop has no task prompt or user message")
        # Autonomous verbs can have a full task in the system prompt but no
        # human message. Qwen3.5's chat template requires a user turn; this
        # service-authored instruction asks it to execute that existing task.
        # A JSON hop gets a turn that names the JSON answer: the generic one made
        # stance_react end its reply after "{" (see JSON_TASK_TURN).
        normalized.append({"role": "user", "content": JSON_TASK_TURN if json_output else SYSTEM_TASK_TURN})

    return normalized


def _verbatim_option(ctx: Dict[str, Any], key: str) -> Any:
    """Caller-named value. Top-level ctx wins. Options are read only for a verbatim hop.

    CortexClientContext forbids extra fields, and orch stores the caller's
    options under ctx["options"] (exec_ctx.build_exec_ctx). Temperature 0 is a
    real value, so a missing key is None, not a falsy check.
    """
    if ctx.get(key) is not None:
        return ctx.get(key)
    if not _caller_messages_verbatim(ctx):
        return None
    options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    return options.get(key)


# Verbs whose prompt template is a stub: the caller's own messages are the only
# real prompt. Without caller_messages_verbatim the hop would send the stub (no
# turn, no topic text) to the GPU and the caller would score or store it as an
# answer. Each verb here has a .j2 that starts with the "Unused when
# options.caller_messages_verbatim" comment; a test keeps the two lists equal.
VERBATIM_ONLY_VERBS = frozenset({"memory_turn_classify", "topic_foundry_extract", "attention_win_match", "self_now_turn", "juniper_card_stranger", "vision_council_interpret", "room_reply_look", "dream_recombine", "memory_concept_relation", "hub_concept_relation_classify", "curiosity_finding_judge", "core_page_fold", "durable_frozen_evidence"})


def require_caller_messages_verbatim(verb_name: Any, ctx: Dict[str, Any]) -> None:
    """Fail the hop before any gateway call when a verbatim-only verb lost its flag."""
    if str(verb_name or "") in VERBATIM_ONLY_VERBS and not _caller_messages_verbatim(ctx):
        raise ValueError(f"verbatim_flag_missing:{verb_name}")


# Verbs whose template holds nothing but ``metadata.commission_prompt`` (issue #5159, step 7b). Without it the model would be asked with the guardrail line
# alone, and what it says could be read as an answer.
METADATA_PROMPT_VERBS = frozenset({"investigate_thread", "review_finding"})


def require_metadata_prompt(verb_name: Any, prompt: Any) -> None:
    """Fail the hop before any gateway call when the caller's prompt did not arrive."""
    if str(verb_name or "") in METADATA_PROMPT_VERBS and not str(prompt or "").strip():
        raise ValueError(f"commission_prompt_missing:{verb_name}")


def _caller_messages_verbatim(ctx: Dict[str, Any]) -> bool:
    """Caller already built the model messages. Do not wrap them in the verb template.

    Background callers that moved onto cortex (topic foundry, memory classify) need
    the same system/user turns they used to send the gateway. The hop template would
    replace the system turn and append a guardrail.
    """
    if bool(ctx.get("caller_messages_verbatim")):
        return True
    options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    return bool(options.get("caller_messages_verbatim"))


def _verbatim_caller_messages(ctx_messages: Any) -> List[Dict[str, Any]]:
    """Caller messages as the gateway will see them: no template, no guardrail."""
    normalized: List[Dict[str, Any]] = []
    raw_msgs = ctx_messages or []
    if isinstance(raw_msgs, list):
        for m in raw_msgs:
            if isinstance(m, dict):
                normalized.append(_json_sanitize(m))
            elif isinstance(m, LLMMessage):
                normalized.append(_json_sanitize(m.model_dump(mode="json")))
            elif hasattr(m, "model_dump"):
                try:
                    normalized.append(_json_sanitize(m.model_dump(mode="json")))
                except Exception:
                    pass
    has_user = any(
        isinstance(msg, dict) and msg.get("role") == "user" and str(msg.get("content") or "").strip()
        for msg in normalized
    )
    if not has_user:
        raise ValueError("caller_messages_verbatim hop has no user message")
    return normalized


def _gateway_read_timeout_sec(ctx: Dict[str, Any], effective_timeout: float) -> float:
    """How long the gateway may keep generating.

    A caller that names ``gateway_read_timeout_sec`` (its own RPC wait) wins.
    Otherwise the hop uses the step timeout, floored at 45s so a short step
    cannot ask the gateway to stop before a normal completion. The floor is
    what let a direct caller that gave up at 8s leave the gateway generating
    for minutes; those callers now pass their own timeout.
    """
    raw = ctx.get("gateway_read_timeout_sec")
    if raw is None:
        options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
        raw = options.get("gateway_read_timeout_sec")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) > 0:
        return float(raw)
    return max(45.0, min(float(effective_timeout) - 5.0, 900.0))


def _gateway_pool_wait_sec(ctx: Dict[str, Any]) -> Optional[float]:
    """Optional caller GPU pool seat wait in seconds (capped at 900 s), or None.

    Mirrors ``orion-llm-gateway``'s ``pool_placement.caller_pool_wait_sec``:
    absent, non-positive, boolean, or non-finite values are omitted rather than
    forwarded. Checks ``ctx["options"]`` first, then top-level ``ctx``.
    """
    options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    raw = options.get(GATEWAY_POOL_WAIT_OPTION)
    if raw is None:
        raw = ctx.get(GATEWAY_POOL_WAIT_OPTION)
    return normalize_gateway_pool_wait_sec(raw)


def _llm_rpc_timeout_sec(
    effective_timeout: float,
    gateway_read_timeout_sec: float,
    gateway_pool_wait_sec: Optional[float],
) -> float:
    """Bus RPC wait for ``LLMGatewayClient.chat``.

    When ``gateway_pool_wait_sec`` is omitted, keeps ``effective_timeout`` exact
    (backward compatible). When set, waits for the generation budget plus the
    caller's seat wait plus a margin so the gateway's own reply or refusal
    arrives before cortex-exec gives up.
    """
    if gateway_pool_wait_sec is None:
        return float(effective_timeout)
    return max(float(effective_timeout), float(gateway_read_timeout_sec)) + float(gateway_pool_wait_sec) + POOL_WAIT_RPC_MARGIN_SEC


# Gateway option keys a caller may set on the cortex request. Copied only when
# present, so a verb that does not name them is unchanged.
_CALLER_GATEWAY_OPTION_KEYS = (
    "gpu_lease",
    "gateway_pool_wait_sec",
    "structured_output_schema",
    "structured_output_schema_name",
    "structured_output_method",
    "structured_output_thinking_policy",
    "chat_template_kwargs",
    "return_logprobs",
    "logprobs_top_k",
    "logprob_summary_only",
    "skip_spark_candidate_publish",
    "purpose",
    # The caller's act id for the GPU lease (orion-llm-gateway pool_placement.LEASE_TURN_OPTION, issue #4740).
    "gateway_lease_turn_id",
)


def _no_copy_of_the_words(ctx: Any) -> Dict[str, bool]:
    """orion-llm-gateway sends the prompt and the answer of a call on once more, for the spark reader and for the vector store. Not for a
    turn that is not kept, nor for one that somebody other than Juniper hears: either copy would come back in her own turns."""
    if ctx.get("keep_nothing") is True or ctx.get("listener_applied"):
        return {"skip_spark_candidate_publish": True, "skip_embedding_publish": True}
    return {}


def town_speech_surface(ctx: Any) -> bool:
    """True when this turn is Orion speaking inside AI Town.

    Those turns must not load the house situation brief or the general memory
    digest. The brief is the cabinet, the walkway camera, local weather, and
    Juniper's affect. Live 2026-12-10, after the scene writer was unblocked:
    26 of 37 town openers narrated the walkway camera, because chat_quick put
    that brief in the prompt and the speech line asked for one concrete thing
    nearby. Town speech sends no session_id, so the skipped build would have
    written the fallback key "global". Hub chat carries its own session id.
    """
    if not isinstance(ctx, dict):
        return False
    metadata = ctx.get("metadata")
    if not isinstance(metadata, dict):
        return False
    return str(metadata.get("surface") or "") == "aitown"


_TOWN_CHAT_VERBS = frozenset({"chat_general", "chat_quick", "chat_kids_story"})


def town_chat_turn(ctx: Any, verb_name: str | None = None) -> bool:
    """Town speech on a chat verb. Forecast and add-event are not this.

    A missing verb still counts. The prompt tests build a town context
    before the router has stamped ``ctx['verb']``.
    """
    if not town_speech_surface(ctx):
        return False
    if verb_name is None:
        verb = str(ctx.get("verb") or "") if isinstance(ctx, dict) else ""
    else:
        verb = str(verb_name or "")
    verb = verb.strip().lower()
    if not verb:
        return True
    return verb in _TOWN_CHAT_VERBS


def memory_digest_for_prompt(ctx: Any) -> str:
    """Digest text that may be appended to this turn's prompt.

    Town speech keeps the partner continuity field and the scene in
    user_message. The general digest is Hub recall, including prior camera
    monologues, and appending it put the loop back into the prompt after the
    template stopped printing it.

    Only the chat verbs. ``town_forecast`` and ``town_add_event`` set the
    same surface, say they do not use recall, and never load a digest.
    """
    if town_chat_turn(ctx):
        return ""
    if not isinstance(ctx, dict):
        return ""
    return str(ctx.get("memory_digest") or "").strip()


# A walkway grade seed can be 40,000 characters (orion-actions GRADE_SEED_MAX_CHARS) and recall's
# digest is budgeted in words, with no character cap. Together they get 44,000, which with the
# template fits the smallest seat (services/orion-actions/app/walkway_forecast.py has the sum).
GRADE_SEED_AND_DIGEST_MAX_CHARS = 44_000
GRADE_DIGEST_CUT_MARK = " [memory digest cut here to fit; the rest is missing, not empty]"


def bound_grade_digest(ctx: Any) -> None:
    """Cut ``ctx["memory_digest"]`` for a walkway grade so seed plus digest fit. Other turns: no change.

    In ctx, before the render, because the digest is read twice: the template prints it, and
    ``_append_memory_digest`` adds the whole one again when the prompt does not hold it.
    """
    if not isinstance(ctx, dict) or not isinstance(ctx.get("memory_digest"), str):
        return
    metadata = ctx.get("metadata")
    trigger = metadata.get("journal_trigger") if isinstance(metadata, dict) else None
    if not isinstance(trigger, dict) or trigger.get("trigger_kind") != "walkway_grade":
        return
    room = GRADE_SEED_AND_DIGEST_MAX_CHARS - len(str(trigger.get("prompt_seed") or ""))
    digest = ctx["memory_digest"]
    if len(digest) > room:
        logger.warning("walkway_grade_digest_cut chars=%s room=%s", len(digest), room)
        ctx["memory_digest"] = (digest[:max(0, room - len(GRADE_DIGEST_CUT_MARK))] + GRADE_DIGEST_CUT_MARK).strip()


def _append_memory_digest(prompt: str, memory_digest: str) -> str:
    digest = (memory_digest or "").strip()
    if not digest:
        return prompt
    prompt_text = prompt or ""
    if "RELEVANT MEMORY" in prompt_text or digest in prompt_text:
        return prompt
    return (
        f"{prompt_text}\n\n"
        "# RELEVANT MEMORY (retrieved; supplemental only — prioritize the latest user question; "
        "ignore unrelated older banter unless the user clearly continues that thread; "
        "do not repeat past assistant replies quoted inside this block)\n"
        f"{digest}\n"
    )


GATEWAY_FAILURE_MESSAGE_MAX_CHARS = 240


def gateway_error_step_failure(result_payload: Any) -> Optional[str]:
    """Name the failure when the gateway answered with no text and an error flag.

    orion-llm-gateway never publishes a system.error for a refused chat request.
    It publishes a normal ``llm.chat.result`` whose ``content`` is empty and whose
    ``raw.error`` names why. Since the 2026-09-24 GPU pool cutover that is
    ``gpu_pool_unavailable`` (``raw.details.reason`` = e.g. ``deadline`` /
    ``no_serviceable_role``), ``context_overflow``, ``route_not_in_gpu_pool`` or
    ``resource_lease_rejected``; before it, ``gateway_overloaded`` /
    ``gateway_capacity_rejected``. Handled generically: any named ``raw.error``. Its own docstring records that this
    service used to carry that empty answer forward as a *successful* step, so
    every downstream consumer saw a hollow success -- live 2026-09-19, that read
    as "stance_react exec result missing thought payload" on ~70% of autonomous
    reading/curiosity turns while the real cause (a 235s wait for the single-slot
    agent lane) was only visible in the gateway's log.

    Returns ``"<raw.error>:<stage-or-reason>"`` (e.g.
    ``gateway_capacity_rejected:capacity_wait_budget_exhausted``) when the reply
    is a named failure, else None. A reply with any text at all is never treated
    as a failure here, whatever ``raw`` says -- the model answered.
    """
    if not isinstance(result_payload, dict):
        return None
    raw = result_payload.get("raw")
    if not isinstance(raw, dict):
        return None
    error = raw.get("error")
    if not isinstance(error, str) or not error.strip():
        return None
    for text_key in ("content", "text"):
        value = result_payload.get(text_key)
        if isinstance(value, str) and value.strip():
            return None
    details = raw.get("details") if isinstance(raw.get("details"), dict) else {}
    detail = details.get("stage") or details.get("reason")
    named = error.strip()
    if isinstance(detail, str) and detail.strip():
        named = f"{named}:{detail.strip()}"
    # An upstream worker's own words for why it failed (gateway raw.details.message, already
    # truncated there), e.g. ``upstream_http_5xx:http_500: No user query found in messages.``
    # -- live 2026-10-02..06 that message existed only in the gateway's log.
    message = details.get("message")
    if isinstance(message, str) and message.strip():
        named = f"{named}: {' '.join(message.split())[:GATEWAY_FAILURE_MESSAGE_MAX_CHARS]}"
    return named


def _gateway_error_name(result_payload: Any) -> Optional[str]:
    """``gateway_error_step_failure`` for a dict or a pydantic reply (LLMGatewayClient.chat
    returns the latter). None for no reply. Never raises."""
    if result_payload is None:
        return None
    try:
        payload = result_payload.model_dump(mode="json") if hasattr(result_payload, "model_dump") else result_payload
        return gateway_error_step_failure(payload)
    except Exception:
        return None


def gateway_refusal(result_payload: Any) -> Optional[str]:
    """``gateway_error_step_failure``'s name for the reply, but only when the gateway
    *declined the work* (a refusal or an unusable request -- the inference contract's
    REFUSAL_CLASSES / REQUEST_INVALID_CLASSES). Such a reply is not a round trip, so
    this request's own reply is marked degraded (orion/core/bus/rpc_degraded.py).
    A backend failure (upstream_timeout, upstream_http_5xx) is not: the wait was real.
    Accepts a dict or a pydantic payload. Never raises."""
    try:
        payload = result_payload.model_dump(mode="json") if hasattr(result_payload, "model_dump") else result_payload
        named = gateway_error_step_failure(payload)
        if named is None:
            return None
        error = str((payload.get("raw") or {}).get("error") or "").strip()
        return named if error in REFUSAL_CLASSES or error in REQUEST_INVALID_CLASSES else None
    except Exception:
        return None


def _extract_llm_text(res: Any) -> str:
    """Safely extract text content from various LLM result shapes."""
    if not res:
        return ""

    if isinstance(res, dict):
        try:
            return json.dumps(res)
        except Exception:
            return str(res)

    if hasattr(res, "choices") and res.choices:
        try:
            return str(res.choices[0].message.content)
        except (AttributeError, IndexError):
            pass

    if hasattr(res, "content") and res.content:
        return str(res.content)

    if hasattr(res, "message") and res.message:
        if hasattr(res.message, "content"):
            return str(res.message.content)
        if isinstance(res.message, dict):
            return str(res.message.get("content", ""))

    if hasattr(res, "model_dump"):
        try:
            d = res.model_dump(mode="json")
            if "content" in d:
                return str(d["content"])
            if "choices" in d and d["choices"]:
                return str(d["choices"][0]["message"]["content"])
        except Exception:
            pass

    if isinstance(res, list):
        try:
            return json.dumps(res)
        except Exception:
            return str(res)

    return str(res)


def _clean_raw_llm_content(text: str) -> str:
    """
    Strips common LLM preambles and code fences to expose raw JSON.
    """
    if not text:
        return ""

    cleaned = text.strip()

    # 1. Strip "Here is the JSON..." preambles (case insensitive)
    # Match start of string, "Here is...", optional newline/spaces
    cleaned = re.sub(r"(?i)^(here is (the )?json[^\n]*:?\s*)", "", cleaned)

    # 2. Strip code fences
    # Remove opening fence: start of string, ```, optional language, optional newline/spaces
    cleaned = re.sub(r"^```\w*\s*", "", cleaned)

    cleaned = cleaned.strip()
    # Remove closing fence: optional whitespace, ```, end of string
    cleaned = re.sub(r"\s*```$", "", cleaned)

    return cleaned.strip()


def _sanitize_menu_topic_selection_reply(text: str) -> str:
    cleaned = str(text or "")
    if not cleaned:
        return cleaned
    cleaned = re.sub(r"`[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}`", "", cleaned)
    cleaned = re.sub(r"\bhm_[a-z0-9_]+\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"https?://(?:www\.)?(?:example\.[a-z]{2,}|[^\s/]*placeholder[^\s/]*)[^\s]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _loose_json_extract(text: str) -> Dict[str, Any] | None:
    """
    Fallback extraction when strict find_collapse_entry fails.
    Finds the first outer { and last } and tries to parse.
    """
    if not text:
        return None
    extracted = _extract_first_json_object(text)
    if isinstance(extracted, dict):
        return extracted
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            json_str = text[start : end + 1]
            return json.loads(json_str)
    except Exception:
        pass
    return None


def _extract_first_json_object(text: str) -> Dict[str, Any] | None:
    if not text or "{" not in text:
        return None

    starts = [i for i, ch in enumerate(text) if ch == "{"]

    for s in starts:
        depth = 0
        in_str = False
        esc = False

        for e in range(s, len(text)):
            ch = text[e]

            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue

            if ch == '"':
                in_str = True
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[s : e + 1].strip()
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        pass
                    break

    return None


def _journal_pageindex_query(user_text: str) -> bool:
    lowered = (user_text or "").lower()
    markers = (
        "identity",
        "continuity",
        "tension",
        "reflect",
        "dream",
        "journal",
        "collapse",
        "stance",
    )
    return any(marker in lowered for marker in markers)


# Accepted caller-supplied llm_route overrides. Historically missing "agent":
# Hub's "Compute" selector (services/orion-hub/scripts/cortex_request_builder.py)
# sends options.llm_route="agent" for ANY Hub Mode (not just Mode: Agent, which
# is a separate FCC/harness code path entirely) whenever an
# operator picks Compute: Agent -- but this allowlist silently rejected it,
# falling through to the verb-based default mapping below (which never resolves
# to "agent" for a normal chat_general turn), so the selection had no effect.
# Confirmed live 2026-08-14: Hub Mode: Quick + Compute: Agent produced a response
# but nothing reached Circe's dedicated agent worker -- traced to this allowlist.


def _apply_autonomous_background_route(
    *,
    route: Optional[str],
    override: Optional[str],
    lane_priority: Optional[str],
    enabled: bool,
) -> Tuple[Optional[str], bool]:
    """ROADMAP A3: send Orion's own low-priority `quick` work to `quick_background`.

    Returns (route, was_backgrounded).

    Extracted rather than inlined so the decision is directly testable. The inline version of
    this was three `and` clauses in the middle of a 60-line block, which is exactly the shape
    that gets tested by a copy of itself and then drifts.

    Every clause is load-bearing:

    - `enabled`  -- the roadmap's kill gate. EXEC_AUTONOMOUS_BACKGROUND_ROUTING=false restores
      the previous behaviour exactly, with no migration and nothing else to redeploy.
    - `override is None` -- a caller that named a lane is never second-guessed.
    - `route == "quick"` -- ONLY the contended lane. `chat` is Juniper's conversation and is
      never demoted; `metacog` measured 0.00% all-busy over 27.74 h (A2) so moving it would be
      ceremony; `None` falls through to the gateway's own choice.
    - `lane_priority == "low"` -- reuses the classification `resolve_llm_lane_for_step` already
      makes. `low` is precisely Orion-initiated work (introspect_spark plus _BACKGROUND_VERBS).
      A parallel "is_autonomous" flag would be a second answer to an answered question, and the
      two would drift.
    """
    if (
        enabled
        and override is None
        and route == "quick"
        and lane_priority == "low"
    ):
        return "quick_background", True
    return route, False


def _resolve_llm_route_override(ctx: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Normalize a caller-supplied llm_route override.

    Accepts ctx["llm_route"] or ctx["options"]["llm_route"] (Hub's Compute
    selector sends the latter). "chat_quick"/"quick_chat"/"chat_kids_story" are
    legacy aliases for "quick".

    A typed resource lease permits its broker-assigned catalog route, including
    internal routes outside the public picker. An explicit different route is
    forwarded for Gateway's ownership check to reject rather than overwritten.

    Returns (accepted, attempted):
    - accepted: the value to actually route with, or None if no override was
      supplied or it was outside `orion.llm.routes.ACCEPTED_LLM_ROUTES` -- callers fall
      through to their own verb-based default mapping in that case, rather
      than forwarding an unrecognized route key.
    - attempted: the normalized value the caller asked for, or None only when
      genuinely no override was supplied at all. Kept distinct from `accepted`
      specifically so a rejected-but-attempted override (e.g. a typo, or the
      "agent" gap this function itself was extracted to fix) stays visible in
      the llm_route_selected log line instead of looking identical to "no
      override was ever attempted" -- that exact log line is what traced the
      original "agent" bug live.
    """
    options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    raw = ctx.get("llm_route") or options.get("llm_route")
    # A GPU pool hold ref (the only run lease since stage 4.6). The gateway attaches the call to the hold's role whatever
    # route it names; an explicit route is kept, else the hold's work-class route (a role such
    # as "agent-gpu2" is not a route name and must never be forwarded as one).
    ref_value = options.get("gpu_lease")
    if ref_value is None:
        ref_value = ctx.get("gpu_lease")
    if ref_value is not None:
        GpuLeaseRefV1.model_validate(ref_value)
        resolved = str(raw or "").strip().lower()
        attempted = LLM_ROUTE_ALIASES.get(resolved, resolved) or None
        return normalize_llm_route(raw, allow_system=CORTEX_OVERRIDE_SYSTEM_ROUTES) or GPU_LEASE_ROUTE, attempted
    # `attempted` keeps the alias-resolved spelling even when it is rejected, so a rejected
    # override stays visible in the llm_route_selected log line (see docstring).
    resolved = str(raw or "").strip().lower()
    resolved = LLM_ROUTE_ALIASES.get(resolved, resolved)
    attempted = resolved or None
    accepted = normalize_llm_route(raw, allow_system=CORTEX_OVERRIDE_SYSTEM_ROUTES)
    return accepted, attempted


# The exact (verb_name, step_name) pairs whose LLM call output becomes the text Juniper
# actually reads -- NOT every internal synthesis call. Finalize calls now use
# the agent route; options set
# here (e.g. return_logprobs) still ride along on whatever call they do make. Keyed on
# identity, not the shared route, so CORTEX_CHAT_RETURN_LOGPROBS below can never leak onto
# those internal calls.
_REAL_CHAT_REPLY_STEPS = frozenset(
    {
        ("stance_react", "llm_stance_react"),
        ("chat_general", "llm_chat_general"),
    }
)


def _should_request_chat_reply_logprobs(step: Any, gateway_options: Dict[str, Any]) -> bool:
    """Real, user-facing reply telemetry (CORTEX_CHAT_RETURN_LOGPROBS). Keyed on exact
    (verb, step) identity via _REAL_CHAT_REPLY_STEPS, not the shared llm_route == "chat"
    bucket -- see that constant's comment for why. Deliberately does NOT set
    logprob_probe_mode -- that would route the gateway to the native-completion endpoint
    switch (services/orion-llm-gateway/app/llm_backend.py's
    _should_use_native_llamacpp_completion), which exists to dodge JSON-grammar entropy
    collapse for structured calls. This reply is plain text, so the existing OpenAI-compat
    call already supports return_logprobs natively (llm_backend.py:1135-1140) -- same
    endpoint, same request, no new round trip.

    Must be called with a fully-built `gateway_options` (i.e. after the structured_output_*
    forwarding loop, not before -- an earlier version of this patch had it before) and checks
    every field the gateway can build a response_format from: response_format itself,
    return_json (llm_backend.py:1116-1117 turns this into response_format too), and
    structured_output_schema/structured_output_method (structured_output.py). A
    JSON-constrained reply must never get the near-zero-entropy logprobs mind's synthesis
    calls avoid by using native completion instead of piggybacking here.
    """
    if (step.verb_name, step.step_name) not in _REAL_CHAT_REPLY_STEPS:
        return False
    if gateway_options.get("response_format"):
        return False
    if gateway_options.get("return_json"):
        return False
    if gateway_options.get("structured_output_schema"):
        return False
    if gateway_options.get("structured_output_method"):
        return False
    return bool(getattr(settings, "cortex_chat_return_logprobs", False))


def gateway_call_verb(*, verb_name: Optional[str]) -> Optional[str]:
    """Name written to ``options.verb``, or None when the hop has no verb.

    The gateway copies that field into ``llm_call_usage.verb`` and stores a blank as null.
    It also clips the name to 128 characters. The table column is ``text`` with no length
    check, so this cut matches the gateway clip, not a database limit.

    There is no step-name fallback. Step names repeat across verbs (``recall_context``,
    ``collect_metacog_context``), and the gateway also reads ``options.verb`` as a control
    key (``introspect_spark`` turns spark publishing off). A hop with no verb stays null in
    the ledger, so a new anonymous hop stays visible instead of hiding under a borrowed name.
    Plans from ``plan_loader.build_plan_for_verb`` copy the plan verb onto every step,
    so the metacog draft is ``log_orion_metacognition``.
    """
    verb = str(verb_name or "").strip()
    return verb[:128] or None


def _default_llm_route_for_step(*, verb_name: Optional[str], step_name: Optional[str], mode: Optional[str]) -> Optional[str]:
    """The verb-based `llm_route` default, used only when no caller override
    (`_resolve_llm_route_override`) was supplied.

    Extracted 2026-08-20 from an inline if/elif chain so this mapping is unit-
    testable in isolation -- the bug this extraction was made to fix
    (`stance_react` missing from the chain entirely, silently falling to
    `None`) went unnoticed precisely because nothing exercised this logic
    without spinning up the full executor.

    Default lane mapping:
    - harness_finalize_reflect / orion_response_repair: fallback AGENT only when
      the caller did not stamp `llm_route`. Live harness finalize always stamps
      owner lane via `orion.harness.finalize.resolve_finalize_llm_lane` (chat for
      chat-owned Hub turns, agent for agent FCC label, deep.thinker.v1 for the deep
      thinker label, lease lane when admitted).
      `_resolve_llm_route_override` wins over this default.
    - stance_react (orion-thought's ThoughtClient.react, the real
      stance-evaluation step of every unified turn): DEEP lane ("chat" /
      Circe). Confirmed missing from this chain entirely until 2026-08-20 --
      fell through to `else: None`, and the gateway's own default-route
      fallback for an unset route is "quick" (atlas-worker-fast-1, a
      512-token payload budget). Live-confirmed same-day, corr=
      8d2d2600-8aec-49d3-a42f-71510a5b86de: a real stance_react prompt is
      16,416 chars (~4-5k tokens) and the gateway logged "[LLM-GW ctx]
      overflow on route=quick and no larger lane exists -- returning error",
      which orion-thought's bus_listener.py then surfaced to the user as a
      deferred turn ("stance_react exec result missing thought payload") --
      every real stance_react call failed deterministically, not flakily,
      until this fix. Exact same "fat prompts exceed quick/fast ctx" failure
      shape already named above for harness_finalize_reflect/orion_voice_
      finalize, just never given the same treatment.

      SECOND occurrence, 2026-09-04, different root cause, identical symptom:
      the hardcoded "chat" route here has no fallback if the DEEP-lane worker
      is simply down. During the Qwen3.8-Flash-Next IQ4_XS live test
      (config/llm_profiles.yaml's qwen3.8-flash-next-udiq4xs-3xv100-32gb-
      circe-flagship, evicting GPUs 0+1+3 for a 3-GPU deployment), circe:8011
      (the chat/harness 35B) was intentionally stopped to free GPUs 0/3.
      Every stance_react call then failed the exact same way -- gateway
      logged "llamacpp error: [Errno 111] Connection refused" for
      route=chat served_by=circe-worker-1, surfaced by bus_listener.py as
      the same "stance_react exec result missing thought payload" deferred
      turn -- because this mapping does not know or care whether "chat" is
      actually up. Workaround applied same day (operator-side, no code
      change): services/orion-llm-gateway/.env's LLM_GATEWAY_ROUTE_TABLE_JSON
      temporarily points "chat" and "harness" at circe:8015 (wherever the
      live worker actually is) instead of the dead :8011 -- see that file's
      TEMP comment for the revert. Not fixed here: this function still has
      no way to route around a lane that is configured but not actually
      serving; a real fix would need either a route-health check before
      dispatch or a documented "chat lane down" turn-level failure mode
      distinct from a malformed-payload one.
    - chat_general stance brief: FAST lane ("quick")
    - chat_general final response: DEEP lane ("chat")
    - chat_quick single-pass: FAST lane ("quick")
    - introspect_spark internal analysis: FAST lane ("quick")
    - metacog mode: METACOG lane
    """
    if verb_name in {"harness_finalize_reflect", "orion_response_repair"}:
        return "agent"
    if verb_name == "stance_react":
        return "chat"
    if verb_name == "chat_general" and step_name == "synthesize_chat_stance_brief":
        return "quick"
    if verb_name == "chat_general" and step_name == "llm_chat_general":
        return "chat"
    if verb_name in {"town_forecast", "town_add_event"}:
        return "quick_background"
    if verb_name == "vision_council_interpret":
        return "metacog_perception"
    if verb_name in FAST_SINGLE_PASS_CHAT_VERBS or verb_name == "introspect_spark":
        return "quick"
    if verb_name == "memory_graph_suggest":
        return "quick"
    if mode == "metacog":
        return "metacog"
    return None


def _skip_journal_pageindex_for_automated_trigger(ctx: Dict[str, Any]) -> bool:
    """Skip journal PageIndex for compose paths that would self-loop on journal_entry_index / digest echoes."""
    md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
    jt = md.get("journal_trigger")
    if not isinstance(jt, dict):
        return False
    tk = str(jt.get("trigger_kind") or "")
    sk = str(jt.get("source_kind") or "")
    if tk == "daily_summary" and sk == "scheduler":
        return True
    if tk == "metacog_digest":
        return True
    if tk == "notify_summary":
        return True
    return False


def _scheduler_daily_journal_ctx(ctx: Dict[str, Any]) -> bool:
    """Backward-compatible name; prefer _skip_journal_pageindex_for_automated_trigger."""
    return _skip_journal_pageindex_for_automated_trigger(ctx)


def _journal_pageindex_tree(recall_fragments: List[Dict[str, Any]]) -> Dict[str, Any]:
    journal_frags = [
        frag for frag in recall_fragments
        if "journal" in str(frag.get("source") or "").lower()
        or "journal" in str(frag.get("source_ref") or "").lower()
    ][:8]
    entries: list[dict[str, Any]] = []
    blocks_by_entry: dict[str, list[dict[str, Any]]] = {}
    for frag in journal_frags:
        entry_id = str(frag.get("source_ref") or frag.get("id") or "").strip()
        if not entry_id:
            continue
        text = str(frag.get("snippet") or "").strip()
        tag_set = [str(tag) for tag in (frag.get("tags") or []) if str(tag).strip()]
        entry = {
            "entry_id": entry_id,
            "unit_id": entry_id,
            "created_at": None,
            "mode": next((tag.split(":", 1)[1] for tag in tag_set if tag.startswith("mode:")), None),
            "source_kind": str(frag.get("source") or "journal"),
            "title": _truncate_text(text, 96),
            "stance_summary": None,
            "active_identity_facets": [tag.split(":", 1)[1] for tag in tag_set if tag.startswith("identity:")][:4],
            "active_growth_axes": [tag.split(":", 1)[1] for tag in tag_set if tag.startswith("growth:")][:4],
            "active_relationship_facets": [tag.split(":", 1)[1] for tag in tag_set if tag.startswith("relationship:")][:4],
            "social_posture": [tag.split(":", 1)[1] for tag in tag_set if tag.startswith("posture:")][:3],
            "reflective_themes": [tag.split(":", 1)[1] for tag in tag_set if tag.startswith("theme:")][:4],
            "active_tensions": [tag.split(":", 1)[1] for tag in tag_set if tag.startswith("tension:")][:4],
            "dream_motifs": [tag.split(":", 1)[1] for tag in tag_set if tag.startswith("dream:")][:3],
            "body_excerpt": _truncate_text(text, 180),
        }
        entries.append(entry)
        blocks: list[dict[str, Any]] = []
        for idx, para in enumerate([p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()][:4], start=1):
            blocks.append(
                {
                    "block_id": f"{entry_id}::block::{idx}",
                    "entry_id": entry_id,
                    "block_index": idx,
                    "text": para,
                    "excerpt": _truncate_text(para, 140),
                    "source_kind": entry["source_kind"],
                    "mode": entry["mode"],
                }
            )
        blocks_by_entry[entry_id] = blocks
    return {
        "journal_corpus": {"unit_id": "journal_corpus", "entry_count": len(entries)},
        "entries": entries,
        "blocks_by_entry": blocks_by_entry,
    }


def _journal_pageindex_compose_context(
    *,
    tree: Dict[str, Any],
    selected_entry_ids: List[str],
    selected_block_ids: List[str],
    entry_reasons: Dict[str, Any],
    block_reasons: Dict[str, Any],
    fallback_invoked: bool,
) -> Dict[str, Any]:
    entries = list(tree.get("entries") or [])
    blocks: list[dict[str, Any]] = []
    for item in entries:
        blocks.extend(list((tree.get("blocks_by_entry") or {}).get(str(item.get("entry_id")), [])))
    selected_entries = [entry for entry in entries if str(entry.get("entry_id")) in set(selected_entry_ids)]
    selected_blocks = [blk for blk in blocks if str(blk.get("block_id")) in set(selected_block_ids)]
    return {
        "tree": tree,
        "selected_entries": selected_entries,
        "selected_blocks": selected_blocks,
        "entry_reasons": entry_reasons or {},
        "block_reasons": block_reasons or {},
        "fallback_invoked": bool(fallback_invoked),
    }


def _journal_pageindex_tree_from_service_response(payload: Dict[str, Any]) -> Dict[str, Any]:
    results = payload.get("results") if isinstance(payload, dict) else []
    if not isinstance(results, list):
        results = []

    entries_by_id: Dict[str, Dict[str, Any]] = {}
    blocks_by_entry: Dict[str, list[dict[str, Any]]] = {}
    for idx, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            continue
        entry_id = str(item.get("entry_id") or "").strip() or f"service-entry-{idx}"
        provenance = item.get("provenance") if isinstance(item.get("provenance"), dict) else {}
        created_at = item.get("created_at") or provenance.get("created_at")
        title = item.get("heading") or provenance.get("title") or provenance.get("entry_title")
        source_kind = item.get("source_kind") or provenance.get("source_kind") or "journal"
        body_excerpt = _truncate_text(item.get("excerpt") or provenance.get("excerpt"), 180)
        entry = entries_by_id.get(entry_id)
        if entry is None:
            entry = {
                "entry_id": entry_id,
                "unit_id": entry_id,
                "created_at": created_at,
                "mode": provenance.get("mode"),
                "source_kind": source_kind,
                "title": _truncate_text(title, 96),
                "stance_summary": provenance.get("stance_summary"),
                "active_identity_facets": list(provenance.get("active_identity_facets") or [])[:4],
                "active_growth_axes": list(provenance.get("active_growth_axes") or [])[:4],
                "active_relationship_facets": list(provenance.get("active_relationship_facets") or [])[:4],
                "social_posture": list(provenance.get("social_posture") or [])[:3],
                "reflective_themes": list(provenance.get("reflective_themes") or [])[:4],
                "active_tensions": list(provenance.get("active_tensions") or [])[:4],
                "dream_motifs": list(provenance.get("dream_motifs") or [])[:3],
                "body_excerpt": body_excerpt,
            }
            entries_by_id[entry_id] = entry
            blocks_by_entry[entry_id] = []
        block_id = str(item.get("node_id") or "").strip() or f"{entry_id}::service::{len(blocks_by_entry[entry_id]) + 1}"
        excerpt = _truncate_text(item.get("excerpt"), 140)
        blocks_by_entry[entry_id].append(
            {
                "block_id": block_id,
                "entry_id": entry_id,
                "block_index": len(blocks_by_entry[entry_id]) + 1,
                "text": item.get("excerpt") or "",
                "excerpt": excerpt,
                "source_kind": entry.get("source_kind"),
                "mode": entry.get("mode"),
                "provenance": provenance,
            }
        )

    entries = list(entries_by_id.values())
    return {
        "journal_corpus": {"unit_id": "journal_corpus", "entry_count": len(entries)},
        "entries": entries,
        "blocks_by_entry": blocks_by_entry,
    }


def _journal_pageindex_llm_prompt(kind: str, query: str, items: List[Dict[str, Any]]) -> str:
    item_json = json.dumps(items, ensure_ascii=False)
    if kind == "entry":
        return (
            "Select the most relevant journal entry ids for the query.\n"
            "Return strict JSON: {\"selected_entry_ids\":[...],\"reasons\":{\"id\":\"reason\"}}\n"
            f"Query: {query}\nEntries: {item_json}"
        )
    return (
        "Select the most relevant journal block ids for the query.\n"
        "Return strict JSON: {\"selected_block_ids\":[...],\"reasons\":{\"id\":\"reason\"}}\n"
        f"Query: {query}\nBlocks: {item_json}"
    )


async def _journal_pageindex_select_with_llm(
    *,
    bus: OrionBusAsync,
    source: ServiceRef,
    correlation_id: str,
    query_text: str,
    entries: List[Dict[str, Any]],
    blocks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    llm = LLMGatewayClient(bus)
    reply_channel = f"orion:exec:result:LLMGatewayService:{uuid4()}"

    async def _call(kind: str, payload_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        _pj_step = SimpleNamespace(verb_name="journal_pageindex", step_name="llm_select")
        _pj_lane = resolve_llm_lane_for_step(
            step=_pj_step,
            ctx={"execution_lane": "background", "options": {}, "verb": "journal_pageindex"},
            settings=settings,
        )
        req = ChatRequestPayload(
            profile="deterministic_json",
            messages=[
                LLMMessage(role="system", content="You return only JSON."),
                LLMMessage(role="user", content=_journal_pageindex_llm_prompt(kind, query_text, payload_items)),
            ],
            raw_user_text=query_text,
            options={
                "temperature": 0.0,
                "max_tokens": 250,
                **_pj_lane,
                "verb": "journal_pageindex",
            },
        )
        resp = await llm.chat(
            source=source,
            req=req,
            correlation_id=correlation_id,
            reply_to=reply_channel,
            timeout_sec=min(4.0, float(settings.step_timeout_ms) / 1000.0),
        )
        parsed = _extract_first_json_object(resp.content or "") or {}
        return parsed if isinstance(parsed, dict) else {}

    entry_selection = await _call("entry", entries)
    selected_entry_ids = [str(v) for v in (entry_selection.get("selected_entry_ids") or []) if str(v).strip()]
    selected_blocks_in = [b for b in blocks if str(b.get("entry_id")) in set(selected_entry_ids)]
    block_selection = await _call("block", selected_blocks_in)
    selected_block_ids = [str(v) for v in (block_selection.get("selected_block_ids") or []) if str(v).strip()]
    return {
        "selected_entry_ids": selected_entry_ids,
        "selected_block_ids": selected_block_ids,
        "entry_reasons": entry_selection.get("reasons") if isinstance(entry_selection.get("reasons"), dict) else {},
        "block_reasons": block_selection.get("reasons") if isinstance(block_selection.get("reasons"), dict) else {},
    }


async def run_recall_step(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    ctx: Dict[str, Any],
    correlation_id: str,
    recall_cfg: Dict[str, Any],
    recall_profile: str | None = None,
    step_name: str = "recall",
    step_order: int = -1,
    diagnostic: bool = False,
    rpc_timeout_sec: float | None = None,
    recall_phase: str | None = None,
    retrieval_intent: str | None = None,
    task_hints: Dict[str, Any] | None = None,
    seed_crystallization_id: str | None = None,
    retrieval_query: str | None = None,
) -> Tuple[StepExecutionResult, Dict[str, Any], str]:
    """RecallService bus RPC. If ``rpc_timeout_sec`` is omitted, wait is ``min(STEP_TIMEOUT_MS, lane cap)``:
    ``CHAT_QUICK_RECALL_TIMEOUT_SEC`` for ``ctx['verb']`` in fast single-pass chat verbs, else ``RECALL_RPC_TIMEOUT_SEC``.

    What recall searches for: ``retrieval_query`` when given (PCR phase 3 passes
    the one phase 0+1 used), else ``ctx["retrieval_query"]`` (the caller's
    choice, e.g. a self-inquiry run's standing question), else None and recall
    condenses ``fragment`` itself. ``fragment`` stays the turn text either way.
    ``recall_cfg["query_mode"]`` (``context_only`` for verbs whose YAML says so) and
    ``deadline_ms`` (the RPC wait actually used) ride on the same request.
    """
    t0 = time.time()
    recall_client = RecallClient(bus)
    reply_channel = f"orion:exec:result:RecallService:{uuid4()}"

    recall_timeout = resolve_recall_bus_rpc_wait_sec(
        verb=ctx.get("verb"),
        step_timeout_ms=settings.step_timeout_ms,
        rpc_timeout_override=rpc_timeout_sec,
        recall_rpc_timeout_sec=settings.recall_rpc_timeout_sec,
        chat_quick_recall_rpc_timeout_sec=settings.chat_quick_recall_rpc_timeout_sec,
    )

    fragment_text = _last_user_message(ctx) or ""
    search_text = (
        cap_retrieval_query(retrieval_query)
        if retrieval_query is not None
        else retrieval_query_from_ctx(ctx)
    )
    recall_mode = recall_query_mode_from_cfg(recall_cfg)
    deadline_ms = max(1, int(round(float(recall_timeout) * 1000)))
    _log_grounding_snapshot(
        component=f"recall:{step_name}",
        ctx=ctx,
        correlation_id=correlation_id,
        text_source="last_user_message",
        payload_text=fragment_text,
        recall_included=False,
    )
    trace_val = ctx.get("trace_id") or recall_cfg.get("trace_id") or correlation_id
    active_turn_ids = []
    for candidate in (
        correlation_id,
        trace_val,
        ctx.get("chat_correlation_id"),
        ctx.get("trigger_correlation_id"),
        ctx.get("request_id"),
    ):
        if candidate is None:
            continue
        value = str(candidate).strip()
        if value and value not in active_turn_ids:
            active_turn_ids.append(value)
    lane_val = recall_cfg.get("lane")
    if lane_val is not None:
        lane_val = str(lane_val).strip() or None
    profile_explicit = bool(recall_cfg.get("profile_explicit")) or bool(recall_phase)
    req = RecallQueryV1(
        fragment=fragment_text,
        verb=str(ctx.get("verb") or recall_cfg.get("verb") or "unknown"),
        intent=ctx.get("intent"),
        session_id=ctx.get("session_id"),
        node_id=ctx.get("node_id"),
        profile=recall_profile or recall_cfg.get("profile") or "reflect.v1",
        lane=lane_val,
        profile_explicit=profile_explicit,
        exclude={
            "active_turn_ids": active_turn_ids,
            "active_turn_text": fragment_text,
            "active_turn_ts": time.time(),
        },
        reply_to=reply_channel,
        recall_phase=recall_phase,
        retrieval_intent=retrieval_intent,
        task_hints=task_hints,
        seed_crystallization_id=seed_crystallization_id,
        retrieval_query=search_text,
        deadline_ms=deadline_ms,
        mode=recall_mode,
    )

    logs: List[str] = [
        f"rpc -> RecallService (profile={req.profile}, mode={req.mode}, "
        f"retrieval_query={'caller' if req.retrieval_query else 'none'}, deadline_ms={req.deadline_ms})"
    ]
    debug: Dict[str, Any] = {}
    profile_source = (ctx.get("debug") or {}).get("recall_profile_source")
    override_source = (ctx.get("debug") or {}).get("recall_profile_override_source")
    try:
        res = await recall_client.query(
            source=source,
            req=req,
            correlation_id=correlation_id,
            reply_to=reply_channel,
            timeout_sec=recall_timeout,
        )
        bundle = res.bundle
        debug = {
            "count": len(bundle.items),
            "profile": req.profile,
            "profile_source": profile_source,
            "profile_override_source": override_source,
            "error": None,
        }
        if isinstance(getattr(res, "debug", None), dict):
            decision_dbg = res.debug.get("decision")
            if isinstance(decision_dbg, dict):
                debug["decision"] = decision_dbg
                if isinstance(decision_dbg.get("backend_counts"), dict):
                    debug["backend_counts"] = decision_dbg["backend_counts"]
                recall_dbg = decision_dbg.get("recall_debug")
                if isinstance(recall_dbg, dict):
                    # Hoist only what recall sent. The stamp-only reply (diagnostic off) carries no
                    # drop counts or selection summary; an empty {} here would read as "measured,
                    # nothing dropped" (Orion r2 on PR #4741, q5).
                    if isinstance(recall_dbg.get("source_gating"), dict):
                        debug["source_gating"] = recall_dbg["source_gating"]
                    if isinstance(decision_dbg.get("dropped"), dict):
                        debug["drop_counts"] = decision_dbg["dropped"]
                    if isinstance(recall_dbg.get("selected_summary"), list):
                        debug["selected_summary"] = recall_dbg["selected_summary"]
                    if isinstance(recall_dbg.get("latency_breakdown_ms"), dict):
                        debug["latency_breakdown_ms"] = recall_dbg["latency_breakdown_ms"]
                    pe = recall_dbg.get("pressure_events")
                    if isinstance(pe, list) and pe:
                        debug["pressure_events"] = pe
                    for hoist_key in ("compare_summary", "anchor_plan_summary", "selected_evidence_cards"):
                        if recall_dbg.get(hoist_key) is not None:
                            debug[hoist_key] = recall_dbg.get(hoist_key)
                    # Epic 4: continuity thread authorship + self-echo bound, stamped by recall.
                    pcr_dbg = recall_dbg.get("pcr")
                    if isinstance(pcr_dbg, dict) and isinstance(pcr_dbg.get("continuity_authorship"), dict):
                        debug["continuity_authorship"] = pcr_dbg["continuity_authorship"]
        from orion.cognition.recall_query import recall_ctx_merge_from_reply

        memory_digest = bundle.rendered if hasattr(bundle, "rendered") else ""
        debug["memory_digest"] = memory_digest
        debug["memory_digest_chars"] = len(memory_digest or "")
        ctx.update(recall_ctx_merge_from_reply(res))
        ctx["recall_fragments"] = [i.model_dump(mode="json") for i in bundle.items]
        ctx["memory_used"] = True
        recall_fragments = list((ctx.get("recall_bundle") or {}).get("fragments") or [])
        debug["items"] = [
            {
                "id": frag.get("id"),
                "source": frag.get("source"),
                "score": frag.get("score"),
                "snippet": _truncate_text(frag.get("snippet"), 180),
                "title": _truncate_text((frag.get("source_ref") or frag.get("uri") or ""), 120),
            }
            for frag in recall_fragments[:8]
        ]

        # Journal PageIndex MVP (journals-only reflective/identity/continuity lane)
        user_query = fragment_text
        try:
            if _skip_journal_pageindex_for_automated_trigger(ctx):
                _md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
                _jt = _md.get("journal_trigger") if isinstance(_md.get("journal_trigger"), dict) else {}
                logger.debug(
                    "journal_pageindex_skipped_automated_trigger corr_id=%s trigger_kind=%s",
                    correlation_id,
                    _jt.get("trigger_kind"),
                )
            elif _journal_pageindex_query(user_query):
                service_invoked = False
                service_status = "unavailable"
                final_impl = "native_fallback"
                fallback_invoked = False

                service_tree: Dict[str, Any] | None = None
                service_payload: Dict[str, Any] | None = None
                service_available = False
                try:
                    pageindex_client = JournalPageIndexClient()
                    service_invoked = True
                    status = pageindex_client.get_journal_corpus_status()
                    service_available = True
                    if not bool(status.get("build_success")):
                        raise RuntimeError("journal pageindex corpus is not built")
                    service_payload = pageindex_client.query_journal_pageindex(user_query, allow_fallback=False, top_k=8)
                    service_tree = _journal_pageindex_tree_from_service_response(service_payload)
                    service_status = "success"
                except Exception as service_exc:
                    fallback_invoked = True
                    if service_invoked and service_status != "success":
                        service_status = "error" if service_available else "unavailable"
                    logger.warning("journal_pageindex_service_error corr_id=%s error=%s", correlation_id, service_exc)

                if service_tree and list(service_tree.get("entries") or []):
                    entries = list(service_tree.get("entries") or [])
                    blocks: list[dict[str, Any]] = []
                    for item in entries:
                        blocks.extend(list((service_tree.get("blocks_by_entry") or {}).get(str(item.get("entry_id")), [])))
                    selected_entry_ids = [str(item.get("entry_id")) for item in entries if str(item.get("entry_id")).strip()]
                    selected_block_ids = [str(item.get("block_id")) for item in blocks if str(item.get("block_id")).strip()]
                    ctx["journal_pageindex_context"] = _journal_pageindex_compose_context(
                        tree=service_tree,
                        selected_entry_ids=selected_entry_ids,
                        selected_block_ids=selected_block_ids,
                        entry_reasons={},
                        block_reasons={},
                        fallback_invoked=False,
                    )
                    final_impl = "service"
                    fallback_invoked = False
                else:
                    tree = _journal_pageindex_tree(recall_fragments)
                    entries = list(tree.get("entries") or [])
                    if entries:
                        blocks: list[dict[str, Any]] = []
                        for item in entries:
                            blocks.extend(list((tree.get("blocks_by_entry") or {}).get(str(item.get("entry_id")), [])))
                        selection = await _journal_pageindex_select_with_llm(
                            bus=bus,
                            source=source,
                            correlation_id=correlation_id,
                            query_text=user_query,
                            entries=entries,
                            blocks=blocks,
                        )
                        selected_entry_ids = list(selection.get("selected_entry_ids") or [])
                        selected_block_ids = list(selection.get("selected_block_ids") or [])
                        native_selection_fallback = False
                        if not selected_entry_ids:
                            native_selection_fallback = True
                            selected_entry_ids = [str(entries[0].get("entry_id"))]
                        if not selected_block_ids:
                            native_selection_fallback = True
                        ctx["journal_pageindex_context"] = _journal_pageindex_compose_context(
                            tree=tree,
                            selected_entry_ids=selected_entry_ids,
                            selected_block_ids=selected_block_ids,
                            entry_reasons=selection.get("entry_reasons") or {},
                            block_reasons=selection.get("block_reasons") or {},
                            fallback_invoked=True,
                        )
                        final_impl = "legacy_fallback" if native_selection_fallback else "native_fallback"
                        fallback_invoked = True
                    else:
                        final_impl = "legacy_fallback"
                        fallback_invoked = True

                context_payload = ctx.get("journal_pageindex_context") if isinstance(ctx.get("journal_pageindex_context"), dict) else {}
                selected_entries = context_payload.get("selected_entries") if isinstance(context_payload, dict) else []
                selected_blocks = context_payload.get("selected_blocks") if isinstance(context_payload, dict) else []
                selected_entry_ids = [
                    str(item.get("entry_id"))
                    for item in (selected_entries if isinstance(selected_entries, list) else [])
                    if isinstance(item, dict) and str(item.get("entry_id")).strip()
                ]
                selected_block_ids = [
                    str(item.get("block_id"))
                    for item in (selected_blocks if isinstance(selected_blocks, list) else [])
                    if isinstance(item, dict) and str(item.get("block_id")).strip()
                ]
                logger.info(
                    "journal_pageindex_path corr_id=%s journal_pageindex_impl=%s pageindex_service_invoked=%s pageindex_service_status=%s selected_entry_ids=%s selected_block_ids=%s fallback_invoked=%s final_context_entry_count=%s",
                    correlation_id,
                    final_impl,
                    service_invoked,
                    service_status,
                    selected_entry_ids,
                    selected_block_ids,
                    fallback_invoked,
                    len(selected_entry_ids),
                )
            else:
                logger.debug("journal_pageindex_skipped corr_id=%s", correlation_id)
        except Exception as exc:
            logger.warning("journal_pageindex_error corr_id=%s error=%s", correlation_id, exc)

        logs.append(f"ok <- RecallService ({len(bundle.items)} items)")
        logger.info(
            "recall_visibility corr_id=%s trace_id=%s session_id=%s profile=%s profile_source=%s override_source=%s items=%s source_gating=%s drop_counts=%s latency_breakdown_ms=%s summary=%s",
            correlation_id,
            trace_val,
            ctx.get("session_id"),
            req.profile,
            profile_source,
            override_source,
            len(recall_fragments),
            debug.get("source_gating"),
            debug.get("drop_counts"),
            debug.get("latency_breakdown_ms"),
            debug["items"],
        )

        return (
            StepExecutionResult(
                status="success",
                verb_name=str(ctx.get("verb") or "unknown"),
                step_name=step_name,
                order=step_order,
                result={"RecallService": debug},
                latency_ms=int((time.time() - t0) * 1000),
                node=settings.node_name,
                logs=logs,
            ),
            debug,
            memory_digest,
        )
    except Exception as e:
        logs.append(f"exception <- RecallService: {e}")
        debug["error"] = str(e)
        logger.warning(
            "recall_visibility corr_id=%s trace_id=%s session_id=%s profile=%s error=%s",
            correlation_id,
            trace_val,
            ctx.get("session_id"),
            req.profile,
            e,
        )
        return (
            StepExecutionResult(
                status="fail",
                verb_name=str(ctx.get("verb") or "unknown"),
                step_name=step_name,
                order=step_order,
                result={"RecallService": debug},
                latency_ms=int((time.time() - t0) * 1000),
                node=settings.node_name,
                logs=logs,
                error=str(e),
            ),
            debug,
            "",
        )


def _ctx_user_text_for_skill_hints(ctx: Dict[str, Any]) -> str:
    """Best-effort outer user text for skills that infer options from natural language (e.g. docker prune)."""
    for key in ("raw_user_text", "user_message"):
        v = ctx.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    lm = _last_user_message(ctx)
    return str(lm or "").strip()


def _plan_request_from_step_ctx(
    step: ExecutionStep,
    ctx: Dict[str, Any],
    correlation_id: str,
) -> PlanExecutionRequest:
    """Rebuild PlanExecutionRequest args/context from exec ctx (merged from payload.args.extra and plan metadata)."""
    pm = ctx.get("plan_metadata") if isinstance(ctx.get("plan_metadata"), dict) else {}
    skill_args: Dict[str, Any] = {}
    if isinstance(pm.get("skill_args"), dict):
        skill_args.update(pm["skill_args"])
    if isinstance(ctx.get("skill_args"), dict):
        skill_args.update(ctx["skill_args"])
    md_top = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
    # Plain ctx["metadata"]["skill_args"] is what a direct chat-dispatch caller sets (e.g.
    # CortexChatRequest(metadata={"skill_args": {...}}) from services/orion-hub/scripts/api_routes.py's
    # /api/debug/container-bringup) -- it survives Hub -> Gateway -> Orch -> here verbatim
    # (orion-cortex-orch/app/orchestrator.py:_build_context sets ctx["metadata"] = req.context.metadata).
    # Without this, that skill_args silently never reached the verb: confirmed live 2026-08-12,
    # skills.docker.compose_service_bringup.v1 always saw service=None despite the caller setting it.
    top_level_sa = md_top.get("skill_args")
    if isinstance(top_level_sa, dict):
        skill_args.update(top_level_sa)
    # capability_bridge_skill_args stays a distinct, narrower key for nested capability-bridge calls and
    # is applied last so it can still override a direct dispatch's skill_args in that specific scenario.
    bridge_sa = md_top.get("capability_bridge_skill_args")
    if isinstance(bridge_sa, dict):
        skill_args.update(bridge_sa)
    verb_n = str(step.verb_name or "")
    # Capability-bridge nested calls carry user text on Cortex context (raw_user_text / messages) but
    # historically did not populate plan.metadata.skill_args — NL run_mode for docker prune never fired.
    if "docker_prune_stopped_containers" in verb_n:
        hint_keys = ("text", "user_request", "request", "prompt", "natural_language", "instruction", "description")
        if not any(isinstance(skill_args.get(k), str) and str(skill_args.get(k)).strip() for k in hint_keys):
            ut = _ctx_user_text_for_skill_hints(ctx)
            if ut:
                skill_args["user_request"] = ut
                logger.info(
                    "docker_prune_skill_args_injected corr=%s verb=%s user_request_len=%s head=%r",
                    correlation_id,
                    verb_n,
                    len(ut),
                    ut[:200],
                )
            else:
                logger.info(
                    "docker_prune_skill_args_empty_hints corr=%s verb=%s ctx_keys=%s raw_user_text=%r",
                    correlation_id,
                    verb_n,
                    sorted(str(k) for k in ctx.keys())[:40],
                    (ctx.get("raw_user_text") or "")[:120],
                )
    # Nested capability bridge passes user text as messages/raw_user_text but often omits
    # plan.metadata.skill_args; notify_chat_message reads body_text (not planner "text").
    if "notify_chat_message" in verb_n:
        if not str(skill_args.get("body_text") or "").strip():
            ut = _ctx_user_text_for_skill_hints(ctx)
            if ut:
                skill_args["body_text"] = ut
                logger.info(
                    "notify_chat_skill_args_injected corr=%s verb=%s body_text_len=%s head=%r",
                    correlation_id,
                    verb_n,
                    len(ut),
                    ut[:200],
                )
    # Same gap, third occurrence (review finding, 2026-08-21, caught before
    # shipping this time instead of after a live miss like the two cases
    # above): ask_camera is capability_backed/requires_capability_selector,
    # so a real chat turn routes through capability_bridge's nested call
    # exactly like docker_prune/notify_chat_message do -- the user's actual
    # question lives on ctx (raw_user_text/messages), not
    # plan.metadata.skill_args, unless injected here. Without this,
    # AskCameraVerb's own skill_args.get("question") always saw empty and
    # returned missing_question regardless of what the user actually asked.
    if "ask_camera" in verb_n:
        if not str(skill_args.get("question") or "").strip():
            ut = _ctx_user_text_for_skill_hints(ctx)
            if ut:
                skill_args["question"] = ut
                logger.info(
                    "ask_camera_skill_args_injected corr=%s verb=%s question_len=%s head=%r",
                    correlation_id,
                    verb_n,
                    len(ut),
                    ut[:200],
                )
    extra: Dict[str, Any] = {}
    if skill_args:
        extra["skill_args"] = skill_args
    for key in ("packs", "options", "mode", "recall", "diagnostic"):
        if key in ctx and ctx[key] is not None:
            extra[key] = ctx[key]
    ctx_metadata: Dict[str, Any] = dict(pm) if isinstance(pm, dict) else {}
    if skill_args:
        ctx_metadata["skill_args"] = skill_args
    return PlanExecutionRequest(
        plan=ExecutionPlan(verb_name=step.verb_name, steps=[]),
        args=PlanExecutionArgs(
            request_id=str(ctx.get("request_id") or correlation_id),
            user_id=ctx.get("user_id"),
            trigger_source=ctx.get("trigger_source"),
            extra=extra,
        ),
        context={"metadata": ctx_metadata, "turn_origin": _turn_origin_for_step(ctx)},
    )


# Set by ctx_with_tool_input, read by _turn_origin_for_step. Never read from model output.
TURN_ORIGIN_PIN_KEY = "_turn_origin_before_tool_input"


def ctx_with_tool_input(ctx: Dict[str, Any], tool_input: Dict[str, Any]) -> Dict[str, Any]:
    """The step ctx for a tool the planner chose: ctx with the tool's input spread on top, as before.

    The tool input is MODEL OUTPUT. Spread on top it can overwrite ctx["metadata"], ctx["options"] and
    ctx["trigger_source"], the very keys the turn origin is read from, so a planner in a machine-started
    run could write utterance_origin="juniper" for itself. The origin is therefore taken from ctx BEFORE
    the merge and pinned under a key that is written after it."""
    origin = _turn_origin_for_step(ctx)
    merged = {**ctx, **tool_input}
    merged[TURN_ORIGIN_PIN_KEY] = origin
    return merged


def _turn_origin_for_step(ctx: Dict[str, Any]) -> Dict[str, Any]:
    pinned = ctx.get(TURN_ORIGIN_PIN_KEY)
    if isinstance(pinned, dict):
        return dict(pinned)
    return _turn_origin_from_ctx(ctx)


def _turn_origin_from_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Who started this turn, for a skill verb that must know (body car Phase 6 spec 6.2 step 1:
    skills.body.traverse.v1 runs only from a chat turn with Juniper).

    Facts the callers already set, copied as they are, never inferred here:
    - utterance_origin: the Hub writes "juniper" only for a message Juniper typed
      (services/orion-hub/scripts/cortex_request_builder.py); curiosity writes "orion"; every other
      caller writes nothing. It reaches ctx["metadata"] through cortex-orch's _build_context.
    - policy_dispatch_only / options.source: set by orion-actions, workflows, durable runs and the
      capability bridge for machine dispatch.
    - capability_bridge / workflow_subverb: metadata marks of a nested bridge or workflow call.
    Before this block a skill adapter could not see any of them: only skill_args survived the rebuild.
    """
    md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
    opts = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    origin = md.get("utterance_origin")
    source = opts.get("source")
    return {
        "utterance_origin": origin if isinstance(origin, str) else None,
        "policy_dispatch_only": bool(opts.get("policy_dispatch_only") or ctx.get("policy_dispatch_only")),
        "options_source": source if isinstance(source, str) else None,
        "capability_bridge": bool(md.get("capability_bridge")),
        "workflow_subverb": bool(md.get("workflow_subverb")),
        "trigger_source": ctx.get("trigger_source") if isinstance(ctx.get("trigger_source"), str) else None,
    }


def _local_skill_payload_failure_reason(skill_payload: Dict[str, Any]) -> str | None:
    """
    If a SkillVerbOutput model_dump indicates the skill did not succeed in-domain, return a short reason
    so the exec step is marked fail (orch ok=false) instead of false-green success.
    """
    if not isinstance(skill_payload, dict):
        return None
    if skill_payload.get("ok") is False:
        err = skill_payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err.get("message") or "").strip() or None
        return str(skill_payload.get("status") or "failed").strip() or None
    meta = skill_payload.get("metadata")
    if not isinstance(meta, dict):
        return None
    sr = meta.get("skill_result")
    if not isinstance(sr, dict):
        return None
    # Mesh / tailscale-style
    if sr.get("unsupported") is True and sr.get("available") is False:
        return str(sr.get("reason") or "unsupported").strip() or "unsupported"
    if sr.get("available") is False and sr.get("reason"):
        return str(sr.get("reason")).strip()
    # Disk snapshot: only when every device is unsupported (e.g. smartctl missing), not when some
    # failed/warned with real probe output.
    devices = sr.get("devices")
    summary = sr.get("summary")
    if isinstance(devices, list) and isinstance(summary, dict) and len(devices) > 0:
        unsup = int(summary.get("unsupported") or 0)
        healthy = int(summary.get("healthy") or 0)
        failed = int(summary.get("failed") or 0)
        warning = int(summary.get("warning") or 0)
        if unsup >= len(devices) and healthy == 0 and failed == 0 and warning == 0:
            return "disk_health_unavailable_for_all_probed_devices"
    return None


# config/field/orion_field_topology.v1.yaml's closed node set. Validated
# against explicitly rather than trusting llm-gateway's free-text
# meta.served_by label -- a misconfigured or off-convention served_by value
# (wrong case, missing "-worker" suffix, a future node not yet in the
# topology) must degrade to None, not create a phantom node_vectors entry in
# field-digester (services/orion-field-digester/app/digestion/perturbation.py
# creates whatever node_id it's handed, with no whitelist of its own).
# hecate added 2026-10-14 with its topology entry (on-demand agent-deep node).
# atlas kept: circe's workers still carry "atlas-*" served_by labels.
_KNOWN_FIELD_NODES = frozenset({"atlas", "athena", "circe", "hecate", "prometheus"})


def _normalize_served_by_to_node(served_by: Any) -> str | None:
    """Reduce llm-gateway's meta.served_by worker label (e.g. "atlas-worker-1",
    "atlas-worker-fast-1") to the canonical field-topology node id ("atlas").

    llm-gateway's LLM_GATEWAY_ROUTE_TABLE_JSON labels workers as
    "{node}-worker[-lane][-N]" (config/field/orion_field_topology.v1.yaml's
    node ids are the prefix before the first "-worker"). Not every served_by
    value is guaranteed to follow this convention (misconfigured or future
    route entries), so an unrecognized shape degrades to None rather than
    guessing -- the field-digester side falls back to attributing
    reasoning_load to the orchestrating node when this is None, so a bad
    served_by value can't ever paint a wrong node, only lose attribution.
    """
    if not isinstance(served_by, str) or not served_by.strip():
        return None
    node = served_by.strip().lower().split("-worker")[0]
    return node if node in _KNOWN_FIELD_NODES else None


def _forward_llm_uncertainty_metadata(payload: Any, ctx: Dict[str, Any]) -> None:
    """Copy gateway meta.llm_uncertainty into execution ctx metadata for Hub spark_meta merge."""
    gw_meta = payload.get("meta") if isinstance(payload, dict) else None
    if isinstance(gw_meta, dict):
        unc = gw_meta.get("llm_uncertainty")
        if isinstance(unc, dict):
            md = ctx.setdefault("metadata", {})
            if isinstance(md, dict):
                md["llm_uncertainty"] = unc
        node = _normalize_served_by_to_node(gw_meta.get("served_by"))
        if node:
            ctx["llm_serving_node"] = node


async def _attempt_mind_handoff_chat_stance_shortcut(
    *,
    step: ExecutionStep,
    service: str,
    ctx: Dict[str, Any],
    merged_result: Dict[str, Any],
    logs: List[str],
    correlation_id: str,
    spark_vector: list[float] | None,
    t0: float,
    record_scoped_step: Callable[..., None],
    node_name: str,
) -> StepExecutionResult | None:
    """If Orch supplied a validated Mind handoff, skip the LLM stance synthesis step."""
    if (
        service == "LLMGatewayService"
        and str(step.verb_name or "") == "chat_general"
        and str(step.step_name or "") == "synthesize_chat_stance_brief"
    ):
        md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
        if (
            md.get("mind_skip_stance_synthesis") is True
            and md.get("mind_quality") == "meaningful_synthesis"
            and md.get("mind_authorized_for_stance_skip") is True
            and isinstance(md.get("mind_handoff"), dict)
        ):
            sp = md["mind_handoff"].get("stance_payload")
            if isinstance(sp, dict):
                try:
                    parsed_brief = ChatStanceBrief.model_validate(sp)
                except Exception:
                    parsed_brief = None
                if parsed_brief is not None:
                    synthesized_brief = parsed_brief.model_dump(mode="json")
                    ctx["chat_stance_brief"] = synthesized_brief
                    # Same observability write as the LLM-synthesis path below --
                    # without it, every Mind-handoff turn (this shortcut's whole
                    # purpose) would be invisible to the "what did stance decide"
                    # query this table exists to answer. Enforce did not run, so
                    # raw_* stays null. This step is chat_general, not
                    # stance_react, so the hub grounding hop does not also publish.
                    await publish_chat_stance_classification(ctx, parsed_brief)
                    ctx["chat_stance_debug"] = build_chat_stance_debug_payload(
                        ctx=ctx,
                        synthesized_brief=synthesized_brief,
                        final_brief=synthesized_brief,
                        fallback_invoked=False,
                        normalized_applied=False,
                        semantic_fallback=False,
                        quality_modified=False,
                        parse_error=None,
                    )
                    merged_result["LLMGatewayService"] = {"skipped": True, "reason": "mind_handoff_stance_payload"}
                    merged_result["ChatStanceBrief"] = ctx["chat_stance_brief"]
                    merged_result["ChatStanceDebug"] = ctx["chat_stance_debug"]
                    logs.append("exec <- mind_handoff stance_payload (LLM stance synthesis skipped)")
                    record_scoped_step("success", None, merged_result, logs)
                    return StepExecutionResult(
                        status="success",
                        verb_name=step.verb_name,
                        step_name=step.step_name,
                        order=step.order,
                        result=merged_result,
                        spark_vector=spark_vector,
                        latency_ms=int((time.time() - t0) * 1000),
                        node=node_name,
                        logs=logs,
                    )
    return None


async def call_step_services(
    bus: OrionBusAsync,
    *,
    source: ServiceRef,
    step: ExecutionStep,
    ctx: Dict[str, Any],
    correlation_id: str,
    diagnostic: bool = False,
) -> StepExecutionResult:
    t0 = time.time()
    logs: List[str] = []
    merged_result: Dict[str, Any] = {}
    spark_vector: list[float] | None = None
    step_failed = False
    step_error: str | None = None

    logger.info(f"--- EXEC STEP '{step.step_name}' START ---")
    logger.info(f"Context Keys available: {list(ctx.keys())}")
    run_scope = str(correlation_id)
    current_scope = str(ctx.get("_run_scope_corr_id") or "")
    if current_scope and current_scope != run_scope:
        logger.warning(
            "state_scope_reset corr_id=%s previous_scope=%s keys=%s",
            correlation_id,
            current_scope,
            sorted(list((ctx.get("prior_step_results_by_corr") or {}).keys()))[:10],
        )
    ctx["_run_scope_corr_id"] = run_scope
    scoped_results = ctx.get("prior_step_results_by_corr")
    if not isinstance(scoped_results, dict):
        scoped_results = {}
        ctx["prior_step_results_by_corr"] = scoped_results
    if run_scope not in scoped_results:
        scoped_results[run_scope] = []
    if not isinstance(ctx.get("prior_step_results"), list):
        ctx["prior_step_results"] = list(scoped_results[run_scope])

    step_timeout_sec = (step.timeout_ms or 60000) / 1000.0
    effective_timeout = step_timeout_sec

    llm_client = LLMGatewayClient(bus)

    def _record_scoped_step(
        status: str,
        error: str | None = None,
        result_payload: Dict[str, Any] | None = None,
        logs_payload: List[str] | None = None,
    ) -> None:
        scoped = ctx.get("prior_step_results_by_corr")
        if not isinstance(scoped, dict):
            return
        scoped_list = scoped.get(run_scope)
        if not isinstance(scoped_list, list):
            scoped_list = []
            scoped[run_scope] = scoped_list
        scoped_entry = {
            "step_name": step.step_name,
            "verb_name": step.verb_name,
            "status": status,
            "error": error,
            "services": list(step.services or []),
        }
        if isinstance(result_payload, dict):
            scoped_entry["result"] = result_payload
        if isinstance(logs_payload, list):
            scoped_entry["logs"] = list(logs_payload)
        scoped_list.append(scoped_entry)
        ctx["prior_step_results"] = list(scoped_list)

    if _should_prepare_brain_reply_context(step=step, ctx=ctx):
        await prepare_brain_reply_context(ctx)

    if str(step.verb_name or "") == "chat_general" and str(step.step_name or "") == "synthesize_chat_stance_brief":
        await ensure_chat_stance_pipeline_ctx(ctx)

    # Skill YAMLs may list services: [] while the work is implemented as local verb_adapters.
    # Without this branch the service loop runs zero times and final_text assembly sees no candidates.
    if not step.services and str(step.verb_name or "").startswith("skills."):
        from . import verb_adapters as _verb_adapters  # noqa: F401 — register skills.* on registry

        from orion.core.verbs.registry import registry

        verb_cls = registry.get(step.verb_name)
        if verb_cls is None:
            err = f"local_skill_verb_not_registered:{step.verb_name}"
            logger.error(
                "local_skill_verb_missing_registry corr_id=%s verb=%s — empty services with no registered adapter; "
                "check cortex-exec loads verb_adapters",
                correlation_id,
                step.verb_name,
            )
            logs.append(f"fail <- {err}")
            merged_result["error"] = {"message": err, "verb": step.verb_name}
            _record_scoped_step("fail", err, merged_result, logs)
            return StepExecutionResult(
                status="fail",
                verb_name=step.verb_name,
                step_name=step.step_name,
                order=step.order,
                result=merged_result,
                latency_ms=int((time.time() - t0) * 1000),
                node=settings.node_name,
                logs=logs,
                error=err,
            )
        logs.append(f"exec -> local_skill_verb:{step.verb_name}")
        try:
            plan_req = _plan_request_from_step_ctx(step, ctx, correlation_id)
            vctx = VerbContext(
                request_id=str(ctx.get("request_id") or correlation_id),
                meta={
                    "correlation_id": correlation_id,
                    "bus": bus,
                    "source": source,
                },
            )
            raw = verb_cls().execute(vctx, plan_req)
            if inspect.isawaitable(raw):
                out, _effects = await raw
            else:
                out, _effects = raw
            merged_result[step.verb_name] = out.model_dump(mode="json")
            fail_reason = _local_skill_payload_failure_reason(merged_result[step.verb_name])
            if fail_reason:
                logs.append(f"fail <- local_skill_domain_negative:{step.verb_name}:{fail_reason}")
                _record_scoped_step("fail", fail_reason, merged_result, logs)
                return StepExecutionResult(
                    status="fail",
                    verb_name=step.verb_name,
                    step_name=step.step_name,
                    order=step.order,
                    result=merged_result,
                    spark_vector=spark_vector,
                    latency_ms=int((time.time() - t0) * 1000),
                    node=settings.node_name,
                    logs=logs,
                    error=fail_reason,
                )
        except Exception as e:
            logger.exception("local_skill_verb_failed verb=%s", step.verb_name)
            logs.append(f"exception <- local_skill_verb:{step.verb_name}: {e}")
            _record_scoped_step("fail", str(e), merged_result, logs)
            return StepExecutionResult(
                status="fail",
                verb_name=step.verb_name,
                step_name=step.step_name,
                order=step.order,
                result=merged_result,
                latency_ms=int((time.time() - t0) * 1000),
                node=settings.node_name,
                logs=logs,
                error=str(e),
            )
        _record_scoped_step("success", None, merged_result, logs)
        return StepExecutionResult(
            status="success",
            verb_name=step.verb_name,
            step_name=step.step_name,
            order=step.order,
            result=merged_result,
            spark_vector=spark_vector,
            latency_ms=int((time.time() - t0) * 1000),
            node=settings.node_name,
            logs=logs,
        )

    for service in step.services:
        reply_channel = f"orion:exec:result:{service}:{uuid4()}"

        # IMPORTANT: render prompts per-service so MetacogContextService mutations take effect
        if step.verb_name in {"chat_general", "chat_quick", "chat_kids_story"}:
            # Town speech is a different world. Skip the house brief so this
            # turn does not narrate the walkway camera. The same skip also
            # leaves the fallback session key "global" unstamped. See
            # town_speech_surface.
            if town_speech_surface(ctx):
                ctx.pop("situation_brief", None)
                ctx.pop("situation_prompt_fragment", None)
                ctx.pop("world_context_capsule", None)
                ctx["world_context_capsule_loaded"] = False
            else:
                try:
                    if not isinstance(ctx.get("presence_context"), dict):
                        md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
                        if isinstance(md.get("presence_context"), dict):
                            ctx["presence_context"] = md.get("presence_context")
                    situation_brief, situation_fragment = await build_situation_for_ctx(ctx, settings)
                    if situation_brief:
                        ctx["situation_brief"] = situation_brief
                        ctx["presence_context"] = situation_brief.get("presence")
                        ctx["temporal_phase"] = (situation_brief.get("conversation_phase") or {}).get("phase_change")
                        ctx["situation_affordances"] = situation_brief.get("affordances") or []
                    if situation_fragment:
                        ctx["situation_prompt_fragment"] = situation_fragment
                except Exception as situation_exc:
                    logger.warning("situation_context_build_failed corr_id=%s error=%s", correlation_id, situation_exc)
            world_capsule = None
            capsule_diag = {
                "capsule_age_hours": None,
                "capsule_filtered_reason": "none",
                "stance_world_context_items_used": 0,
                "politics_context_suppressed": True,
            }
            if town_speech_surface(ctx):
                capsule_diag["capsule_filtered_reason"] = "aitown_surface"
            elif settings.world_pulse_stance_enabled:
                md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
                candidate = md.get("world_context_capsule") if isinstance(md.get("world_context_capsule"), dict) else None
                if candidate is None:
                    # Primary source: orion:world_context:daily_capsule bus Hunter
                    # (main.py's world_context_capsule_listener), a plain in-process
                    # dict read -- no I/O, never blocks.
                    candidate = get_world_context_capsule_cache().get()
                if candidate is None:
                    # Last-resort fallback for the window before the bus has ever
                    # delivered a capsule in this process's lifetime (fresh
                    # deploy/restart): bounded HTTP fetch, offloaded to a thread so
                    # a cache-miss can't stall the event loop.
                    candidate = await asyncio.to_thread(
                        fetch_latest_world_context_capsule,
                        base_url=str(settings.world_pulse_base_url),
                        timeout_seconds=float(settings.world_pulse_capsule_fetch_timeout_seconds),
                        cache_ttl_seconds=int(settings.world_pulse_capsule_cache_ttl_seconds),
                    )
                world_capsule, capsule_diag = _filter_world_context_capsule(
                    candidate,
                    min_confidence=float(settings.world_pulse_stance_min_confidence),
                    max_topics=int(settings.world_pulse_stance_max_topics),
                    max_age_hours=int(settings.world_pulse_stance_max_age_hours),
                    politics_default=str(settings.world_pulse_politics_stance_default),
                )
            if world_capsule:
                ctx["world_context_capsule"] = world_capsule
                ctx["world_context_capsule_loaded"] = True
            else:
                ctx["world_context_capsule_loaded"] = False
            ctx["capsule_age_hours"] = capsule_diag.get("capsule_age_hours")
            ctx["capsule_filtered_reason"] = capsule_diag.get("capsule_filtered_reason")
            ctx["stance_world_context_items_used"] = capsule_diag.get("stance_world_context_items_used")
            ctx["politics_context_suppressed"] = capsule_diag.get("politics_context_suppressed")
            journal_ctx = ctx.get("journal_pageindex_context") if isinstance(ctx.get("journal_pageindex_context"), dict) else {}
            selected_entries = journal_ctx.get("selected_entries") if isinstance(journal_ctx, dict) else []
            pageindex_result_count = len(selected_entries) if isinstance(selected_entries, list) else 0
            consumed_by = _journal_pageindex_step_consumed_by(
                chat_verb=str(step.verb_name or ""),
                step_name=str(step.step_name or ""),
            )
            logger.info(
                "chat_journal_pageindex_usage chat_verb=%s mode=%s journal_pageindex_context_present=%s journal_pageindex_impl=%s pageindex_result_count=%s consumed_by=%s",
                step.verb_name,
                ctx.get("mode"),
                bool(journal_ctx),
                _journal_pageindex_impl_from_ctx(ctx),
                pageindex_result_count,
                consumed_by,
            )
            ctx["message_history"] = _format_message_history_for_chat_prompt(ctx.get("messages"))
            if step.verb_name == "chat_general" and step.step_name == "synthesize_chat_stance_brief":
                _load_prior_stance_into_ctx(ctx)
            if step.verb_name == "chat_general" and step.step_name == "llm_chat_general":
                if suppress_chat_general_speech_identity_priming(ctx):
                    logs.append("info <- suppressed identity kernel priming for ordinary chat_general speech turn")
        bound_grade_digest(ctx)
        prompt = _render_prompt(step.prompt_template or "", ctx) if step.prompt_template else ""

        draft_ctx_overflow: str | None = None

        shortcut = await _attempt_mind_handoff_chat_stance_shortcut(
            step=step,
            service=service,
            ctx=ctx,
            merged_result=merged_result,
            logs=logs,
            correlation_id=correlation_id,
            spark_vector=spark_vector,
            t0=t0,
            record_scoped_step=_record_scoped_step,
            node_name=settings.node_name,
        )
        if shortcut is not None:
            return shortcut

        # ---- Lane A metacog publish prompt diagnostics + preflight ----
        metacog_phase: str | None = None
        metacog_section_keys: tuple[str, ...] = ()
        if service == "MetacogDraftService":
            metacog_phase = "draft"
            metacog_section_keys = _METACOG_DRAFT_CTX_LEN_KEYS

        metacog_budget_ok = True
        metacog_section_sizes: Dict[str, int] = {}
        metacog_prompt_chars = len(prompt or "")
        metacog_prompt_limit = 0
        draft_trim_applied: list[str] = []
        if metacog_phase:
            metacog_section_sizes = _log_metacog_publish_prompt_diagnostics(
                service=service,
                phase=metacog_phase,
                correlation_id=correlation_id,
                prompt=prompt,
                ctx=ctx,
                section_keys=metacog_section_keys,
            )
            metacog_budget_ok, metacog_section_sizes, metacog_prompt_chars, metacog_prompt_limit = (
                _enforce_metacog_publish_prompt_budget(
                    service=service,
                    phase=metacog_phase,
                    prompt=prompt,
                    ctx=ctx,
                    correlation_id=correlation_id,
                    section_keys=metacog_section_keys,
                )
            )
            if metacog_phase == "draft" and metacog_budget_ok and step.prompt_template:
                prompt, draft_ctx_overflow, draft_trim_applied = _maybe_trim_metacog_prompt_for_worker_ctx(
                    phase="draft",
                    prompt=prompt,
                    ctx=ctx,
                    template_str=step.prompt_template,
                    correlation_id=correlation_id,
                )
            trim_applied = draft_trim_applied
            if trim_applied:
                ctx["metacog_ctx_trim_applied"] = trim_applied
                metacog_section_sizes = _metacog_ctx_section_sizes(ctx, metacog_section_keys)
                metacog_prompt_chars = len(prompt or "")
                _log_metacog_publish_prompt_diagnostics(
                    service=service,
                    phase=f"{metacog_phase}_post_trim",
                    correlation_id=correlation_id,
                    prompt=prompt,
                    ctx=ctx,
                    section_keys=metacog_section_keys,
                )
            ctx["metacog_draft_prompt_chars"] = metacog_prompt_chars
            ctx["metacog_draft_section_sizes"] = metacog_section_sizes
        # ----------------------------------------------------------------

        if service == "MetacogDraftService":
            debug_prompt = (prompt[:200] + "...") if len(prompt) > 200 else prompt
            logger.info(f"Rendered Prompt[{service}]: {debug_prompt!r}")
        _log_grounding_snapshot(
            component=f"service:{service}",
            ctx=ctx,
            correlation_id=correlation_id,
            text_source="rendered_prompt",
            payload_text=prompt,
            recall_included=bool(ctx.get("memory_digest")),
        )

        try:
            if service == "MetacogDraftService":
                logs.append("exec -> MetacogDraftService (LLM + Parse)")

                req_model = ctx.get("model") or ctx.get("llm_model") or None
                messages_payload = _metacog_messages(
                    prompt,
                    allowed_keys=_METACOG_DRAFT_ALLOWED_KEYS,
                )
                #messages_payload = _build_hop_messages(prompt=prompt, ctx_messages=ctx.get("messages"))

                _md_step = SimpleNamespace(verb_name="log_orion_metacognition", step_name="metacog_draft")
                _md_lane = resolve_llm_lane_for_step(step=_md_step, ctx=ctx, settings=settings)

                md_options: Dict[str, Any] = {
                    "temperature": 0.8,
                    "max_tokens": 1024,
                    "response_format": {"type": "json_object"},
                    "stream": False,
                    **_md_lane,
                    # This hop is the verb's only model call. Lane metadata must not cover the name.
                    "verb": gateway_call_verb(verb_name=step.verb_name),
                }
                _md_ctx_opts = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
                _md_raw_lease = _md_ctx_opts.get(GPU_LEASE_OPTION)
                if _md_raw_lease is None:
                    _md_raw_lease = ctx.get(GPU_LEASE_OPTION)
                _md_lease = normalize_gpu_lease_ref(_md_raw_lease)
                if _md_lease is not None:
                    md_options[GPU_LEASE_OPTION] = _md_lease
                _md_pool_wait = _gateway_pool_wait_sec(ctx)
                if _md_pool_wait is not None:
                    md_options[GATEWAY_POOL_WAIT_OPTION] = _md_pool_wait
                _md_rpc_timeout = _llm_rpc_timeout_sec(
                    float(effective_timeout),
                    _gateway_read_timeout_sec(ctx, float(effective_timeout)),
                    _md_pool_wait,
                )

                llm_res: Any = None
                if draft_ctx_overflow:
                    logs.append("skip <- MetacogDraftService LLM (prompt_context_overflow)")
                    raw_content = ""
                    parsed: Dict[str, Any] = {}
                    draft_error = "prompt_context_overflow"
                    patch_error = None
                    filtered: Dict[str, Any] = {}
                    stripped: list[str] = []
                    patch_model = MetacogDraftTextPatchV1()
                    finish_reason = None
                elif not metacog_budget_ok:
                    logs.append("skip <- MetacogDraftService LLM (prompt_budget_exceeded)")
                    raw_content = ""
                    parsed: Dict[str, Any] = {}
                    draft_error = "prompt_budget_exceeded"
                    patch_error = None
                    filtered: Dict[str, Any] = {}
                    stripped: list[str] = []
                    patch_model = MetacogDraftTextPatchV1()
                    finish_reason = None
                else:
                    request_object = ChatRequestPayload(
                        model=req_model,
                        profile=ctx.get("profile_name"),
                        messages=messages_payload,
                        raw_user_text=ctx.get("raw_user_text") or _last_user_message(ctx),
                        # metacog_background (2026-09-07, not plain metacog): the daily
                        # metacog/journal draft is background reflection work, not a live
                        # chat turn -- it should yield slot slack to Mind's now-live
                        # metacog traffic instead of competing evenly.
                        route="metacog_background",
                        options=md_options,
                    )

                    llm_res = await llm_client.chat(
                        source=source,
                        req=request_object,
                        correlation_id=correlation_id,
                        reply_to=reply_channel,
                        timeout_sec=_md_rpc_timeout,
                    )

                try:
                    if metacog_budget_ok and not draft_ctx_overflow:
                        raw_content = _extract_llm_text(llm_res)
                        raw_content = _clean_raw_llm_content(raw_content)

                        # 1) Try strict find
                        parsed = find_collapse_entry(raw_content)

                        # 2) Fallback: loose extraction
                        if not parsed:
                            parsed = _loose_json_extract(raw_content)

                        draft_error = None
                        if not parsed:
                            logger.error(f"MetacogDraftService: No JSON found. Raw Content: {raw_content!r}")
                            draft_error = "no_json"
                            parsed = {}

                        filtered, stripped = _sanitize_patch_payload(parsed, model=MetacogDraftTextPatchV1)
                        if stripped:
                            logger.warning("Draft patch stripped keys: %s", stripped)

                        patch_error = None
                        patch_model, invalid_fields = _validate_draft_patch_per_field(filtered)
                        if invalid_fields:
                            logger.warning(
                                "MetacogDraftService dropped wrong-shaped draft fields %s (corr_id=%s)",
                                invalid_fields,
                                correlation_id,
                            )
                            stripped = [*stripped, *(f"{f}:invalid_shape" for f in invalid_fields)]
                        if patch_model is None:
                            patch_error = f"invalid_fields:{','.join(invalid_fields)}"
                            patch_model = MetacogDraftTextPatchV1()
                        if patch_error is None and _is_metacog_draft_example_echo(patch_model):
                            logger.warning(
                                "MetacogDraftService patch rejected: exact echo of prompt example (corr_id=%s)",
                                correlation_id,
                            )
                            patch_error = "example_echo"
                            patch_model = MetacogDraftTextPatchV1()
                        finish_reason = _extract_llm_finish_reason(llm_res)
                    else:
                        finish_reason = None

                    base_entry = _fallback_metacog_draft(ctx).model_dump(mode="json")
                    base_entry = _apply_metacog_system_fields(base_entry, ctx)
                    raw_trigger_null = not isinstance(ctx.get("trigger"), dict)
                    draft_mode = "fallback" if draft_error or patch_error else "llm"
                    fallback_reason = _resolve_metacog_draft_fallback_reason(
                        draft_error=draft_error,
                        patch_error=patch_error,
                        finish_reason=finish_reason,
                        raw_content=raw_content if metacog_budget_ok else "",
                        gateway_error=_gateway_error_name(llm_res),
                    )
                    if draft_mode == "fallback":
                        # The canned template carries this entry. When the model was
                        # never asked (prompt skipped) or the gateway refused, the reply
                        # is degraded -- its speed is not the hop's (rpc_degraded.py).
                        # A model that ran and produced unusable output took its real
                        # time: that reply stays timed.
                        refused = gateway_refusal(llm_res) if llm_res is not None else None
                        skipped = draft_error in ("prompt_context_overflow", "prompt_budget_exceeded")
                        if refused or skipped:
                            note_degraded(f"metacog_draft_fallback:{refused or draft_error}")
                    _set_metacog_draft_telemetry(
                        base_entry,
                        mode=draft_mode,
                        rejected_keys=stripped,
                        error=draft_error or patch_error,
                        raw_trigger_null=raw_trigger_null,
                        fallback_reason=fallback_reason,
                        prompt_chars=metacog_prompt_chars,
                        prompt_limit_chars=metacog_prompt_limit,
                        section_sizes=metacog_section_sizes,
                        ctx_trim_applied=(
                            ctx.get("metacog_ctx_trim_applied")
                            if isinstance(ctx.get("metacog_ctx_trim_applied"), list)
                            else None
                        ),
                        biometrics_cue_chars=len(str(ctx.get("metacog_biometrics_cue") or "")),
                    )
                    if ctx.get("turn_effect"):
                        turn_summary = summarize_turn_effect(ctx["turn_effect"])
                        state_snapshot = base_entry.get("state_snapshot")
                        if not isinstance(state_snapshot, dict):
                            state_snapshot = {}
                        telemetry = _merge_telemetry_system_owned(
                            state_snapshot.get("telemetry"), None
                        )
                        telemetry["turn_effect"] = ctx["turn_effect"]
                        telemetry["turn_effect_summary"] = turn_summary
                        if ctx.get("turn_effect_evidence"):
                            telemetry["turn_effect_evidence"] = ctx["turn_effect_evidence"]
                        state_snapshot["telemetry"] = telemetry
                        base_entry["state_snapshot"] = state_snapshot
                    policy = ctx.get("turn_effect_policy")
                    if policy:
                        state_snapshot = base_entry.get("state_snapshot")
                        if not isinstance(state_snapshot, dict):
                            state_snapshot = {}
                        telemetry = _merge_telemetry_system_owned(
                            state_snapshot.get("telemetry"), None
                        )
                        telemetry["recommended_actions"] = (
                            policy.get("actions") if isinstance(policy, dict) else []
                        )
                        telemetry["recommended_actions_policy"] = policy
                        state_snapshot["telemetry"] = telemetry
                        base_entry["state_snapshot"] = state_snapshot
                    explanations = ctx.get("turn_effect_explanations")
                    if explanations:
                        state_snapshot = base_entry.get("state_snapshot")
                        if not isinstance(state_snapshot, dict):
                            state_snapshot = {}
                        telemetry = _merge_telemetry_system_owned(
                            state_snapshot.get("telemetry"), None
                        )
                        telemetry["alert_explanations"] = explanations
                        telemetry["alert_explanations_summary"] = (
                            explanations.get("summary") if isinstance(explanations, dict) else None
                        )
                        state_snapshot["telemetry"] = telemetry
                        base_entry["state_snapshot"] = state_snapshot

                    _apply_draft_patch(base_entry, patch_model)
                    _postprocess_metacog_draft_summary(base_entry, draft_mode=draft_mode)
                    entry = normalize_collapse_entry(base_entry)

                    # At this point, 'entry' is guaranteed to be a CollapseMirrorEntryV2 object
                    entry_dict = entry.model_dump(mode="json")

                    entry_dict["observer"] = entry_dict.get("observer") or "orion"
                    entry_dict.setdefault("source_service", "metacog")
                    if ctx.get("turn_effect"):
                        turn_summary = summarize_turn_effect(ctx["turn_effect"])
                        state_snapshot = entry_dict.get("state_snapshot")
                        if not isinstance(state_snapshot, dict):
                            state_snapshot = {}
                        telemetry = _merge_telemetry_system_owned(
                            state_snapshot.get("telemetry"), None
                        )
                        telemetry["turn_effect"] = ctx["turn_effect"]
                        telemetry["turn_effect_summary"] = turn_summary
                        if ctx.get("turn_effect_evidence"):
                            telemetry["turn_effect_evidence"] = ctx["turn_effect_evidence"]
                        state_snapshot["telemetry"] = telemetry
                        entry_dict["state_snapshot"] = state_snapshot
                    policy = ctx.get("turn_effect_policy")
                    if policy:
                        state_snapshot = entry_dict.get("state_snapshot")
                        if not isinstance(state_snapshot, dict):
                            state_snapshot = {}
                        telemetry = _merge_telemetry_system_owned(
                            state_snapshot.get("telemetry"), None
                        )
                        telemetry["recommended_actions"] = policy.get("actions") if isinstance(policy, dict) else []
                        telemetry["recommended_actions_policy"] = policy
                        state_snapshot["telemetry"] = telemetry
                        entry_dict["state_snapshot"] = state_snapshot
                    explanations = ctx.get("turn_effect_explanations")
                    if explanations:
                        state_snapshot = entry_dict.get("state_snapshot")
                        if not isinstance(state_snapshot, dict):
                            state_snapshot = {}
                        telemetry = _merge_telemetry_system_owned(
                            state_snapshot.get("telemetry"), None
                        )
                        telemetry["alert_explanations"] = explanations
                        telemetry["alert_explanations_summary"] = (
                            explanations.get("summary") if isinstance(explanations, dict) else None
                        )
                        state_snapshot["telemetry"] = telemetry
                        entry_dict["state_snapshot"] = state_snapshot
                    system_alert_tags = ctx.get("system_alert_tags") or []
                    if system_alert_tags:
                        entry_dict["tags"] = _merge_system_tags(entry_dict.get("tags"), system_alert_tags)
                    entry_dict = _apply_metacog_system_fields(entry_dict, ctx)

                    # Update Context
                    ctx["collapse_entry"] = entry_dict
                    ctx["collapse_json"] = json.dumps(entry_dict, ensure_ascii=False)

                    merged_result[service] = {
                        "ok": True,
                        "event_id": entry.event_id,
                        "fallback_reason": fallback_reason,
                        "prompt_chars": metacog_prompt_chars,
                        "section_sizes": metacog_section_sizes,
                    }
                    logs.append("ok <- MetacogDraftService")

                except Exception as e:
                    logger.error(f"MetacogDraftService FAILED: {e}")
                    logs.append(f"error <- MetacogDraftService parsing: {e}")
                    merged_result[service] = {
                        "ok": False,
                        "error": str(e),
                        "fallback_reason": "llm_exception",
                    }
                    # Not marked degraded: an exception here is a parsing/LLM failure
                    # after real work, not a declined call (the plan step fails).
                    by_service = ctx.get("prior_step_results_by_service")
                    if not isinstance(by_service, dict):
                        by_service = {}
                        ctx["prior_step_results_by_service"] = by_service
                    by_service[service] = merged_result[service]
                    step_failed = True
                    step_error = f"{service}: {e}"
                    break

                continue

            if service == "MetacogPublishService":
                logs.append("exec -> MetacogPublishService")

                # `entry` here is the CollapseMirrorEntryV2-shaped scratch object built by
                # Draft alone -- Enrich (a full second LLM call) was removed 2026-07-28:
                # zero of its 7 output fields ever survived into the published MetacogEntryV1
                # below, so ctx["final_entry"] can no longer be set by anything.
                final_data = ctx.get("collapse_entry")
                if not final_data:
                    logs.append("skip <- MetacogPublishService (no entry)")
                    merged_result[service] = {"ok": False, "reason": "no_entry"}
                    continue

                # Firebreak: Skip baseline fallback publish to avoid pollution
                trigger_kind = _metacog_trigger_kind(ctx)
                state_snapshot = final_data.get("state_snapshot") if isinstance(final_data, dict) else {}
                telemetry = state_snapshot.get("telemetry") if isinstance(state_snapshot, dict) else {}
                draft_mode = telemetry.get("metacog_draft_mode")

                if trigger_kind == "baseline" and draft_mode == "fallback":
                    fallback_reason = (
                        telemetry.get("metacog_draft_fallback_reason")
                        or telemetry.get("metacog_draft_error")
                        or "fallback"
                    )
                    prompt_chars = (
                        telemetry.get("metacog_prompt_chars")
                        or ctx.get("metacog_draft_prompt_chars")
                    )
                    section_sizes = (
                        telemetry.get("metacog_prompt_section_sizes")
                        or ctx.get("metacog_draft_section_sizes")
                    )
                    if not isinstance(section_sizes, dict):
                        section_sizes = {}
                    logs.append(
                        "skip <- MetacogPublishService "
                        f"(firebreak: baseline fallback reason={fallback_reason} prompt_chars={prompt_chars})"
                    )
                    merged_result[service] = {
                        "ok": True,
                        "skipped": True,
                        "reason": "firebreak_baseline_fallback",
                        "trigger_kind": trigger_kind,
                        "draft_mode": draft_mode,
                        "fallback_reason": fallback_reason,
                        "prompt_chars": prompt_chars,
                        "section_sizes": section_sizes,
                        "largest_sections": _metacog_largest_sections(section_sizes),
                    }
                    await _publish_metacog_firebreak_diagnostic(
                        bus,
                        source=source,
                        correlation_id=correlation_id,
                        trigger_kind=trigger_kind,
                        draft_mode=str(draft_mode),
                        fallback_reason=str(fallback_reason),
                        prompt_chars=int(prompt_chars) if prompt_chars is not None else None,
                        section_sizes=section_sizes,
                    )
                    continue

                try:
                    reasoning_content, inline_think_content, thinking_source = _extract_reasoning_fields_from_ctx(ctx)
                    thought_candidate = None
                    thought_source = "none"
                    if thinking_source == "provider_reasoning" and isinstance(reasoning_content, str) and reasoning_content.strip():
                        thought_candidate = reasoning_content.strip()
                        thought_source = "reasoning_content.provider_reasoning"
                    elif thinking_source.startswith("inline_think") and isinstance(inline_think_content, str) and inline_think_content.strip():
                        thought_candidate = inline_think_content.strip()
                        thought_source = f"inline_think_content.{thinking_source}"

                    logger.info(
                        "metacog_publish_reasoning_payload corr_id=%s reasoning_content_len=%s inline_think_content_len=%s thinking_source=%s selected_thought_len=%s selected_thought_source=%s",
                        correlation_id,
                        len(reasoning_content) if isinstance(reasoning_content, str) else 0,
                        len(inline_think_content) if isinstance(inline_think_content, str) else 0,
                        thinking_source,
                        len(thought_candidate) if isinstance(thought_candidate, str) else 0,
                        thought_source,
                    )

                    # `entry` here is the CollapseMirrorEntryV2-shaped scratch object built by
                    # Draft/Enrich -- kept only as internal plumbing for the authored
                    # summary/mantra/what_changed narrative loop (the "ritual half"). It is
                    # never published; MetacogEntryV1 below is the real, published artifact.
                    entry = normalize_collapse_entry(final_data)
                    metacog_entry_id = _ensure_metacog_entry_id(ctx)
                    trig = ctx.get("trigger") if isinstance(ctx.get("trigger"), dict) else {}

                    repair_pressure_summary = (
                        ctx.get("metadata", {}).get("substrate_effect_summary")
                        if isinstance(ctx.get("metadata"), dict)
                        else None
                    )
                    repair_pressure = None
                    if isinstance(repair_pressure_summary, dict) and repair_pressure_summary.get("level") is not None:
                        repair_pressure = MetacogRepairPressure(
                            level=float(repair_pressure_summary.get("level") or 0.0),
                            level_label=str(repair_pressure_summary.get("level_label") or "unknown"),
                            confidence=float(repair_pressure_summary.get("confidence") or 0.0),
                            evidence=[
                                MetacogRepairEvidence(
                                    evidence_kind=str(e.get("evidence_kind")),
                                    score=float(e.get("score") or 0.0),
                                    confidence=float(e.get("confidence") or 0.0),
                                )
                                for e in (repair_pressure_summary.get("evidence") or [])
                                if isinstance(e, dict) and e.get("evidence_kind") is not None
                            ],
                            behavior_applied=repair_pressure_summary.get("behavior_applied"),
                        )

                    trigger_kind_value = _metacog_trigger_kind(ctx)
                    # Spec 2026-09-24 section B: severity, causal_density,
                    # what_changed and touches come from the trigger's OWN
                    # upstream evidence -- a pure function, never the writing
                    # LLM or this pipeline's step log.
                    evidence_mapping: EvidenceMapping = map_metacog_trigger(
                        trigger_kind_value, trig.get("reason"), trig.get("upstream")
                    )
                    trigger_upstream = trig.get("upstream") if isinstance(trig.get("upstream"), dict) else {}
                    # llm_uncertainty is only real evidence when the event IS
                    # about LLM surface instability; the writer's own logprob
                    # probe that used to fill it was removed.
                    event_llm_uncertainty = (
                        trigger_upstream.get("llm_uncertainty")
                        if trigger_kind_value == "llm_surface_instability"
                        and isinstance(trigger_upstream.get("llm_uncertainty"), dict)
                        else None
                    )

                    state = MetacogRealState(
                        biometrics=ctx.get("biometrics") if isinstance(ctx.get("biometrics"), dict) else None,
                        turn_effect=ctx.get("turn_effect") if isinstance(ctx.get("turn_effect"), dict) else None,
                        turn_effect_evidence=(
                            ctx.get("turn_effect_evidence") if isinstance(ctx.get("turn_effect_evidence"), dict) else None
                        ),
                        substrate_eventfulness_score=ctx.get("substrate_eventfulness_score"),
                        substrate_eventfulness_reasons=(
                            list(ctx["substrate_eventfulness_reasons"])
                            if isinstance(ctx.get("substrate_eventfulness_reasons"), list)
                            else None
                        ),
                        llm_uncertainty=event_llm_uncertainty,
                        reasoning_excerpt=_metacog_reasoning_excerpt(reasoning_content),
                        repair_pressure=repair_pressure,
                    )

                    causal_density = compute_causal_density(evidence_mapping)
                    is_causally_dense = causal_density.score >= IS_CAUSALLY_DENSE_THRESHOLD

                    # The pipeline's own ordered step log ("exec -> X",
                    # "ok <- X", ...) describes how this row was made, not
                    # what happened -- it lives in provenance now, not in
                    # what_changed.evidence.
                    touches = list(evidence_mapping.touches)
                    provenance = compute_provenance(
                        trigger_kind=trigger_kind_value,
                        touches=touches,
                        pipeline_steps=[str(line) for line in logs],
                    )

                    # LLM authors summary/mantra/tags only. If the draft fell
                    # back, the summary is the deterministic evidence line,
                    # not the scratch "Fallback mirror draft ..." text.
                    summary_text = entry.summary
                    if draft_mode == "fallback" or not str(summary_text or "").strip():
                        summary_text = evidence_mapping.summary_fallback

                    metacog_entry = MetacogEntryV1(
                        event_id=f"metacog_{metacog_entry_id}",
                        environment=entry.environment,
                        trigger_kind=trigger_kind_value,
                        trigger_reason=str(trig.get("reason") or "unknown"),
                        summary=summary_text,
                        mantra=entry.mantra,
                        what_changed=MetacogWhatChanged(
                            summary=evidence_mapping.summary_fallback,
                            evidence=list(evidence_mapping.evidence),
                        ),
                        state=state,
                        severity=evidence_mapping.severity,
                        touches=touches,
                        causal_density=causal_density,
                        is_causally_dense=is_causally_dense,
                        snapshot_kind="confirmed_dense" if is_causally_dense else "baseline",
                        provenance=provenance,
                        tags=_merge_system_tags(list(entry.tags or []), [METACOG_DEFINITION_TAG]),
                        source_service=entry.source_service or "metacog",
                        source_node=entry.source_node,
                    )

                    event_id = str(uuid4())
                    trace_meta = _trace_meta_from_ctx(
                        ctx,
                        event_id=event_id,
                        parent_event_id=ctx.get("parent_event_id"),
                        source=source,
                    )

                    env = BaseEnvelope(
                        kind="metacog.entry.v1",
                        source=source,
                        correlation_id=correlation_id,
                        trace=trace_meta,
                        payload=metacog_entry.model_dump(mode="json"),
                    )

                    await bus.publish(settings.channel_metacog_sql_write, env)
                    logger.info(
                        f"MetacogPublishService published channel={settings.channel_metacog_sql_write} "
                        f"trace_id={trace_meta.get('trace_id')} event_id={event_id}"
                    )
                    merged_result[service] = {
                        "ok": True,
                        "published": True,
                        "channel": settings.channel_metacog_sql_write,
                        "event_id": metacog_entry.event_id,
                    }
                    logs.append("ok <- MetacogPublishService (SQL)")

                except Exception as e:
                    logger.error(f"MetacogPublishService FAILED: {e}")
                    logs.append(f"error <- MetacogPublishService: {e}")
                    merged_result[service] = {"ok": False, "error": str(e)}
                    by_service = ctx.get("prior_step_results_by_service")
                    if not isinstance(by_service, dict):
                        by_service = {}
                        ctx["prior_step_results_by_service"] = by_service
                    by_service[service] = merged_result[service]
                    step_failed = True
                    step_error = f"{service}: {e}"
                    break

                continue

            if service == "MetacogContextService":
                logs.append("exec -> MetacogContextService")
                # Fast single-pass chat verbs: keep metacog hydration from dominating wall time (pad/state RPCs).
                _metacog_rpc_timeout = 6.0 if str(step.verb_name or "") in FAST_SINGLE_PASS_CHAT_VERBS else 20.0

                trigger_data = ctx.get("trigger") or ctx.get("args", {}).get("trigger", {})

                try:
                    trigger = MetacogTriggerV1.model_validate(trigger_data)
                except Exception:
                    trigger = MetacogTriggerV1(trigger_kind="unknown", reason="deserialization_failed")

                spark_line = "unknown"
                trace_summary = "unknown"
                turn_effect = None

                # Spark (State Service)
                state_reply_channel = f"{settings.channel_state_reply_prefix}:{uuid4()}"
                state_req = StateGetLatestRequest(scope="global")
                state_env = BaseEnvelope(
                    kind="state.get_latest.v1",
                    source=source,
                    correlation_id=correlation_id,
                    reply_to=state_reply_channel,
                    payload=state_req.model_dump(mode="json"),
                )
                biometrics_context = _default_biometrics_context(
                    status="NO_SIGNAL",
                    reason="no_state_reply",
                )
                try:
                    state_msg = await bus.rpc_request(
                        settings.channel_state_request,
                        state_env,
                        reply_channel=state_reply_channel,
                        timeout_sec=_metacog_rpc_timeout,
                    )
                    state_dec = bus.codec.decode(state_msg.get("data"))
                    if state_dec.ok:
                        state_res = StateLatestReply.model_validate(state_dec.envelope.payload)
                        if state_res.biometrics:
                            if hasattr(state_res.biometrics, "model_dump"):
                                raw_biometrics = state_res.biometrics.model_dump(mode="json")
                            elif isinstance(state_res.biometrics, dict):
                                raw_biometrics = state_res.biometrics
                            else:
                                raw_biometrics = {}
                            biometrics_context = _default_biometrics_context(
                                status="OK",
                                reason="state_service",
                            )
                            if isinstance(raw_biometrics, dict):
                                biometrics_context["summary"] = raw_biometrics.get("summary")
                                biometrics_context["induction"] = raw_biometrics.get("induction")
                                if raw_biometrics.get("constraint"):
                                    biometrics_context["constraint"] = raw_biometrics.get("constraint")
                                if raw_biometrics.get("freshness_s") is not None:
                                    biometrics_context["freshness_s"] = raw_biometrics.get("freshness_s")
                                if raw_biometrics.get("as_of") is not None:
                                    biometrics_context["as_of"] = raw_biometrics.get("as_of")
                                if raw_biometrics.get("status"):
                                    biometrics_context["status"] = raw_biometrics.get("status")
                                if raw_biometrics.get("reason"):
                                    biometrics_context["reason"] = raw_biometrics.get("reason")
                                nodes = raw_biometrics.get("nodes")
                                if isinstance(nodes, dict):
                                    biometrics_context["nodes"] = nodes
                                cluster_raw = raw_biometrics.get("cluster")
                                if isinstance(cluster_raw, dict):
                                    biometrics_context["cluster"] = cluster_raw
                                elif state_res.biometrics and state_res.biometrics.cluster:
                                    biometrics_context["cluster"] = state_res.biometrics.cluster.model_dump(mode="json")
                                cluster_obj = biometrics_context.get("cluster")
                                if isinstance(cluster_obj, dict) and cluster_obj.get("constraint"):
                                    biometrics_context["constraint"] = cluster_obj.get("constraint")
                            if state_res.biometrics and state_res.biometrics.age_ms is not None:
                                biometrics_context["age_ms"] = state_res.biometrics.age_ms
                            if state_res.age_ms is not None and biometrics_context.get("age_ms") is None:
                                biometrics_context["age_ms"] = state_res.age_ms
                            if biometrics_context.get("freshness_s") is None:
                                derived_freshness = _metacog_cue_freshness_s(biometrics_context)
                                if derived_freshness is not None:
                                    biometrics_context["freshness_s"] = derived_freshness
                        ctx["biometrics"] = biometrics_context
                        ctx["biometrics_json"] = json.dumps(biometrics_context, indent=2)
                        if state_res.ok and state_res.snapshot:
                            snap_obj = state_res.snapshot

                            spark_snap: SparkStateSnapshotV1 | None = None
                            try:
                                if isinstance(snap_obj, SparkStateSnapshotV1):
                                    spark_snap = snap_obj
                                elif isinstance(snap_obj, dict):
                                    spark_snap = SparkStateSnapshotV1.model_validate(snap_obj)
                                elif hasattr(snap_obj, "model_dump"):
                                    spark_snap = SparkStateSnapshotV1.model_validate(snap_obj.model_dump(mode="json"))
                            except Exception as exc:
                                spark_snap = None
                                spark_line = f"snapshot_unparseable: {exc}"

                            if spark_snap:
                                # Provide prompt-ready vars
                                ctx["spark_state_json"] = spark_snap.model_dump_json()

                                metadata = spark_snap.metadata if isinstance(spark_snap.metadata, dict) else {}
                                turn_effect = metadata.get("turn_effect") if isinstance(metadata, dict) else None
                                ctx["turn_effect"] = turn_effect
                                ctx["turn_effect_json"] = json.dumps(turn_effect, indent=2) if turn_effect else "null"
                                evidence = metadata.get("turn_effect_evidence") if isinstance(metadata, dict) else None
                                ctx["turn_effect_evidence"] = evidence if isinstance(evidence, dict) else None
                                ctx["turn_effect_evidence_json"] = (
                                    json.dumps(ctx["turn_effect_evidence"], indent=2)
                                    if ctx.get("turn_effect_evidence")
                                    else "null"
                                )

                                spark_line = f"snapshot available (seq={spark_snap.seq}, ts={spark_snap.snapshot_ts})"
                        else:
                            spark_line = f"stale/missing (status={state_res.status})"
                except Exception as e:
                    logger.warning("MetacogContextService state RPC failed: %s", e)
                    spark_line = f"error: {e}"
                    biometrics_context = _default_biometrics_context(
                        status="NO_SIGNAL",
                        reason=f"state_rpc_error:{e}",
                    )
                    ctx["biometrics"] = biometrics_context
                    ctx["biometrics_json"] = json.dumps(biometrics_context, indent=2)
                if "biometrics" not in ctx:
                    ctx["biometrics"] = biometrics_context
                    ctx["biometrics_json"] = json.dumps(biometrics_context, indent=2)
                if "turn_effect" not in ctx:
                    ctx["turn_effect"] = turn_effect
                    ctx["turn_effect_json"] = json.dumps(turn_effect, indent=2) if turn_effect else "null"
                if "turn_effect_evidence" not in ctx:
                    ctx["turn_effect_evidence"] = None
                    ctx["turn_effect_evidence_json"] = "null"

                # Recent Traces
                recent_traces = [
                    t for t in get_trace_cache().get_recent(5) if (t.mode or "").lower() != "heartbeat"
                ]
                if recent_traces:
                    trace_summary = "\n".join(
                        [f"- [{t.mode}] {t.verb}: {(t.final_text or '')[:100]}..." for t in recent_traces]
                    )
                else:
                    trace_summary = "None available."

                recent_alerts = get_core_event_cache().get_recent_turn_effect_alerts(5)
                system_alert_tags = _alert_tags_from_recent_alerts(recent_alerts)
                policy = recommend_actions_from_alerts(recent_alerts)
                explanations = explain_alerts(recent_alerts)
                ctx["recent_turn_effect_alerts_json"] = (
                    json.dumps(recent_alerts, indent=2) if recent_alerts else "[]"
                )
                ctx["system_alert_tags"] = system_alert_tags
                ctx["turn_effect_policy"] = policy
                ctx["turn_effect_policy_json"] = json.dumps(policy, indent=2)
                ctx["turn_effect_explanations"] = explanations
                ctx["turn_effect_explanations_json"] = json.dumps(explanations, indent=2)
                alerts_line = format_recent_turn_effect_alerts(recent_alerts)
                actions_line = (
                    f"Suggested Actions: {summarize_recommended_actions(policy)}\n"
                    if policy.get("actions")
                    else ""
                )
                explanations_line = (
                    f"{summarize_explanations(explanations)}\n"
                    if explanations.get("by_rule")
                    else ""
                )

                biometrics_context = ctx.get("biometrics") or {}
                summary = biometrics_context.get("summary") or {}
                composites = summary.get("composites") or {}
                pressures = summary.get("pressures") or {}
                strain = composites.get("strain")
                biometrics_line = f"status={biometrics_context.get('status','missing')}"
                if strain is not None:
                    biometrics_line += f", strain={float(strain):.2f}"
                if pressures:
                    cpu_p = pressures.get("cpu")
                    gpu_p = pressures.get("gpu_util")
                    if cpu_p is not None:
                        biometrics_line += f", cpu={float(cpu_p):.2f}"
                    if gpu_p is not None:
                        biometrics_line += f", gpu={float(gpu_p):.2f}"

                turn_effect_line = (
                    f"Last Turn Effect: {summarize_turn_effect(turn_effect)}\n" if turn_effect else ""
                )
                summary_text = (
                    f"Trigger: {trigger.trigger_kind} ({trigger.reason})\n"
                    f"Spark: {spark_line}\n"
                    f"{turn_effect_line}"
                    f"{alerts_line}\n"
                    f"{actions_line}"
                    f"{explanations_line}"
                    f"Biometrics: {biometrics_line}\n"
                    f"Recent Traces:\n{trace_summary}\n"
                )

                ctx["trigger"] = trigger.model_dump(mode="json")
                ctx["trigger_kind"] = trigger.trigger_kind
                # trigger.upstream carries the real per-trigger-kind evidence (e.g.
                # chat_turn's fired_conditions/alignment_notes/surprise_level,
                # telemetry_anomaly's recon_loss/top_channels, relational's
                # evidence/behavior_applied) -- previously built into every gate but
                # never rendered into either prompt, only trigger.reason's compact
                # string reached the LLM. See docs/superpowers/design/
                # 2026-07-18-collapse-mirror-metacog-redesign.md's chat_turn spec,
                # question 5.
                ctx["trigger_upstream_json"] = json.dumps(trigger.upstream or {}, indent=2, default=str)
                ctx["metacog_event_evidence"] = _metacog_event_evidence_cue(
                    map_metacog_trigger(trigger.trigger_kind, trigger.reason, trigger.upstream)
                )
                ctx["context_summary"] = summary_text
                # ROADMAP A5. Fetched here rather than inside the cue builder so that builder
                # stays a pure function of ctx and can be tested without a live gateway.
                # TTL-cached and fail-quiet: on any failure this is None and the cue omits the
                # key entirely, because "could not read" must never render as "nothing waited".
                ctx["admission"] = admission_cue_for_settings(settings)
                ctx["metacog_biometrics_cue"] = _metacog_biometrics_cue(ctx)
                from app.substrate_felt_state_reader import hydrate_felt_state_ctx
                from orion.substrate.metacog_trigger_signals import (
                    build_metacog_substrate_cue,
                    compute_substrate_eventfulness,
                )

                hydrate_felt_state_ctx(ctx)
                ev = compute_substrate_eventfulness(
                    execution_trajectory=ctx.get("execution_trajectory_projection"),
                )
                ctx["metacog_substrate_cue"] = build_metacog_substrate_cue(ctx, eventfulness=ev)
                ctx["substrate_eventfulness_score"] = ev.score
                ctx["substrate_eventfulness_reasons"] = list(ev.reasons)
                if "biometrics_json" not in ctx:
                    ctx["biometrics_json"] = json.dumps(ctx.get("biometrics") or {}, indent=2)

                # Recent trend signals (Tier 1 patch, docs/superpowers/specs/
                # 2026-07-28-metacog-turn-scoped-trend-reducer-design.md's
                # "2026-07-29/30 update"). Reads the *latest* value from two
                # already-computed, already-persisted signal sources -- no
                # window/trend computation happens here, no new reducer/poll
                # loop, additive-only evidence cue. Bounded + fail-open: never
                # raises, never blocks this step past its own short timeout.
                from app.metacog_trend_reader import fetch_recent_trend_signals

                recent_trend_signals = await fetch_recent_trend_signals(correlation_id)
                ctx["recent_trend_signals"] = recent_trend_signals or {}
                ctx["recent_trend_signals_json"] = (
                    json.dumps(recent_trend_signals, indent=2, default=str)
                    if recent_trend_signals
                    else "{}"
                )

                # Recent attention cue: Oríon's own ambient sense of its last
                # few moments of attention, read from substrate_attention_schema
                # (five producers: cortex_turn, curiosity, reverie,
                # substrate_attention, durable_run). Rendered into
                # chat_stance_brief.j2's `recent_attention` SOURCES entry.
                # Bounded + fail-open, same posture as recent_trend_signals above.
                from app.recent_attention_reader import fetch_recent_attention_cue

                recent_attention = await fetch_recent_attention_cue(correlation_id)
                ctx["recent_attention"] = recent_attention or {}

                merged_result[service] = {"ok": True, "summary_len": len(summary_text)}
                logs.append("ok <- MetacogContextService")
                continue

            if service == "RecallService":
                recall_cfg = ctx.get("recall") or {}
                resolved_profile, profile_source = resolve_profile(
                    recall_cfg,
                    verb_profile=ctx.get("plan_recall_profile"),
                    step=step,
                    is_recall_step=True,
                    runtime_mode=ctx.get("mode"),
                )
                plan_verb = ctx.get("verb") or step.verb_name
                resolved_profile, profile_source = apply_fast_chat_recall_profile_clamp(
                    plan_verb_name=str(plan_verb) if plan_verb is not None else None,
                    recall_cfg=recall_cfg,
                    profile=resolved_profile,
                    profile_source=profile_source,
                    chat_quick_recall_profile=settings.chat_quick_recall_profile,
                    chat_kids_story_recall_profile=settings.chat_kids_story_recall_profile,
                )
                resolved_profile, profile_source = apply_hub_chat_lane_recall_clamp(
                    recall_cfg=recall_cfg,
                    profile=resolved_profile,
                    profile_source=profile_source,
                    hub_chat_lane=hub_chat_lane_from_ctx(ctx),
                )
                logs.append(
                    f"rpc -> RecallService (reply={reply_channel}, profile={resolved_profile}, source={profile_source})"
                )
                recall_step, recall_debug, memory_digest = await run_recall_step(
                    bus,
                    source=source,
                    ctx=ctx,
                    correlation_id=correlation_id,
                    recall_cfg=recall_cfg,
                    recall_profile=resolved_profile,
                    step_name=step.step_name,
                    step_order=step.order,
                    diagnostic=diagnostic,
                    rpc_timeout_sec=None,
                )
                merged_result["RecallService"] = recall_debug
                logs.extend(recall_step.logs)
                _record_scoped_step(recall_step.status, recall_step.error)
                return recall_step

            if service == "LLMGatewayService":
                req_model = ctx.get("model") or ctx.get("llm_model") or None
                memory_digest = memory_digest_for_prompt(ctx)
                prompt = _append_memory_digest(prompt, memory_digest)
                effective_max_tokens, max_tokens_source, requested_max_tokens = _resolve_llm_max_tokens(ctx=ctx, step=step)
                if diagnostic:
                    logger.info(
                        "memory_digest_present=%s memory_digest_chars=%s",
                        bool(memory_digest),
                        len(memory_digest),
                    )
                require_caller_messages_verbatim(step.verb_name, ctx)
                require_metadata_prompt(step.verb_name, prompt)
                if _caller_messages_verbatim(ctx):
                    messages_payload = _verbatim_caller_messages(ctx.get("messages"))
                else:
                    messages_payload = _build_hop_messages(
                        prompt=prompt, ctx_messages=ctx.get("messages"), json_output=_wants_json_output(ctx),
                    )
                memory_has_marker = bool(memory_digest) and memory_digest in prompt
                raw_query = (ctx.get("raw_user_text") or _last_user_message(ctx) or "").strip()
                query_terms = []
                if raw_query:
                    stopwords = {
                        "the",
                        "and",
                        "or",
                        "for",
                        "with",
                        "from",
                        "that",
                        "this",
                        "have",
                        "has",
                        "what",
                        "when",
                        "where",
                        "which",
                        "there",
                        "your",
                        "you",
                        "yourself",
                        "about",
                        "into",
                        "were",
                        "was",
                        "are",
                        "but",
                        "been",
                        "their",
                        "they",
                    }
                    raw_tokens = [
                        "".join(ch for ch in token if ch.isalnum()).lower()
                        for token in raw_query.split()
                    ]
                    query_terms = [
                        token
                        for token in raw_tokens
                        if len(token) >= 4 and token and token not in stopwords
                    ][:8]
                memory_contains_query_term = any(
                    term in memory_digest.lower() for term in query_terms
                )
                logger.info(
                    "llm_request_preflight corr_id=%s outgoing_msgs_count=%s has_memory_digest=%s memory_digest_len_chars=%s memory_digest_has_marker_in_prompt=%s memory_contains_any_query_term=%s query_terms_checked=%s",
                    correlation_id,
                    len(messages_payload or []),
                    bool(memory_digest),
                    len(memory_digest),
                    memory_has_marker,
                    memory_contains_query_term,
                    len(query_terms),
                )
                roles = []
                sizes = []
                for msg in messages_payload or []:
                    if isinstance(msg, dict):
                        roles.append(msg.get("role"))
                        sizes.append(len(str(msg.get("content") or "")))
                logger.info(
                    "llm_request_message_shapes corr_id=%s roles=%s content_lens=%s",
                    correlation_id,
                    roles,
                    sizes,
                )

                # Keep lane selection explicit by internal flow, with optional caller override.
                # Accepted override values: see `orion.llm.routes.ACCEPTED_LLM_ROUTES`.
                # quick_background: same upstream/model as quick, gated by the gateway's
                # background-priority admission (services/orion-llm-gateway/app/
                # priority_admission.py) so a caller opting into it never makes other
                # quick consumers wait behind it -- see that service's README.
                llm_route_override, llm_route_override_attempted = _resolve_llm_route_override(ctx)
                if llm_route_override is not None:
                    llm_route = llm_route_override
                else:
                    llm_route = _default_llm_route_for_step(
                        verb_name=step.verb_name, step_name=step.step_name, mode=ctx.get("mode")
                    )
                lane_opts = resolve_llm_lane_for_step(step=step, ctx=ctx, settings=settings)

                # ROADMAP A3: Orion's own thinking yields the lane to Juniper's.
                #
                # Until this, a metacog tick, a reverie or a dream competed for atlas's 4 `quick`
                # slots on exactly equal terms with an interactive chat turn. Measured over
                # 27.74 h (A2): that lane is completely full 4.01% of the time and blocks 174x
                # more than Poisson arrivals would, because work arrives in batches. So the
                # contention is real and Orion is a large part of it.
                #
                # `quick_background` is the SAME upstream and model as `quick`. The only
                # difference is the gateway's admission gate (orion-llm-gateway/app/
                # priority_admission.py), which holds `reserved_free_slots` free for foreground
                # callers -- so a background request waits instead of making Juniper wait.
                #
                # WHY THIS REUSES `lane_opts["priority"]` RATHER THAN ASKING "IS THIS
                # AUTONOMOUS": the classification already exists. `resolve_llm_lane_for_step`
                # sorts every step into chat (priority high), spark (low), background (low) or
                # agent (normal). `low` is precisely Orion-initiated work -- introspect_spark
                # plus _BACKGROUND_VERBS (dream_cycle, dream_synthesis,
                # log_orion_metacognition). Inventing a parallel
                # "is_autonomous" flag would be a second answer to a question already answered,
                # and the two would drift.
                #
                # DELIBERATELY NARROW. Only `quick` is redirected:
                #   - an explicit caller override always wins, so nothing that asked for a lane
                #     is second-guessed;
                #   - `chat` is Juniper's conversation and is never demoted;
                #   - `metacog` is untouched because A2 measured that lane at 0.00% all-busy
                #     over 27.74 h -- it never fills, so moving it would be ceremony.
                #
                # KILL GATE (roadmap): if interactive latency regresses, set
                # EXEC_AUTONOMOUS_BACKGROUND_ROUTING=false. One env key, no redeploy of
                # anything else, and the fallback is exactly the previous behaviour.
                llm_route, autonomous_backgrounded = _apply_autonomous_background_route(
                    route=llm_route,
                    override=llm_route_override,
                    lane_priority=lane_opts.get("priority"),
                    enabled=getattr(settings, "exec_autonomous_background_routing", True),
                )

                logger.info(
                    "llm_route_selected corr_id=%s mode=%s verb=%s step=%s route=%s override=%s "
                    "override_attempted=%s autonomous_backgrounded=%s lane_priority=%s",
                    correlation_id,
                    ctx.get("mode"),
                    step.verb_name,
                    step.step_name,
                    llm_route,
                    llm_route_override,
                    llm_route_override_attempted,
                    autonomous_backgrounded,
                    lane_opts.get("priority"),
                )
                logger.info(
                    "exec_llm_lane_decision corr=%s trace_id=%s execution_lane=%s llm_lane=%s verb=%s step=%s priority=%s allow_chat_fallback=%s",
                    correlation_id,
                    correlation_id,
                    lane_opts.get("execution_lane"),
                    lane_opts.get("llm_lane"),
                    step.verb_name,
                    step.step_name,
                    lane_opts.get("priority"),
                    lane_opts.get("allow_chat_fallback"),
                )

                effective_max_tokens, requested_max_tokens, max_tokens_source = _resolve_llm_chat_max_tokens(step, ctx)
                prompt_token_count = _safe_int(ctx.get("prompt_token_count"))
                logger.info(
                    "llm_chat_budget corr_id=%s mode=%s verb=%s step=%s route=%s requested_max_tokens=%s effective_max_tokens=%s max_tokens_source=%s profile=%s model=%s prompt_token_count=%s prompt_char_count=%s",
                    correlation_id,
                    ctx.get("mode"),
                    step.verb_name,
                    step.step_name,
                    llm_route,
                    requested_max_tokens,
                    effective_max_tokens,
                    max_tokens_source,
                    ctx.get("profile_name"),
                    req_model,
                    prompt_token_count,
                    len(prompt or ""),
                )

                gateway_read_timeout_sec = _gateway_read_timeout_sec(ctx, float(effective_timeout))
                ctx_options = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
                raw_temperature = _verbatim_option(ctx, "temperature")
                raw_return_json = _verbatim_option(ctx, "return_json")
                raw_response_format = _verbatim_option(ctx, "response_format")
                gateway_options: Dict[str, Any] = {
                    "temperature": float(raw_temperature) if raw_temperature is not None else 0.7,
                    "max_tokens": effective_max_tokens,
                    "stream": False,
                    "response_format": raw_response_format if isinstance(raw_response_format, dict) else None,
                    "return_json": bool(raw_return_json) if raw_return_json is not None else None,
                    "gateway_read_timeout_sec": gateway_read_timeout_sec,
                    **lane_opts,
                    "verb": gateway_call_verb(verb_name=step.verb_name),
                }
                # These three omitted temperature on the direct gateway call, so the
                # model host's own default applied. Filling 0.7 would change sampling
                # at deploy, and llm_call_usage has no temperature column to show it.
                if raw_temperature is None and step.verb_name in {
                    "dream_recombine",
                    "memory_concept_relation",
                    "hub_concept_relation_classify",
                }:
                    gateway_options.pop("temperature", None)
                for _fwd_key in _CALLER_GATEWAY_OPTION_KEYS:
                    if _fwd_key in ctx_options and ctx_options[_fwd_key] is not None:
                        gateway_options[_fwd_key] = ctx_options[_fwd_key]
                    elif _fwd_key in ctx and ctx.get(_fwd_key) is not None:
                        gateway_options[_fwd_key] = ctx[_fwd_key]

                gateway_options.update(_no_copy_of_the_words(ctx))
                if GPU_LEASE_OPTION in gateway_options:
                    normalized_lease = normalize_gpu_lease_ref(gateway_options[GPU_LEASE_OPTION])
                    if normalized_lease is not None:
                        gateway_options[GPU_LEASE_OPTION] = normalized_lease
                    else:
                        gateway_options.pop(GPU_LEASE_OPTION, None)
                gateway_pool_wait_sec = _gateway_pool_wait_sec(ctx)
                if gateway_pool_wait_sec is not None:
                    gateway_options[GATEWAY_POOL_WAIT_OPTION] = gateway_pool_wait_sec
                else:
                    gateway_options.pop(GATEWAY_POOL_WAIT_OPTION, None)
                llm_rpc_timeout = _llm_rpc_timeout_sec(
                    float(effective_timeout),
                    float(gateway_read_timeout_sec),
                    gateway_pool_wait_sec,
                )

                if _should_request_chat_reply_logprobs(step, gateway_options):
                    gateway_options["return_logprobs"] = True

                request_object = ChatRequestPayload(
                    model=req_model,
                    profile=ctx.get("profile_name"),
                    messages=messages_payload,
                    raw_user_text=ctx.get("raw_user_text") or _last_user_message(ctx),
                    route=llm_route,
                    options=gateway_options,
                    attachments=_attachments_from_ctx(ctx),
                )

                logs.append(f"rpc -> LLMGateway via client (timeout={llm_rpc_timeout}s)")
                result_object = await llm_client.chat(
                    source=source,
                    req=request_object,
                    correlation_id=correlation_id,
                    reply_to=reply_channel,
                    timeout_sec=llm_rpc_timeout,
                )

                result_payload = result_object.model_dump(mode="json")
                obj_meta = getattr(result_object, "meta", None)
                if isinstance(obj_meta, dict) and obj_meta:
                    result_payload["meta"] = obj_meta
                _forward_llm_uncertainty_metadata(result_payload, ctx)
                raw_payload = result_payload.get("raw") if isinstance(result_payload, dict) else {}
                if not isinstance(raw_payload, dict):
                    raw_payload = {}
                gateway_failure = gateway_error_step_failure(result_payload)
                if gateway_failure is not None:
                    # See gateway_error_step_failure: a shed/refused request arrives as
                    # a normal llm.chat.result with empty content and raw.error set.
                    # Fail the step by name instead of carrying an empty answer forward.
                    logger.warning(
                        "llm_gateway_error_reply corr_id=%s mode=%s verb=%s step=%s route=%s reason=%s details=%s",
                        correlation_id,
                        ctx.get("mode"),
                        step.verb_name,
                        step.step_name,
                        llm_route,
                        gateway_failure,
                        raw_payload.get("details"),
                    )
                    logs.append(f"fail <- {service}: {gateway_failure}")
                    # A refusal is not an answer: the caller's RPC health must count
                    # this request's reply degraded, not time it (rpc_degraded.py;
                    # 2026-10-08 gpu_pool_unavailable). A backend failure stays timed.
                    refusal = gateway_refusal(result_payload)
                    if refusal is not None:
                        note_degraded(f"llm_gateway:{refusal}")
                    merged_result[service] = result_payload
                    merged_result["error"] = {"message": gateway_failure, "service": service}
                    _record_scoped_step("fail", gateway_failure, merged_result, logs)
                    return StepExecutionResult(
                        status="fail",
                        verb_name=step.verb_name,
                        step_name=step.step_name,
                        order=step.order,
                        result=merged_result,
                        latency_ms=int((time.time() - t0) * 1000),
                        node=settings.node_name,
                        logs=logs,
                        error=gateway_failure,
                    )
                usage = raw_payload.get("usage") if isinstance(raw_payload.get("usage"), dict) else {}
                choices = raw_payload.get("choices") if isinstance(raw_payload.get("choices"), list) else []
                first_choice = choices[0] if choices else {}
                finish_reason = first_choice.get("finish_reason") if isinstance(first_choice, dict) else None
                logger.info(
                    "llm_chat_result corr_id=%s mode=%s verb=%s step=%s route=%s profile=%s model=%s prompt_tokens=%s completion_tokens=%s finish_reason=%s emitted_chars=%s",
                    correlation_id,
                    ctx.get("mode"),
                    step.verb_name,
                    step.step_name,
                    llm_route,
                    ctx.get("profile_name"),
                    req_model,
                    usage.get("prompt_tokens") if isinstance(usage, dict) else None,
                    usage.get("completion_tokens") if isinstance(usage, dict) else None,
                    finish_reason,
                    len(_extract_llm_text(result_object) or ""),
                )
                menu_topic = ctx.get("menu_topic_selection")
                if (
                    step.verb_name == "chat_general"
                    and step.step_name == "llm_chat_general"
                    and isinstance(menu_topic, dict)
                    and bool(menu_topic.get("enabled"))
                ):
                    sanitized_reply = _sanitize_menu_topic_selection_reply(_extract_llm_text(result_object))
                    if sanitized_reply:
                        result_payload["content"] = sanitized_reply
                        result_payload["text"] = sanitized_reply
                merged_result[service] = result_payload
                if step.verb_name == "chat_general" and step.step_name == "synthesize_chat_stance_brief":
                    brief_text = _extract_llm_text(result_object)
                    parsed_brief, parse_debug = parse_chat_stance_brief_with_debug(brief_text)
                    fallback_invoked = False
                    if parsed_brief is None:
                        parsed_brief = fallback_chat_stance_brief(ctx)
                        fallback_invoked = True
                        logs.append("warn <- chat stance brief parse failed; using fallback brief")
                    else:
                        logger.info(
                            "chat_stance_brief_parsed frame=%s identity_facets=%s relationship_facets=%s priorities=%s",
                            parsed_brief.conversation_frame,
                            len(parsed_brief.active_identity_facets),
                            len(parsed_brief.active_relationship_facets),
                            len(parsed_brief.response_priorities),
                        )
                    synthesized_brief = parsed_brief.model_dump(mode="json")
                    parsed_brief, semantic_fallback = enforce_chat_stance_quality(parsed_brief, ctx)
                    if semantic_fallback:
                        logs.append("warn <- chat stance brief semantic guard enriched/replaced brief")
                    logger.info(
                        "chat_stance_brief_quality_guard frame=%s identity_facets=%s relationship_facets=%s semantic_fallback=%s invites_emergence=%s",
                        parsed_brief.conversation_frame,
                        len(parsed_brief.active_identity_facets),
                        len(parsed_brief.active_relationship_facets),
                        semantic_fallback,
                        parsed_brief.invites_emergence,
                    )
                    ctx["chat_stance_brief"] = parsed_brief.model_dump(mode="json")
                    # synthesized_brief is the classifier dump from before
                    # enforce_chat_stance_quality. The row's regime/mode stay
                    # the effective brief; raw_* keeps the pre-mutation value.
                    await publish_chat_stance_classification(
                        ctx,
                        parsed_brief,
                        raw_interaction_regime=synthesized_brief.get("interaction_regime"),
                        raw_task_mode=synthesized_brief.get("task_mode"),
                    )
                    _session_id = str(ctx.get("session_id") or "")
                    if _session_id:
                        _prior_stance_cache_set(_session_id, {
                            "interaction_regime": parsed_brief.interaction_regime,
                            "task_mode": parsed_brief.task_mode,
                            # Epic 3 tags are this turn's contract, not a carry-over:
                            # kept out so they do not crowd the next turn's priorities.
                            "response_priorities": _prior_stance_tags(parsed_brief.response_priorities),
                            "response_hazards": _prior_stance_tags(parsed_brief.response_hazards),
                        })
                    _md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
                    _repair_contract = None
                    if settings.repair_pressure_speech_wiring_enabled:
                        _raw = _md.get(REPAIR_PRESSURE_CONTRACT_METADATA_KEY)
                        if isinstance(_raw, dict):
                            _repair_contract = _raw
                    ctx["speech_contract"] = compile_speech_contract(
                        parsed_brief,
                        repair_contract=_repair_contract,
                    )
                    quality_modified = synthesized_brief != ctx["chat_stance_brief"]
                    ctx["chat_stance_debug"] = build_chat_stance_debug_payload(
                        ctx=ctx,
                        synthesized_brief=synthesized_brief,
                        final_brief=ctx["chat_stance_brief"],
                        fallback_invoked=fallback_invoked,
                        normalized_applied=bool(parse_debug.get("normalized_applied")),
                        semantic_fallback=semantic_fallback,
                        quality_modified=quality_modified,
                        parse_error=str(parse_debug.get("parse_error") or "") or None,
                    )
                    merged_result["ChatStanceBrief"] = ctx["chat_stance_brief"]
                    merged_result["ChatStanceDebug"] = ctx["chat_stance_debug"]

                if spark_vector is None:
                    try:
                        _sv = getattr(result_object, "spark_vector", None)
                    except Exception:
                        _sv = None
                    if _sv:
                        spark_vector = _sv
                logs.append(f"ok <- {service}")

            elif service in {"AgentChainService", "PlannerReactService"}:
                err = f"removed_service:{service}"
                logs.append(f"fail <- {err}")
                merged_result["error"] = {"message": err, "service": service}
                _record_scoped_step("fail", err, merged_result, logs)
                return StepExecutionResult(
                    status="fail",
                    verb_name=step.verb_name,
                    step_name=step.step_name,
                    order=step.order,
                    result=merged_result,
                    latency_ms=int((time.time() - t0) * 1000),
                    node=settings.node_name,
                    logs=logs,
                    error=err,
                )


            elif service == "CouncilService":
                council_req = DeliberationRequest(
                    prompt=_last_user_message(ctx),
                    history=ctx.get("messages") or [],
                    tags=ctx.get("packs") or [],
                    universe=ctx.get("mode") or "agent",
                    response_channel=reply_channel,
                )

                env = BaseEnvelope(
                    kind="council.request",
                    source=source,
                    correlation_id=correlation_id,
                    reply_to=reply_channel,
                    payload=council_req.model_dump(mode="json"),
                )

                logs.append(f"rpc -> CouncilService reply={reply_channel}")
                msg = await bus.rpc_request(
                    settings.channel_council_intake,
                    env,
                    reply_channel=reply_channel,
                    timeout_sec=step_timeout_sec,
                )
                decoded = bus.codec.decode(msg.get("data"))
                if not decoded.ok:
                    raise RuntimeError(f"CouncilService decode failed: {decoded.error}")

                payload = decoded.envelope.payload if isinstance(decoded.envelope.payload, dict) else {}
                merged_result[service] = payload
                logs.append("ok <- CouncilService")


            elif service == "TownEventService":
                from orion.embodiment.town_event_tool import request_town_event
                candidate = ctx.get("town_event")
                if not isinstance(candidate, dict):
                    from orion.cognition.cortex_payload_extract import extract_cortex_payload_text
                    prior = ctx.get("prior_step_results") or []
                    for prior_step in reversed(prior):
                        result = prior_step.get("result") or {}
                        if "LLMGatewayService" in result:
                            import json as _json
                            candidate = _json.loads(
                                extract_cortex_payload_text(result["LLMGatewayService"], include_reasoning=False)
                            )
                            break
                if not isinstance(candidate, dict):
                    raise ValueError("town_add_event requires an event object")
                if ctx.get("town_world_id"):
                    candidate["world_id"] = ctx["town_world_id"]
                if ctx.get("town_request_id"):
                    candidate["correlation_id"] = ctx["town_request_id"]
                merged_result[service] = await request_town_event(
                    bus, candidate, producer="orion-cortex-exec", node=source.node or "unknown",
                )
                logs.append("ok <- TownEventService (simulation only)")

            elif service == "VerbRequestService":
                candidate = None
                if isinstance(ctx.get("collapse_entry"), dict):
                    candidate = ctx.get("collapse_entry")
                elif isinstance(ctx.get("collapse_json"), str):
                    try:
                        candidate = json.loads(ctx.get("collapse_json"))
                    except Exception:
                        candidate = None

                if not candidate:
                    candidate = find_collapse_entry(ctx.get("prior_step_results"))

                if not isinstance(candidate, dict):
                    merged_result[service] = {"ok": False, "reason": "no_collapse_entry"}
                    logs.append("skip <- VerbRequestService (no entry)")
                elif str(candidate.get("type", "")).strip().lower() == "noop":
                    merged_result[service] = {"ok": True, "reason": "noop"}
                    logs.append("skip <- VerbRequestService (noop)")
                else:
                    try:
                        entry = CollapseMirrorEntryV2.model_validate(candidate)
                    except Exception as exc:
                        merged_result[service] = {"ok": False, "reason": "invalid_collapse_entry", "error": str(exc)}
                        logs.append("skip <- VerbRequestService (invalid entry)")
                    else:
                        event_id = str(uuid4())
                        trace_meta = _trace_meta_from_ctx(
                            ctx,
                            event_id=event_id,
                            parent_event_id=ctx.get("parent_event_id"),
                            source=source,
                        )
                        envelope = BaseEnvelope(
                            kind="collapse.mirror.intake",
                            source=source,
                            correlation_id=correlation_id,
                            trace=trace_meta,
                            payload=entry.model_dump(mode="json"),
                        )
                        await bus.publish(settings.channel_collapse_intake, envelope)
                        logger.info(
                            f"VerbRequestService published channel={settings.channel_collapse_intake} "
                            f"trace_id={trace_meta.get('trace_id')} event_id={event_id}"
                        )
                        merged_result[service] = {
                            "ok": True,
                            "published": True,
                            "channel": settings.channel_collapse_intake,
                            "event_id": entry.event_id,
                        }
                        logs.append("publish -> orion:collapse:intake")

            elif service == "MetaTagsService":
                tick = ctx.get("metacognition_tick") or {}
                if not isinstance(tick, dict):
                    tick = {"raw": str(tick)}

                text = ""
                for k in ("summary", "mantra", "trigger"):
                    v = tick.get(k)
                    if isinstance(v, str) and v.strip():
                        text += v.strip() + "\n"
                if not text.strip():
                    text = str(tick)

                req_id = str(tick.get("tick_id") or tick.get("event_id") or correlation_id)

                req_payload = {
                    "id": req_id,
                    "text": text,
                    "kind": "metacognition.tick.v1",
                    "raw": tick,
                }

                env = BaseEnvelope(
                    kind="meta_tags.request.v1",
                    source=source,
                    correlation_id=correlation_id,
                    reply_to=reply_channel,
                    payload=req_payload,
                )

                logs.append(f"rpc -> MetaTagsService (reply={reply_channel})")
                msg = await bus.rpc_request(
                    "orion:exec:request:MetaTagsService",
                    env,
                    reply_channel=reply_channel,
                    timeout_sec=effective_timeout,
                )

                decoded = bus.codec.decode(msg.get("data"))
                if not decoded.ok or not decoded.envelope:
                    raise RuntimeError(f"MetaTagsService decode failed: {decoded.error}")

                merged_result["MetaTagsService"] = (
                    decoded.envelope.payload
                    if isinstance(decoded.envelope.payload, dict)
                    else {"raw": str(decoded.envelope.payload)}
                )
                logs.append("ok <- MetaTagsService")
                continue

            else:
                logs.append(f"skip <- {service} (generic path not implemented in example)")

        except Exception as e:
            logs.append(f"exception <- {service}: {e}")
            logger.error(f"Service {service} failed: {e}")
            _record_scoped_step("fail", f"{service}: {e}", merged_result, logs)
            return StepExecutionResult(
                status="fail",
                verb_name=step.verb_name,
                step_name=step.step_name,
                order=step.order,
                result=merged_result,
                latency_ms=int((time.time() - t0) * 1000),
                node=settings.node_name,
                logs=logs,
                error=f"{service}: {e}",
            )

    if step_failed:
        logs.append(f"fail-fast <- {step_error}")
        _record_scoped_step("fail", step_error, merged_result, logs)
        return StepExecutionResult(
            status="fail",
            verb_name=step.verb_name,
            step_name=step.step_name,
            order=step.order,
            result=merged_result,
            spark_vector=spark_vector,
            latency_ms=int((time.time() - t0) * 1000),
            node=settings.node_name,
            logs=logs,
            error=step_error,
        )

    _record_scoped_step("success", None, merged_result, logs)
    return StepExecutionResult(
        status="success",
        verb_name=step.verb_name,
        step_name=step.step_name,
        order=step.order,
        result=merged_result,
        spark_vector=spark_vector,
        latency_ms=int((time.time() - t0) * 1000),
        node=settings.node_name,
        logs=logs,
    )


async def ensure_chat_stance_pipeline_ctx(ctx: Dict[str, Any]) -> None:
    """Populate identity kernel and chat_stance_inputs for chat_general stance synthesis in any exec mode.

    Brain-lane uses prepare_brain_reply_context first; this path covers agent (and other) modes where
    stance debug and the stance LLM prompt must still see the same bounded inputs.
    """
    existing = ctx.get("chat_stance_inputs")
    if isinstance(existing, dict) and "identity" in existing and "autonomy" in existing:
        return
    _inject_identity_context(ctx)
    await build_chat_stance_inputs(ctx)


def prepare_chat_quick_reply_context(ctx: Dict[str, Any]) -> None:
    """Hub quick lane: identity YAML only — no stance/autonomy graph (must stay fast; GraphDB-free)."""
    _inject_identity_context(ctx)


async def prepare_brain_reply_context(ctx: Dict[str, Any], *, force_refresh: bool = False) -> Dict[str, Any] | None:
    """
    Canonical preparation hook for brain-lane reply context.
    Ensures identity and stance/autonomy inputs are available for downstream reply verbs,
    without coupling autonomy hydration to a single legacy verb name.
    """
    mode = str(ctx.get("mode") or "").strip().lower()
    if mode != "brain":
        return None
    if not force_refresh and isinstance(ctx.get("chat_stance_inputs"), dict):
        return ctx.get("chat_stance_inputs")
    if not force_refresh and ctx.get(STANCE_PREPARE_REQUESTED_CTX_KEY):
        # Unified-turn latency L4: orion-thought built this context while
        # orion-mind ran (app/stance_prepare.py). Waits for an in-flight
        # prepare instead of building a second time.
        from .stance_prepare import take_prepared_stance_context

        if await take_prepared_stance_context(ctx):
            return ctx.get("chat_stance_inputs")

    _inject_identity_context(ctx)
    stance_inputs = await build_chat_stance_inputs(ctx)
    logger.info(
        "chat_stance_inputs_ready has_identity_keys=%s orion_count=%s juniper_count=%s policy_count=%s",
        sorted(list((stance_inputs.get("identity") or {}).keys())),
        len((stance_inputs.get("identity") or {}).get("orion") or []),
        len((stance_inputs.get("identity") or {}).get("juniper") or []),
        len((stance_inputs.get("identity") or {}).get("response_policy") or []),
    )
    return stance_inputs


# Verbs that run in mode=brain but never read the stance/identity context that
# prepare_brain_reply_context builds. Shared by the router's pre-plan hook and the
# step-time check so the two cannot drift (they did: the router skipped a verb the
# step-time check then rebuilt anyway).
#   introspect_spark / memory_graph_suggest: render only from context.metadata.
#   harness_finalize_reflect / orion_response_repair: the harness finalize chain
#     (orion/harness/finalize.py) runs these right after a stance_react for the same
#     turn and reads back text only; the rebuild was a full duplicate stance build
#     (~9 s, plus duplicate cortex_turn / chat_stance_belief_log rows).
BRAIN_REPLY_CONTEXT_SKIP_VERBS = frozenset(
    {
        "introspect_spark",
        "memory_graph_suggest",
        "harness_finalize_reflect",
        "orion_response_repair",
        # Background callers that moved onto cortex. Their prompts are the
        # caller's own messages (caller_messages_verbatim); identity injection
        # would change the classify logprobs and the topic JSON.
        "memory_turn_classify",
        "topic_foundry_extract",
        "vision_council_interpret",
        "dream_recombine",
        "memory_concept_relation",
        "hub_concept_relation_classify",
        "curiosity_finding_judge",
        "core_page_fold",
        "durable_frozen_evidence",
        # An explorer's model pick (issue #5619): a start and a list of options, from metadata.
        "explore_next_step",
        # An investigation's step and a replicant's review (issue #5159, step 7b): the whole prompt comes from metadata.
        "investigate_thread",
        "review_finding",
    }
)


def brain_reply_context_skipped(
    verb: Any, ctx: Dict[str, Any], options: Dict[str, Any] | None = None
) -> bool:
    """True when this verb must not run the brain reply-context build.

    Reads the ``skip_brain_reply_context`` flag from ``ctx`` and from ``options``
    (``options`` defaults to ``ctx["options"]``); callers such as
    memory_graph_suggest set it in options only.
    """
    verb_name = str(verb or "").strip().lower()
    if verb_name in BRAIN_REPLY_CONTEXT_SKIP_VERBS:
        return True
    if bool(ctx.get("skip_brain_reply_context")):
        return True
    opts = options if isinstance(options, dict) else ctx.get("options")
    if isinstance(opts, dict) and bool(opts.get("skip_brain_reply_context")):
        return True
    return False


def _should_prepare_brain_reply_context(*, step: ExecutionStep, ctx: Dict[str, Any]) -> bool:
    mode = str(ctx.get("mode") or "").strip().lower()
    if mode != "brain":
        return False
    verb_name = str(step.verb_name or "").strip().lower()
    if verb_name in FAST_SINGLE_PASS_CHAT_VERBS:
        return False
    # Spark introspection uses mode=brain but only renders introspect_spark.j2 from
    # context.metadata (prompt/response/spark_meta). Full brain stance + unified
    # beliefs (GraphDB/recall/social) is wasted work and dominated latency after the
    # 2026-05-09 cognitive unification layer landed in build_chat_stance_inputs.
    if brain_reply_context_skipped(verb_name, ctx):
        return False
    if verb_name.startswith("skills.runtime."):
        return False
    return True
