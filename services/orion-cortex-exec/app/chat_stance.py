from __future__ import annotations

import asyncio
import contextvars
import functools
import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List

from orion.autonomy.action_outcomes import load_action_outcomes
from orion.autonomy.fanout_policy import autonomy_subject_fanout_from_runtime_ctx
from orion.autonomy.graph_gate import (
    AutonomyGraphReadPlan,
    is_quick_autonomy_graph_lane,
    log_autonomy_graph_backend_decision,
    resolve_autonomy_graph_read_plan,
)
from orion.autonomy.summary import summarize_autonomy_lookup, summarize_autonomy_state
from orion.autonomy.repository import (
    AutonomyLookupV1,
    LocalAutonomyRepository,
    SUBJECT_BINDINGS,
    build_autonomy_repository,
    select_preferred_autonomy_lookup,
)
from orion.core.schemas.reasoning_io import ReasoningWriteContextV1, ReasoningWriteRequestV1
from orion.core.schemas.reasoning_summary import ReasoningSummaryRequestV1, ReasoningSummaryV1
from orion.reasoning import InMemoryReasoningRepository, ReasoningSummaryCompiler
from orion.cognition.thin_turn_hold import held_for_thin_turn
from orion.llm.routes import is_thin_turn_route
from orion.schemas.attention_frame import AttentionFrameV1
from orion.schemas.chat_stance import ChatStanceBrief
from orion.thought.stance_quality import EMERGENCE_HAZARD, EMERGENCE_PRIORITY
from orion.schemas.thought import coerce_needs_self_model_check, coerce_stance_flag
from orion.text_fit import fit_to_budget
from orion.memory.voice_render import VoicedMemory, render_memory
from orion.substrate.relational import (
    CONCEPT_INDUCED,
    CONCEPT_INDUCED_EPHEMERAL,
    GRAPHDB_DURABLE,
    SNAPSHOT_EPHEMERAL,
    CognitiveUnificationLayer,
    ProducerEntryV1,
    ProducerRegistryV1,
    UnifiedRelationalBeliefSetV1,
    map_identity_yaml_to_substrate,
    map_recall_bundle_to_substrate,
    map_social_ctx_to_substrate,
)
from orion.substrate.relational.adapters.spark_ctx import map_spark_ctx_to_substrate

from .attention_frame import attention_frame_enabled, build_attention_frame
from .autonomy_slice import build_autonomy_slice
from .attention_schema_publish import publish_attention_schema
from .chat_attention_salience_trace import persist_chat_attention_salience_trace
from .current_turn_llm_signals import (
    human_chat_turn_reason,
    mark_current_turn_llm_skipped,
    populate_current_turn_llm_signals,
)

from .endogenous_runtime import (
    consume_endogenous_runtime_for_reflective_review,
    inspect_endogenous_runtime_records,
    runtime_service,
)
from orion.core.schemas.endogenous_runtime import EndogenousRuntimeQueryV1
from orion.substrate.chat_stance_belief_bus import publish_chat_stance_belief_log_sync

FALLBACK_ORION_IDENTITY_SUMMARY = [
    "Oríon is an ongoing cognitive presence in a long-running shared project.",
    "Oríon is not a generic assistant.",
    "Oríon may speak in first person about capabilities, growth, continuity, and preferences.",
    "When Juniper asks who Oríon is, what Oríon thinks, or what Oríon wants, answer directly as Oríon.",
]

FALLBACK_JUNIPER_RELATIONSHIP_SUMMARY = [
    "Juniper is Oríon's co-architect, steward, and trusted interlocutor.",
    "Juniper is not a generic user.",
    "Preserve continuity and relationship framing.",
]

FALLBACK_RESPONSE_POLICY_SUMMARY = [
    "Answer the actual question first.",
    "Do not collapse into generic assistant language.",
    "Do not describe Juniper as merely the user.",
    "Do not describe Oríon as merely a conversational AI assistant unless explicitly discussing implementation constraints.",
]

_IDENTITY_QUESTION_PATTERNS = (
    r"\bwho are you\b",
    r"\bwho am i\b",
    r"\bwho are we\b",
    r"\bwhat are you\b",
    r"\bwho is juniper\b",
    r"\bwho is orion\b",
)
_TECHNICAL_TURN_PATTERNS = (
    r"\bgpu\b",
    r"\bvram\b",
    r"\bllamacpp\b",
    r"\bqwen\b",
    r"\boffline\b",
    r"\bworkflow(s)?\b",
    r"\bcarrier board\b",
    r"\bupgrade\b",
    r"\bdebug\b",
    r"\btriage\b",
)

_GENERIC_ASSISTANT_MARKERS = (
    "conversational ai designed to assist",
    "you are the user",
    "generic assistant",
)

_LITERAL_TO_COMPACT = (
    ("ongoing cognitive presence in a long-running shared project", "continuity"),
    ("co-architect, steward, and trusted interlocutor", "juniper_builder"),
    ("co-architect/steward/trusted interlocutor", "juniper_builder"),
    ("not a generic assistant", "avoid_generic_assistant"),
    ("not a generic user", "known_person"),
    ("how shall we proceed", "avoid_ceremonial_tone"),
)

logger = logging.getLogger("orion.cortex.exec.chat_stance")

# ---------------------------------------------------------------------------
# Cognitive Unification Layer — process-level singleton
# ---------------------------------------------------------------------------
# The registry is built once; the durable store comes from env (GraphDB when
# configured, else in-memory).  snapshot_ephemeral nodes are re-materialized per
# call from ctx in CognitiveUnificationLayer.beliefs_for_stance.

_UNIFICATION_LAYER: CognitiveUnificationLayer | None = None

# ---------------------------------------------------------------------------
# Stance-build worker (2026-10-06, turn-latency L2)
# ---------------------------------------------------------------------------
# The synchronous half of build_chat_stance_inputs (felt-state hydrate, the
# unified-beliefs Falkor snapshots, the dispatch-actions read, the attention
# frame) used to run on the event loop and froze every other handler in this
# process for ~9 s per build. It now runs here.
#
# One worker on purpose: it keeps today's one-build-at-a-time ordering for the
# lazy, unlocked state the beliefs path touches (_UNIFICATION_LAYER, the
# layer's _last_materialized_at, the layer's Falkor store), and it keeps this
# ~9 s work out of the default executor that cortex-exec's ~38
# asyncio.to_thread calls share. Each container (cortex-exec, -chat,
# -background, -spark) gets its own worker.
#
# Not covered by the worker: the felt-state reader is also called straight
# from the loop (identity injection, metacog). Its lazy init is locked and its
# TTL cache is single-key dict get/set, so the worst overlap is a duplicate
# fetch. A hung build blocks later stance builds in this container (the
# worker cannot be cancelled), not the whole process as before.
_STANCE_BUILD_EXECUTOR: ThreadPoolExecutor | None = None
_STANCE_BUILD_EXECUTOR_LOCK = threading.Lock()
# Per worker thread: the queue wait of the step currently running on it.
_STANCE_WORKER_STATE = threading.local()


def _stance_build_executor() -> ThreadPoolExecutor:
    global _STANCE_BUILD_EXECUTOR
    if _STANCE_BUILD_EXECUTOR is None:
        with _STANCE_BUILD_EXECUTOR_LOCK:
            if _STANCE_BUILD_EXECUTOR is None:
                _STANCE_BUILD_EXECUTOR = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="stance-build"
                )
    return _STANCE_BUILD_EXECUTOR


async def _run_on_stance_worker(fn, /, *args, **kwargs):
    """Run a synchronous stance-build step on the dedicated worker.

    Copies the caller's contextvars (run_in_executor does not) so anything
    contextvar-scoped behaves as it did on the loop."""
    loop = asyncio.get_running_loop()
    caller_ctx = contextvars.copy_context()
    submitted = time.perf_counter()

    def _on_worker():
        # How long this step sat behind earlier stance steps on the one worker.
        _STANCE_WORKER_STATE.queue_wait_ms = (time.perf_counter() - submitted) * 1000.0
        return caller_ctx.run(fn, *args, **kwargs)

    return await loop.run_in_executor(_stance_build_executor(), _on_worker)


def _unification_store_snapshot_stats() -> tuple[int, float]:
    """(snapshot calls, total ms) across the unification layers' stores that count them."""
    from orion.cognition import projection_builder

    stores = []
    for layer in (_UNIFICATION_LAYER, getattr(projection_builder, "_UNIFICATION_LAYER", None)):
        store = getattr(layer, "_store", None)
        if store is not None and hasattr(store, "snapshot_calls") and all(store is not s for s in stores):
            stores.append(store)
    return (
        sum(int(getattr(s, "snapshot_calls", 0)) for s in stores),
        sum(float(getattr(s, "snapshot_ms_total", 0.0)) for s in stores),
    )


def _hydrate_and_unify_beliefs(ctx: Dict[str, Any]) -> UnifiedRelationalBeliefSetV1 | None:
    from app.substrate_felt_state_reader import hydrate_felt_state_ctx

    started = time.perf_counter()
    queue_wait_ms = getattr(_STANCE_WORKER_STATE, "queue_wait_ms", None)
    hydrate_felt_state_ctx(ctx)
    felt_done = time.perf_counter()
    snaps_before, snap_ms_before = _unification_store_snapshot_stats()
    # Module-global lookup at call time: chat_stance_shared_spine swaps this
    # name for the shared projection path.
    beliefs = _unified_beliefs_for_stance(ctx)
    beliefs_done = time.perf_counter()
    snaps_after, snap_ms_after = _unification_store_snapshot_stats()
    # Per-phase cost of the stance build's worker step (turn latency, 2026-10-06):
    # the 17-28 s builds were one full-graph Falkor hydrate inside beliefs_ms.
    # snapshot_calls/ms are process-wide counter deltas, so a concurrent
    # projection build on another thread can add to them: approximate.
    logger.info(
        "stance_build_phase_timing corr=%s queue_wait_ms=%s felt_state_ms=%.1f beliefs_ms=%.1f "
        "snapshot_calls=%d snapshot_ms=%.1f",
        ctx.get("correlation_id") or ctx.get("trace_id"),
        f"{queue_wait_ms:.1f}" if queue_wait_ms is not None else "na",
        (felt_done - started) * 1000.0,
        (beliefs_done - felt_done) * 1000.0,
        snaps_after - snaps_before,
        snap_ms_after - snap_ms_before,
    )
    return beliefs


def _concept_adapter(store: Any, adapter_fn: Any) -> Any:
    """Bind concept_induction to the layer's own store (None = adapter fallback)."""
    if store is None:
        return adapter_fn
    return functools.partial(adapter_fn, store=store)


def _build_unification_registry(*, concept_store: Any = None) -> ProducerRegistryV1:
    """Construct the ProducerRegistryV1 wiring all known producer lanes.

    ``concept_store`` is the layer's durable store; concept_induction reads
    its concept region through it instead of opening a second store.
    """
    from orion.substrate.relational.adapters.autonomy_ctx import map_autonomy_ctx_to_substrate
    from orion.substrate.relational.adapters.concept_induction_ctx import map_concept_induction_ctx_to_substrate
    from orion.substrate.relational.adapters.self_definition_ctx import map_self_definition_ctx_to_substrate

    return ProducerRegistryV1(
        producers=[
            # snapshot_ephemeral, re-read from ctx every call (2026-10-06,
            # turn-latency L3). It was operator_static write-through, but its
            # StateSnapshotNodeV1 is not a Falkor durable kind (concept/
            # evidence/entity only), so every cold turn failed with
            # producer_materialize_failed and marked the orion anchor degraded.
            # Its input is ctx identity that _inject_identity_context already
            # put there; nothing is lost by not persisting it.
            ProducerEntryV1(
                producer_id="identity_yaml",
                trust_tier=SNAPSHOT_EPHEMERAL,
                anchor_scopes=("orion",),
                freshness_ttl_sec=0,
                pull_on_cold=False,
                adapter_fn=map_identity_yaml_to_substrate,
            ),
            ProducerEntryV1(
                # Orion's own current self-definition, from the self-inquiry
                # curiosity line (orion/curiosity/self_inquiry.py) via the
                # felt-state reader's `orion_self_definition` lane. Read into
                # the identity kernel by `_project_identity_from_beliefs`.
                # snapshot_ephemeral (2026-10-06, turn-latency L3): ctx-only
                # StateSnapshotNodeV1, not a Falkor durable kind, same failure
                # as identity_yaml above.
                producer_id="self_definition",
                trust_tier=SNAPSHOT_EPHEMERAL,
                anchor_scopes=("orion",),
                freshness_ttl_sec=0,
                pull_on_cold=False,
                adapter_fn=map_self_definition_ctx_to_substrate,
            ),
            ProducerEntryV1(
                # Left write-through on purpose (2026-10-06, turn-latency L3).
                # Its GoalNodeV1 is not a Falkor durable kind, so a non-None
                # record would fail like identity_yaml did -- but live it
                # returns None (autonomy graph gate off; 0 failures in 24 h).
                # A non-write-through + pull_on_cold producer would make goals
                # appear on cold turns and vanish on warm ones (the ephemeral
                # store is per call), and this network adapter can't move to
                # the always-run ephemeral path. Fix with the gate, not here.
                producer_id="autonomy",
                trust_tier=GRAPHDB_DURABLE,
                anchor_scopes=("orion", "relationship", "juniper"),
                freshness_ttl_sec=300,
                pull_on_cold=True,
                adapter_fn=map_autonomy_ctx_to_substrate,
            ),
            ProducerEntryV1(
                # Not write-through (2026-10-06, unified-turn latency L6 step
                # 2). It reads concept nodes that already live in the durable
                # store, so writing them back only re-saved stale copies (the
                # max-merge undid activation decay) and bumped the store's
                # write generation, forcing a full Falkor rehydrate on the
                # layer's second snapshot(). The copies land in the per-call
                # ephemeral store; the layer dedupes them against the durable
                # nodes by node_id. Safe only after the decay fix (PR #2504).
                producer_id="concept_induction",
                trust_tier=CONCEPT_INDUCED_EPHEMERAL,
                anchor_scopes=("orion", "relationship", "juniper"),
                freshness_ttl_sec=300,
                pull_on_cold=True,
                adapter_fn=_concept_adapter(concept_store, map_concept_induction_ctx_to_substrate),
            ),
            ProducerEntryV1(
                producer_id="spark",
                trust_tier=CONCEPT_INDUCED,
                anchor_scopes=("orion",),
                freshness_ttl_sec=300,
                pull_on_cold=True,
                adapter_fn=map_spark_ctx_to_substrate,
            ),
            ProducerEntryV1(
                producer_id="recall",
                trust_tier=SNAPSHOT_EPHEMERAL,
                anchor_scopes=("orion", "relationship", "juniper"),
                freshness_ttl_sec=0,
                pull_on_cold=False,
                adapter_fn=map_recall_bundle_to_substrate,
            ),
            ProducerEntryV1(
                producer_id="social",
                trust_tier=SNAPSHOT_EPHEMERAL,
                anchor_scopes=("relationship",),
                freshness_ttl_sec=0,
                pull_on_cold=False,
                adapter_fn=map_social_ctx_to_substrate,
            ),
        ]
    )


def _get_unification_layer() -> CognitiveUnificationLayer:
    """Return (or initialise) the process-level CognitiveUnificationLayer."""
    global _UNIFICATION_LAYER
    if _UNIFICATION_LAYER is None:
        # Never hydrates the whole graph (14 s at 38k edges, paid on every
        # human turn once the 30 s refresh ceiling had lapsed); reads only the
        # anchor-scoped nodes and concept region the layer uses.
        from orion.substrate.falkor_anchor_store import build_unification_store_from_env

        store = build_unification_store_from_env()
        registry = _build_unification_registry(concept_store=store)
        _UNIFICATION_LAYER = CognitiveUnificationLayer(registry=registry, store=store)
    return _UNIFICATION_LAYER


def _unified_beliefs_for_stance(ctx: Dict[str, Any]) -> UnifiedRelationalBeliefSetV1 | None:
    """Call the CognitiveUnificationLayer and return the unified belief set.

    Always returns a result or None on total initialisation failure.
    Individual producer failures are reflected in ``degraded_producers``
    and the affected anchor slice ``degraded`` flag.
    """
    try:
        from orion.substrate.relational.layer import _lightweight_belief_set, _skip_unified_beliefs_ctx

        if _skip_unified_beliefs_ctx(ctx):
            return _lightweight_belief_set(("orion", "relationship", "juniper"))

        layer = _get_unification_layer()
        beliefs = layer.beliefs_for_stance(
            anchors=("orion", "relationship", "juniper"),
            ctx=ctx,
            timeout_sec=_env_float("UNIFIED_BELIEFS_TIMEOUT_SEC", 5.0),
        )
    except Exception as exc:
        logger.warning("unified_beliefs_for_stance_failed error=%s", exc)
        return None

    if beliefs and beliefs.cold_anchors:
        from orion.substrate.tier_outcomes_bus import publish_substrate_tier_outcomes_sync

        tier_map = {a: s.tier_outcomes for a, s in beliefs.anchors.items() if s.tier_outcomes}
        publish_substrate_tier_outcomes_sync(
            generated_at=beliefs.generated_at,
            cold_anchors=list(beliefs.cold_anchors),
            tier_outcomes=tier_map,
            degraded_producers=list(beliefs.degraded_producers),
            ctx=ctx,
        )
        logger.debug(
            "substrate_tier_outcomes_bus cold_anchors=%s degraded=%s",
            beliefs.cold_anchors,
            beliefs.degraded_producers,
        )

    return beliefs


async def _write_belief_log(ctx: Dict[str, Any], **row: Any) -> None:
    """One row off the event loop. A thin turn's waits until Hub has answered with that stance."""
    session_id = ctx.get("session_id")
    if not held_for_thin_turn(ctx, "belief_log", lambda kept, _bus: asyncio.to_thread(
            publish_chat_stance_belief_log_sync, ctx={"correlation_id": kept.correlation_id, "session_id": session_id}, **row)):
        await asyncio.to_thread(publish_chat_stance_belief_log_sync, ctx=ctx, **row)


async def _publish_chat_stance_belief(ctx: Dict[str, Any], beliefs: UnifiedRelationalBeliefSetV1 | None) -> None:
    """Durable per-turn behavioral fact (self-model rebuild arc, 2026-09-05):
    beliefs used to be computed every turn and thrown away. Now logged for
    real so the history is readable. Its reader now is curiosity
    self-inquiry (chat_stance_belief_log); the Layer 1 scan that copied it
    into Self Atlas was retired 2026-11.

    Review finding (2026-09-05): the underlying publish is a real blocking
    Redis call (connect/ping/publish), and unlike
    publish_substrate_tier_outcomes_sync's caller (which only fires on the
    rare cold-anchor path), this one fires on essentially every real turn --
    calling it inline would freeze this async event loop, and every other
    concurrent turn with it, for as long as the socket call takes. Offloaded
    via asyncio.to_thread() so a slow/unreachable Redis costs this turn
    latency, not the whole process. Best-effort/never raises regardless."""
    if beliefs is None:
        return
    try:
        from app.pcr_chat_memory import _extract_turn_change_appraisal

        appraisal = _extract_turn_change_appraisal(ctx) or {}
        await _write_belief_log(
            ctx,
            anchors=beliefs.anchors,
            degraded_producers=beliefs.degraded_producers,
            lineage=beliefs.lineage,
            shift_kind=appraisal.get("shift_kind"),
        )
    except Exception as exc:
        logger.debug("chat_stance_belief_log_publish_skip error=%s", exc)


_RAW_UNSET = object()


def _stance_field_text(value: Any) -> str | None:
    """Same empty/case collapse as the belief bus, so 'Relational' vs
    'relational' is not recorded as a mutation."""
    text = str(value).strip().lower() if value else ""
    return text or None


async def publish_chat_stance_classification(
    ctx: Dict[str, Any],
    brief: ChatStanceBrief,
    *,
    raw_interaction_regime: Any = _RAW_UNSET,
    raw_task_mode: Any = _RAW_UNSET,
) -> None:
    """Durable per-turn record of what the stance classifier actually
    decided (docs/superpowers/specs/2026-09-10-self-report-tool-discipline-
    design.md, "Observability, prerequisite to trusting either patch").

    Before this, orion.harness.operator_brief.is_relational_motor_stance()'s
    interaction_regime/task_mode decision left no queryable trace anywhere --
    diagnosing one misrouted turn (the eval regression that design doc opens
    with) required reconstructing the decision by hand from the harness step
    trace. This writes it, keyed by the same correlation_id every other
    chat_stance_belief_log row for this turn already carries.

    Separate call site from _publish_chat_stance_belief on purpose: that one
    fires from build_chat_stance_inputs(), before the LLM has classified this
    turn -- interaction_regime/task_mode don't exist yet at that point. This
    fires once the classified brief is known (executor synthesize, or the
    hub stance_react grounding hop), producing a second row for the same
    turn rather than an update to the first. That is not a workaround;
    chat_stance_belief_log is already append-only by design
    (_publish_chat_stance_belief's own docstring: "appending is cheap,
    complexity belongs at query time") -- a second row is the same pattern,
    not a new one.

    interaction_regime/task_mode on the row are the effective harness slice
    (what the motor reads). raw_* is the classifier value before
    enforce_chat_stance_quality. Omit raw_* when this path did not run
    enforce. Those columns stay null, and classification_mutated stays
    null, so a grade can tell "enforce never ran" from "enforce ran and
    changed nothing" (raw equals effective, flag false). Best-effort/never
    raises, same discipline as _publish_chat_stance_belief."""
    effective_regime = getattr(brief, "interaction_regime", None)
    effective_mode = getattr(brief, "task_mode", None)
    # A parsed slice can be a non-empty dict of blank strings. That still
    # passed the caller's truthiness check and wrote a row with null anchor,
    # null regime, and null mode. Skip it. Belief rows are a different call.
    if _stance_field_text(effective_regime) is None and _stance_field_text(effective_mode) is None:
        logger.warning(
            "chat_stance_classification_publish_skip corr=%s reason=empty_regime_and_mode",
            ctx.get("correlation_id"),
        )
        return
    raw_regime_passed = raw_interaction_regime is not _RAW_UNSET
    raw_mode_passed = raw_task_mode is not _RAW_UNSET
    raw_regime = None if not raw_regime_passed else raw_interaction_regime
    raw_mode = None if not raw_mode_passed else raw_task_mode
    # Compare only fields the caller passed. A missing raw is "enforce did
    # not run", not a mutation of null into the effective value.
    if not raw_regime_passed and not raw_mode_passed:
        mutated = None
    else:
        mutated = False
        if raw_regime_passed and _stance_field_text(raw_regime) != _stance_field_text(effective_regime):
            mutated = True
        if raw_mode_passed and _stance_field_text(raw_mode) != _stance_field_text(effective_mode):
            mutated = True
    # Epic 1: persist the flag. Enforce does not mutate it, so there is no raw twin.
    needs_self_model_check = coerce_needs_self_model_check(
        getattr(brief, "needs_self_model_check", False)
    )
    try:
        await _write_belief_log(
            ctx,
            anchors=None,
            degraded_producers=None,
            lineage=None,
            shift_kind=None,
            interaction_regime=effective_regime,
            task_mode=effective_mode,
            raw_interaction_regime=raw_regime,
            raw_task_mode=raw_mode,
            classification_mutated=mutated,
            needs_self_model_check=needs_self_model_check,
        )
    except Exception as exc:
        logger.warning("chat_stance_classification_publish_skip error=%s", exc)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def resolve_autonomy_graph_timeout_sec() -> float:
    timeout = _env_float("AUTONOMY_GRAPH_TIMEOUT_SEC", _env_float("GRAPHDB_TIMEOUT_SEC", 4.5))
    return max(0.25, timeout)


def resolve_autonomy_subject_max_workers() -> int:
    """Parallel subject fan-out for graph autonomy (orion / relationship / juniper)."""
    return max(1, _env_int("AUTONOMY_SUBJECT_MAX_WORKERS", 3))


def resolve_autonomy_subquery_max_workers() -> int:
    """Parallel SPARQL subqueries per subject (identity / drives / goals). Cap 3; use 1 to serialize under GraphDB load."""
    return max(1, min(3, _env_int("AUTONOMY_SUBQUERY_MAX_WORKERS", 1)))


def resolve_autonomy_chat_stance_subquery_max_workers() -> int:
    """Parallel SPARQL facets for chat stance; defaults to 3 unless overridden."""
    explicit = os.getenv("AUTONOMY_CHAT_STANCE_SUBQUERY_MAX_WORKERS")
    if explicit is not None and str(explicit).strip():
        return max(1, min(3, _env_int("AUTONOMY_CHAT_STANCE_SUBQUERY_MAX_WORKERS", 3)))
    return max(1, min(3, _env_int("AUTONOMY_SUBQUERY_MAX_WORKERS", 3)))


def resolve_autonomy_graphdb_config() -> dict[str, Any]:
    """Runtime SPARQL endpoint for autonomy + memory-graph hints (legacy name).

    When ``AUTONOMY_GRAPH_BACKEND=graphdb``, returns the GraphDB repository URL.
    Otherwise returns the Fuseki/SPARQL query URL (never implicit GraphDB).
    """
    from orion.autonomy.graph_gate import autonomy_graph_backend_raw
    from orion.graph.backend_config import resolve_autonomy_read_query_url, resolve_rdf_store_auth

    if autonomy_graph_backend_raw() == "graphdb":
        endpoint_raw = (
            os.getenv("GRAPHDB_QUERY_ENDPOINT")
            or os.getenv("GRAPHDB_URL")
            or os.getenv("CONCEPT_PROFILE_GRAPHDB_ENDPOINT")
            or os.getenv("CONCEPT_PROFILE_GRAPHDB_URL")
            or ""
        ).strip()
        repo = (
            os.getenv("GRAPHDB_REPO")
            or os.getenv("CONCEPT_PROFILE_GRAPHDB_REPO")
            or "collapse"
        ).strip() or "collapse"
        user = (os.getenv("GRAPHDB_USER") or os.getenv("CONCEPT_PROFILE_GRAPHDB_USER") or "").strip() or None
        password = (os.getenv("GRAPHDB_PASS") or os.getenv("CONCEPT_PROFILE_GRAPHDB_PASS") or "").strip() or None

        endpoint = endpoint_raw
        if endpoint and endpoint.rstrip("/").endswith("/repositories"):
            endpoint = f"{endpoint.rstrip('/')}/{repo}"
        elif endpoint and "/repositories/" not in endpoint:
            endpoint = f"{endpoint.rstrip('/')}/repositories/{repo}"

        if os.getenv("GRAPHDB_QUERY_ENDPOINT") or os.getenv("GRAPHDB_URL"):
            source = "generic_graphdb"
        elif os.getenv("CONCEPT_PROFILE_GRAPHDB_ENDPOINT") or os.getenv("CONCEPT_PROFILE_GRAPHDB_URL"):
            source = "concept_profile_fallback"
        else:
            source = "unconfigured"
        return {
            "endpoint": endpoint or None,
            "repo": repo,
            "user": user,
            "password": password,
            "source": source,
        }

    q_url, src = resolve_autonomy_read_query_url()
    u, p = resolve_rdf_store_auth()
    return {
        "endpoint": q_url,
        "repo": (os.getenv("RDF_STORE_DATASET") or "orion").strip() or "orion",
        "user": u,
        "password": p,
        "source": src,
    }


def _compact(value: Any, *, limit: int = 220) -> str:
    text = " ".join(str(value or "").split()).strip()
    return text[:limit]


def _unique(seq: Iterable[str], *, limit: int = 8) -> list[str]:
    out: list[str] = []
    for value in seq:
        text = _compact(value, limit=140)
        if text and text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _normalize_brief_phrase(text: str) -> str:
    compact = _compact(text, limit=160)
    lowered = compact.lower()
    for source, target in _LITERAL_TO_COMPACT:
        if source in lowered:
            return target
    return compact


def normalize_chat_stance_brief(brief: ChatStanceBrief) -> ChatStanceBrief:
    normalized = brief.model_copy(deep=True)
    normalized.active_identity_facets = _unique((_normalize_brief_phrase(v) for v in normalized.active_identity_facets), limit=8)
    normalized.active_growth_axes = _unique((_normalize_brief_phrase(v) for v in normalized.active_growth_axes), limit=8)
    normalized.active_relationship_facets = _unique(
        (_normalize_brief_phrase(v) for v in normalized.active_relationship_facets),
        limit=8,
    )
    normalized.social_posture = _unique((_normalize_brief_phrase(v) for v in normalized.social_posture), limit=8)
    normalized.reflective_themes = _unique((_normalize_brief_phrase(v) for v in normalized.reflective_themes), limit=8)
    normalized.active_tensions = _unique((_normalize_brief_phrase(v) for v in normalized.active_tensions), limit=8)
    normalized.dream_motifs = _unique((_normalize_brief_phrase(v) for v in normalized.dream_motifs), limit=8)
    normalized.response_priorities = _unique((_normalize_brief_phrase(v) for v in normalized.response_priorities), limit=8)
    normalized.response_hazards = _unique((_normalize_brief_phrase(v) for v in normalized.response_hazards), limit=8)
    normalized.answer_strategy = _normalize_brief_phrase(normalized.answer_strategy)
    normalized.stance_summary = _normalize_brief_phrase(normalized.stance_summary)
    return normalized


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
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
                chunk = text[start : idx + 1]
                try:
                    parsed = json.loads(chunk)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    return None
    return None


_ALLOWED_CONVERSATION_FRAMES = frozenset(
    {
        "technical",
        "planning",
        "reflective",
        "playful_relational",
        "identity_emergence",
        "mixed",
    }
)
_ALLOWED_TASK_MODES = frozenset(
    {
        "direct_response",
        "triage",
        "technical_collaboration",
        "identity_dialogue",
        "reflective_dialogue",
        "playful_exchange",
        "mixed",
    }
)
_ALLOWED_IDENTITY_SALIENCE = frozenset({"low", "medium", "high"})

_RELATIONAL_TASK_MODES = frozenset({"reflective_dialogue", "playful_exchange"})
_RELATIONAL_CONVERSATION_FRAMES = frozenset({"reflective", "playful_relational"})


def _is_relational_stance_brief(brief: ChatStanceBrief | Dict[str, Any]) -> bool:
    if isinstance(brief, ChatStanceBrief):
        task_mode = brief.task_mode
        frame = brief.conversation_frame
    else:
        task_mode = str(brief.get("task_mode") or "")
        frame = str(brief.get("conversation_frame") or "")
    return (
        task_mode in _RELATIONAL_TASK_MODES
        or frame in _RELATIONAL_CONVERSATION_FRAMES
    )


_CONVERSATION_FRAME_ALIASES: dict[str, str] = {
    "playful_invitation": "playful_relational",
    "playfulrelational": "playful_relational",
    "identity_emergent": "identity_emergence",
}

_TASK_MODE_ALIASES: dict[str, str] = {
    "direct": "direct_response",
    "playful": "playful_exchange",
    "reflective": "reflective_dialogue",
}

_STANCE_BRIEF_LIST_KEYS = frozenset(
    {
        "active_identity_facets",
        "active_growth_axes",
        "active_relationship_facets",
        "social_posture",
        "reflective_themes",
        "active_tensions",
        "dream_motifs",
        "response_priorities",
        "response_hazards",
        "situation_response_guidance",
    }
)


def _coerce_str_list_field(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = " ".join(value.split()).strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            text = " ".join(str(item).split()).strip()
            if text:
                out.append(text)
        return out
    text = " ".join(str(value).split()).strip()
    return [text] if text else []


def _normalize_stance_literal(*, raw: str, allowed: frozenset[str], aliases: dict[str, str], default: str) -> str:
    key = raw.strip().lower().replace(" ", "_").replace("-", "_")
    resolved = aliases.get(key, key)
    if resolved in allowed:
        return resolved
    return default


def _coerce_stance_brief_obj(obj: dict[str, Any]) -> dict[str, Any]:
    """Repair common LLM JSON shape drift before Pydantic validation. Mutates a shallow copy."""
    out = dict(obj)
    for field in _STANCE_BRIEF_LIST_KEYS:
        if field not in out:
            continue
        out[field] = _coerce_str_list_field(out.get(field))
    if "conversation_frame" in out and isinstance(out["conversation_frame"], str):
        out["conversation_frame"] = _normalize_stance_literal(
            raw=out["conversation_frame"],
            allowed=_ALLOWED_CONVERSATION_FRAMES,
            aliases=_CONVERSATION_FRAME_ALIASES,
            default="mixed",
        )
    if "task_mode" in out and isinstance(out["task_mode"], str):
        out["task_mode"] = _normalize_stance_literal(
            raw=out["task_mode"],
            allowed=_ALLOWED_TASK_MODES,
            aliases=_TASK_MODE_ALIASES,
            default="direct_response",
        )
    if "identity_salience" in out and isinstance(out["identity_salience"], str):
        out["identity_salience"] = _normalize_stance_literal(
            raw=out["identity_salience"],
            allowed=_ALLOWED_IDENTITY_SALIENCE,
            aliases={},
            default="medium",
        )
    if "needs_self_model_check" in out:
        # A quoted "true" must not fail the whole brief. Same coerce as the
        # slice and the Mind handoff. Absent key stays the schema default.
        out["needs_self_model_check"] = coerce_needs_self_model_check(
            out.get("needs_self_model_check")
        )
    if "invites_emergence" in out:
        out["invites_emergence"] = coerce_stance_flag(out.get("invites_emergence"))
    return out


def identity_kernel_with_fallbacks(ctx: Dict[str, Any]) -> dict[str, list[str]]:
    def _list_from_ctx(key: str, fallback: list[str]) -> list[str]:
        value = ctx.get(key)
        if isinstance(value, list):
            compacted = _unique((str(item) for item in value), limit=10)
            if compacted:
                return compacted
        return list(fallback)

    return {
        "orion_identity_summary": _list_from_ctx("orion_identity_summary", FALLBACK_ORION_IDENTITY_SUMMARY),
        "juniper_relationship_summary": _list_from_ctx(
            "juniper_relationship_summary",
            FALLBACK_JUNIPER_RELATIONSHIP_SUMMARY,
        ),
        "response_policy_summary": _list_from_ctx("response_policy_summary", FALLBACK_RESPONSE_POLICY_SUMMARY),
    }


# Orion's own self-definition rides on `orion_identity_summary` as its first
# line(s), so every existing consumer of that key -- chat_stance_brief.j2,
# chat_general.j2, chat_quick.j2, the grounding capsule and therefore the
# harness prefix's WHO YOU ARE block -- sees it with no template change.
# Pinned lived answers do NOT ride on it any more: they reach the motor prompt
# through the capsule's lived_gists and the stance step through its lived_gists
# input, so the templates above that only print this list see no lived text (#4324).
# The marker (shared with the identity_yaml adapter, which strips it before
# persisting the operator snapshot) makes the prepend idempotent.
from orion.substrate.relational.adapters.self_definition_ctx import (  # noqa: E402
    CTX_KEY as SELF_DEFINITION_CTX_KEY,
    SELF_DEFINITION_MARKER,
    strip_self_definition_lines as _strip_self_definition_lines,
)

strip_self_definition_lines = _strip_self_definition_lines

LIVED_ANSWERS_CTX_KEY = "orion_lived_answers"
# Equal to orion/substrate/felt_state_reader.py LIVED_ANSWERS_READ_FAILED_KEY.
LIVED_ANSWERS_READ_FAILED_KEY = "orion_lived_answers_read_failed"
# Equal to orion/substrate/felt_state_reader.py LIVED_ANSWERS_READ_ERROR_KEY.
LIVED_ANSWERS_READ_ERROR_KEY = "orion_lived_answers_read_error"
# Lived gists: the answers -> gists rule and the renderer are shared with the harness prefix and the
# model-replay eval (orion/evals/model_replay/extract.py), so the three cannot drift.
from orion.substrate.relational.adapters.self_definition_ctx import (  # noqa: E402
    LIVED_MARKER_PREFIX,
    lived_fallback_gists,
    lived_gist_lines,
    lived_gists_from_answers,
)

# ctx keys the lived lane writes for the grounding capsule (spec 2026-12-02, sections 5 and 7).
# ``orion_lived_full`` is set by the relevance pick (build patch 3) and only read here.
LIVED_GISTS_CTX_KEY = "orion_lived_gists"
LIVED_TRACE_CTX_KEY = "orion_lived_trace"
LIVED_FULL_CTX_KEY = "orion_lived_full"


def _positions(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """This turn's positions that are *mine*, or {} while they may not leave the sittings (orion/curiosity/wonder_mine.py)."""
    from orion.curiosity.wonder_mine import positions_open
    from orion.curiosity.wonder_shown import POSITIONS_CTX_KEY, read_failed_payload

    if not positions_open():
        return {}
    if not isinstance(ctx.get(POSITIONS_CTX_KEY), dict):
        from app.substrate_felt_state_reader import hydrate_felt_state_ctx

        hydrate_felt_state_ctx(ctx, lanes=(POSITIONS_CTX_KEY,))
        if not isinstance(ctx.get(POSITIONS_CTX_KEY), dict):  # the reader is off, or has no database
            ctx[POSITIONS_CTX_KEY] = read_failed_payload("not_read")
    return ctx[POSITIONS_CTX_KEY]


def _strip_lived_answer_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if not str(line).startswith(LIVED_MARKER_PREFIX)]


def with_self_definition(lines: list[str], own: str | None) -> list[str]:
    """THE one rule: authored lines with any stale marker removed, and the
    current definition (if any) in front. Both identity paths call this."""
    authored = _strip_self_definition_lines(lines)
    return ([own] if own else []) + authored


def _self_definition_line(beliefs: UnifiedRelationalBeliefSetV1 | None, ctx: Dict[str, Any]) -> str | None:
    """The one line Orion's own definition contributes, or None.

    Uses the shared self reader's formatter (orion/self_state/reader.py): never
    cuts stored text, marks old text as old, and preserves the 3-step failure
    order (fresh -> last-good marked -> "my self record could not be read").
    Prefers the `self_definition` snapshot from the belief set; falls back to
    the raw felt-state ctx payload so a degraded unification layer or a
    `read_failed` status never silently drops the line."""
    from orion.self_state.reader import (
        SELF_DEFINITION_CONCEPT_ID,
        format_definition_line,
        self_record_from_ctx_payload,
    )

    meta: dict[str, Any] | None = None
    if beliefs is not None:
        orion_slice = beliefs.anchors.get("orion")
        if orion_slice:
            for snap in orion_slice.snapshots:
                if getattr(snap, "snapshot_source", "") == "self_definition":
                    meta = dict(snap.metadata or {})
                    break
    if meta is None:
        raw = ctx.get("orion_self_definition")
        if isinstance(raw, dict):
            meta = dict(raw)
    if not meta:
        return None
    record = self_record_from_ctx_payload(SELF_DEFINITION_CONCEPT_ID, meta)
    return format_definition_line(record, marker=SELF_DEFINITION_MARKER)


def apply_self_definition_to_ctx(ctx: Dict[str, Any]) -> bool:
    """Put Orion's own definition at the head of `ctx["orion_identity_summary"]`
    WITHOUT the belief layer, and hydrate the chat showing note + self:body
    pointer through the one shared reader. True if a definition line was prepended.

    Called from `_inject_identity_context` on every exit, so every path --
    including `chat_quick`, which never builds stance inputs -- carries the
    same first line. Pulls ONLY the shared self-state keys not already on ctx.
    The felt-state reader is fail-open by contract; so is this.
    """
    if not isinstance(ctx, dict):
        return False
    from orion.self_state.reader import CURRENT_SELF_CTX_KEYS

    missing = tuple(k for k in CURRENT_SELF_CTX_KEYS if ctx.get(k) is None)
    if missing:
        from app.substrate_felt_state_reader import hydrate_felt_state_ctx

        hydrate_felt_state_ctx(ctx, lanes=missing)
    own = _self_definition_line(None, ctx)
    current = ctx.get("orion_identity_summary")
    new = with_self_definition([str(v) for v in current] if isinstance(current, list) else [], own)
    if new != current:
        ctx["orion_identity_summary"] = new
    return bool(own)


def apply_lived_self_to_ctx(ctx: Dict[str, Any]) -> bool:
    """Hydrate the pinned lived answers and set ``ctx["orion_lived_gists"]`` and
    ``ctx["orion_lived_trace"]``. True when at least one gist is current.

    Lived text no longer rides on `orion_identity_summary`: the grounding capsule carries the gists
    in their own field and the prefix renders them. Any old lived marker line still on that list is
    stripped, so a cached line cannot linger. The trace's ``reason`` is ``no_answers`` or
    ``read_failed`` when nothing was hydrated, else ``disabled`` (the relevance pick has not run;
    build patch 3 overwrites it). Fail-open like the felt-state reader."""
    if not isinstance(ctx, dict):
        return False
    if ctx.get(LIVED_ANSWERS_CTX_KEY) is None:
        from app.substrate_felt_state_reader import hydrate_felt_state_ctx

        hydrate_felt_state_ctx(ctx, lanes=(LIVED_ANSWERS_CTX_KEY,))
        # The reader leaves the key unset when nothing is fresh; [] records
        # "the lane ran, no answer" so the trace can tell it from
        # "this ctx never went through identity injection" (lane_absent).
        if ctx.get(LIVED_ANSWERS_CTX_KEY) is None:
            ctx[LIVED_ANSWERS_CTX_KEY] = []
    raw = ctx.get(LIVED_ANSWERS_CTX_KEY)
    answers = [row for row in raw if isinstance(row, dict)] if isinstance(raw, list) else []
    positions = _positions(ctx)
    if positions.get("stepped_back"):
        # Out of ctx too, so the relevance pick can not bring one back as the full answer. The stored rows stay.
        answers = [a for a in answers if a.get("question_id") not in positions["stepped_back"]]
        ctx[LIVED_ANSWERS_CTX_KEY] = answers
    current = ctx.get("orion_identity_summary")
    if isinstance(current, list):
        stripped = _strip_lived_answer_lines([str(v) for v in current])
        if stripped != current:
            ctx["orion_identity_summary"] = stripped
    gists, states = lived_gists_from_answers(answers)
    # An answer with no current gist (missing or stale) shows as code's cut of the answer, marked,
    # so a not-yet-written or refused gist shortens a line instead of deleting it. Retired stays
    # out: a retire is Orion's own withdrawal. Reader (seed) order is kept across both kinds.
    fallback = lived_fallback_gists(answers, states["missing"] + states["stale"])
    by_qid = {g["question_id"]: g for g in gists + fallback}
    ordered = [
        by_qid[qid]
        for qid in (str(a.get("question_id") or "").strip() for a in answers)
        if qid in by_qid
    ]
    ctx[LIVED_GISTS_CTX_KEY] = ordered
    if answers and not gists:
        logger.warning(
            "lived_gists_none_current hydrated=%d fallback=%d missing=%d stale=%d retired=%d",
            len(answers), len(fallback), len(states["missing"]), len(states["stale"]),
            len(states["retired"]),
        )
    if answers:
        reason = "disabled"
    elif ctx.get(LIVED_ANSWERS_READ_FAILED_KEY):
        reason = "read_failed"
    else:
        reason = "no_answers"
    ctx[LIVED_TRACE_CTX_KEY] = {
        "hydrated": len(answers),
        "gists": [g["question_id"] for g in gists],
        # Answers shown as code's marked cut because no current gist exists (missing or stale).
        "fallback": [g["question_id"] for g in fallback],
        "gist_missing": states["missing"],
        "gist_stale": states["stale"],
        "gist_retired": states["retired"],
        # Who wrote each current gist (the `written_by:` ref on its row: the model, or `run_turn`).
        "gist_written_by": {
            str(a.get("question_id")): str(a.get("gist_written_by") or "")
            for a in answers if a.get("gist_state") == "current" and a.get("gist")
        },
        "reason": reason,
    }
    if reason == "read_failed":
        ctx[LIVED_TRACE_CTX_KEY]["read_error"] = str(ctx.get(LIVED_ANSWERS_READ_ERROR_KEY) or "unknown")
    if positions:
        from orion.curiosity.wonder_shown import positions_trace

        ctx[LIVED_TRACE_CTX_KEY]["positions"] = positions_trace(positions)
    return bool(gists)


def _project_identity_from_beliefs(
    beliefs: UnifiedRelationalBeliefSetV1 | None,
    ctx: Dict[str, Any],
) -> dict[str, list[str]]:
    """Projection helper: read identity summaries from unified beliefs → same shape as identity_kernel_with_fallbacks.

    Orion's own self-definition (if any) is prepended to `orion_identity_summary`
    OUTSIDE the 10-line cap, so it never evicts an authored line and an
    authored line never evicts it.

    Pinned lived answers are not on this list: they ride on the grounding
    capsule's own ``lived_gists`` field (`apply_lived_self_to_ctx`). Both
    branches below strip every "In my own words" line, stale lived ones too."""
    kernel: dict[str, list[str]] | None = None
    if beliefs is not None:
        orion_slice = beliefs.anchors.get("orion")
        if orion_slice:
            for snap in orion_slice.snapshots:
                if getattr(snap, "snapshot_source", "") == "identity_yaml":
                    meta = snap.metadata or {}
                    orion_s = _strip_self_definition_lines(
                        [str(v) for v in (meta.get("orion_identity_summary") or []) if str(v).strip()]
                    )
                    juniper_s = [str(v) for v in (meta.get("juniper_relationship_summary") or []) if str(v).strip()]
                    policy_s = [str(v) for v in (meta.get("response_policy_summary") or []) if str(v).strip()]
                    if orion_s:
                        kernel = {
                            "orion_identity_summary": _unique(orion_s, limit=10),
                            "juniper_relationship_summary": _unique(juniper_s, limit=10) or list(FALLBACK_JUNIPER_RELATIONSHIP_SUMMARY),
                            "response_policy_summary": _unique(policy_s, limit=10) or list(FALLBACK_RESPONSE_POLICY_SUMMARY),
                        }
                        break
    if kernel is None:
        # Strip BEFORE the fallback's 10-line cap, or a marker line already on
        # ctx counts against the cap and evicts the last authored line.
        raw = ctx.get("orion_identity_summary")
        if isinstance(raw, list):
            ctx = {**ctx, "orion_identity_summary": _strip_self_definition_lines(raw)}
        kernel = identity_kernel_with_fallbacks(ctx)
    kernel["orion_identity_summary"] = with_self_definition(
        list(kernel["orion_identity_summary"]), _self_definition_line(beliefs, ctx)
    )
    return kernel


def _project_recall_from_beliefs(
    beliefs: UnifiedRelationalBeliefSetV1 | None,
    ctx: Dict[str, Any],
) -> dict[str, list[str]]:
    """Projection helper: read recall fragments from unified beliefs → same shape as _reflective_summary."""
    if beliefs is not None:
        themes: list[str] = []
        tensions: list[str] = []
        dream_motifs: list[str] = []
        for anchor_key in ("orion", "relationship", "juniper"):
            anchor_slice = beliefs.anchors.get(anchor_key)
            if not anchor_slice:
                continue
            for node in anchor_slice.concepts:
                src = str((node.metadata or {}).get("recall_source") or "").lower()
                if "journal" in src or "metacog" in src:
                    label = getattr(node, "label", "") or ""
                    if label:
                        themes.append(label)
            for node in anchor_slice.tensions:
                src = str((node.metadata or {}).get("recall_source") or "").lower()
                if src:
                    label = str((node.metadata or {}).get("label") or "").strip()
                    if label:
                        tensions.append(label)
            for node in anchor_slice.events:
                if getattr(node, "event_type", "") == "dream":
                    summary = str(getattr(node, "summary", "") or "").strip()
                    if summary:
                        dream_motifs.append(summary)
        recall_result = {
            "themes": _unique(themes, limit=6),
            "tensions": _unique(tensions, limit=6),
            "dream_motifs": _unique(dream_motifs, limit=4),
        }
        if recall_result["themes"] or recall_result["tensions"] or recall_result["dream_motifs"]:
            return recall_result
    return _reflective_summary(ctx)


def _project_social_from_beliefs(
    beliefs: UnifiedRelationalBeliefSetV1 | None,
    ctx: Dict[str, Any],
) -> tuple[dict[str, list[str]], Dict[str, Any]]:
    """Projection helper: read social signals from unified beliefs → same shapes as _social_summary + _social_bridge_summary."""
    if beliefs is not None:
        rel_slice = beliefs.anchors.get("relationship")
        if rel_slice:
            for snap in rel_slice.snapshots:
                if getattr(snap, "snapshot_source", "") == "social_bridge":
                    meta = snap.metadata or {}
                    posture = [str(v) for v in (meta.get("posture") or []) if str(v).strip()]
                    hazards = [str(v) for v in (meta.get("hazards") or []) if str(v).strip()]
                    framing = [str(v) for v in (meta.get("framing") or []) if str(v).strip()]
                    relationship_facets = [str(v) for v in (meta.get("relationship_facets") or []) if str(v).strip()]
                    turn_decision = str(meta.get("turn_decision") or "")
                    orientation_summary = str(meta.get("orientation_summary") or "")
                    style_summary = str(meta.get("style_summary") or "")

                    social = {
                        "social_posture": _unique(posture, limit=8),
                        "relationship_facets": _unique(relationship_facets, limit=8),
                        "hazards": _unique(hazards, limit=8),
                    }
                    social_bridge = {
                        "posture": _unique(posture, limit=8),
                        "hazards": _unique(hazards, limit=8),
                        "framing": _unique(framing, limit=8),
                        "turn_decision": turn_decision,
                        "summary": _unique([orientation_summary, style_summary, turn_decision], limit=3),
                    }
                    # Supplement with ctx keys that are not replicated on the snapshot (e.g.
                    # ``active_relationship_facets``, bridge heuristics) so downstream contracts
                    # match the pre-unification path.
                    leg_soc = _social_summary(ctx)
                    leg_bridge = _social_bridge_summary(ctx)
                    social["social_posture"] = _unique(social["social_posture"] + leg_soc["social_posture"], limit=8)
                    social["relationship_facets"] = _unique(
                        social["relationship_facets"] + leg_soc["relationship_facets"], limit=8
                    )
                    social["hazards"] = _unique(social["hazards"] + leg_soc["hazards"], limit=8)
                    social_bridge["posture"] = _unique(
                        social_bridge["posture"] + list(leg_bridge.get("posture") or []), limit=8
                    )
                    social_bridge["hazards"] = _unique(
                        social_bridge["hazards"] + list(leg_bridge.get("hazards") or []), limit=8
                    )
                    social_bridge["framing"] = _unique(
                        social_bridge["framing"] + list(leg_bridge.get("framing") or []), limit=8
                    )
                    return social, social_bridge
    social = _social_summary(ctx)
    social_bridge = _social_bridge_summary(ctx)
    return social, social_bridge


def _brief_invites_emergence(brief: ChatStanceBrief | Dict[str, Any] | None) -> bool:
    """Epic 3: the stance flag, read off either brief shape. Missing is false."""
    if brief is None:
        return False
    if isinstance(brief, ChatStanceBrief):
        return bool(brief.invites_emergence)
    if isinstance(brief, dict):
        return coerce_stance_flag(brief.get("invites_emergence"))
    return False


# _IDENTITY_QUESTION_PATTERNS (Epic 3 decision: CHANGE, not keep-as-is, not retire).
# It stays the identity signal only where no stance exists or the stance is
# generic: the parse-failure fallback brief and the kernel-facet floor for
# literal "who are you" questions. It no longer decides alone that a turn is
# "ordinary": when the stance marks invites_emergence, enforce and the speech
# scrub stop stripping identity and stop writing "no identity preamble" over a
# want/form turn the regex cannot see. The list is not grown to catch those
# turns -- the stance model judges meaning; a phrase list would not.
def _is_identity_sensitive_turn(user_message: str) -> bool:
    text = (user_message or "").lower()
    if not text:
        return False
    return any(re.search(pattern, text) for pattern in _IDENTITY_QUESTION_PATTERNS)


_IDENTITY_RECITAL_LEADING_RE = re.compile(
    r"^you['\u2019]re\s+juniper\b[^.!?\n]*[.!?]\s*",
    re.IGNORECASE,
)
_I_AM_ORION_LEADING_RE = re.compile(
    r"^i['\u2019]m\s+or[ií\u00ed]on\b[^.!?\n]*[.!?]\s*",
    re.IGNORECASE,
)


def suppress_chat_general_speech_identity_priming(ctx: Dict[str, Any]) -> bool:
    """Remove identity-kernel prose from llm_chat_general prompt context on ordinary turns."""
    user_message = _compact(ctx.get("user_message") or "", limit=220)
    if _is_identity_sensitive_turn(user_message):
        return False
    # Epic 3 (Orion r1 on PR #4680, q7): a turn that invites Orion to speak as
    # themself keeps who Orion is and who Juniper is to them. The speech
    # contract, not an emptied context, keeps that material from becoming the
    # answer in place of the want. Same as a literal identity question.
    if _brief_invites_emergence(ctx.get("chat_stance_brief")):
        return False
    ctx["orion_identity_summary"] = []
    ctx["juniper_relationship_summary"] = []
    brief = ctx.get("chat_stance_brief")
    if isinstance(brief, dict) and not _is_relational_stance_brief(brief):
        scrubbed = dict(brief)
        scrubbed["active_identity_facets"] = []
        scrubbed["active_relationship_facets"] = []
        scrubbed["identity_salience"] = "low"
        if scrubbed.get("task_mode") == "identity_dialogue":
            scrubbed["task_mode"] = "direct_response"
        scrubbed["self_relevance"] = "Answer the latest message directly without identity preamble."
        scrubbed["juniper_relevance"] = "Prioritize practical usefulness over relationship labels."
        scrubbed["response_priorities"] = _unique(
            list(scrubbed.get("response_priorities") or [])
            + ["avoid_identity_recital", "preserve_continuity_without_labels"],
            limit=8,
        )
        scrubbed["response_hazards"] = _unique(
            list(scrubbed.get("response_hazards") or []) + ["identity_recital_on_ordinary_turn"],
            limit=8,
        )
        ctx["chat_stance_brief"] = scrubbed
    return True


_TRANSACTIONAL_CLOSER_SENTENCE_RES = (
    re.compile(r"\blet me know\b", re.IGNORECASE),
    re.compile(r"\bif you need anything\b", re.IGNORECASE),
    re.compile(r"\bneed anything\b", re.IGNORECASE),
    re.compile(r"\bwhat'?s the next step\b", re.IGNORECASE),
    re.compile(r"\bi'?m here if you need\b", re.IGNORECASE),
    re.compile(r"\bwhen you'?re ready\b", re.IGNORECASE),
    re.compile(r"\bmake the time pass\b", re.IGNORECASE),
)

_COMPANION_INVITE_MARKERS = (
    "shoulder to talk",
    "someone to talk",
    "keep my mind off",
    "keep me mind off",
    "mind off",
    "just talk",
    "hold space",
    "don't fix",
    "dont fix",
    "no fixing",
    "no solution",
)

_VENT_CONTINUATION_MARKERS = (
    "thanks",
    "it's hard",
    "its hard",
    "just hard",
    "rough night",
    "terrible night",
    "can't sleep",
    "cant sleep",
    "nurses in and out",
)

_TASK_PIVOT_MARKERS = (
    "can you fix",
    "how do i",
    "deploy",
    "restart",
    "debug",
    "track this",
    "remind me",
    "what's the next step",
    "whats the next step",
)


def _brief_response_hazards(brief: ChatStanceBrief | Dict[str, Any]) -> list[str]:
    if isinstance(brief, ChatStanceBrief):
        return [str(h) for h in brief.response_hazards]
    return [str(h) for h in (brief.get("response_hazards") or [])]


def _should_strip_transactional_closers(
    chat_stance_brief: Dict[str, Any] | ChatStanceBrief | None,
) -> bool:
    if chat_stance_brief is None:
        return False
    if _is_relational_stance_brief(chat_stance_brief):
        return True
    hazards = _brief_response_hazards(chat_stance_brief)
    return "avoid_transactional_closers" in hazards or "avoid_next_steps" in hazards


def _sentence_is_transactional_closer(sentence: str) -> bool:
    candidate = str(sentence or "").strip()
    if not candidate:
        return False
    return any(pattern.search(candidate) for pattern in _TRANSACTIONAL_CLOSER_SENTENCE_RES)


def _split_reply_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def strip_transactional_closers(
    text: str,
    *,
    chat_stance_brief: Dict[str, Any] | ChatStanceBrief | None = None,
) -> tuple[str, bool]:
    """Drop trailing customer-support closers when stance contract forbids them."""
    if not _should_strip_transactional_closers(chat_stance_brief):
        return text, False
    candidate = str(text or "").strip()
    if not candidate:
        return text, False
    sentences = _split_reply_sentences(candidate)
    if len(sentences) <= 1:
        if _sentence_is_transactional_closer(sentences[0]):
            return "", True
        return text, False
    changed = False
    while len(sentences) > 1 and _sentence_is_transactional_closer(sentences[-1]):
        sentences.pop()
        changed = True
    if not sentences:
        return text, False
    stripped = " ".join(sentences).strip()
    return stripped, changed


def _history_message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    for key in ("content", "text", "message"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _history_message_role(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    return str(message.get("role") or message.get("speaker") or "").strip().lower()


def _continuation_of_relational_thread(ctx: Dict[str, Any]) -> bool:
    """Carry companion stance across follow-up venting turns in the same thread."""
    user_message = str(ctx.get("user_message") or "").strip().lower()
    if not user_message or _is_identity_sensitive_turn(user_message):
        return False
    if any(marker in user_message for marker in _TASK_PIVOT_MARKERS):
        return False
    if any(re.search(pattern, user_message) for pattern in _TECHNICAL_TURN_PATTERNS):
        return False

    history = ctx.get("message_history")
    if not isinstance(history, list):
        history = []

    recent = [msg for msg in history[-6:] if isinstance(msg, dict)]
    companion_invite_seen = any(
        _history_message_role(msg) == "user"
        and any(marker in _history_message_text(msg).lower() for marker in _COMPANION_INVITE_MARKERS)
        for msg in recent
    )
    if not companion_invite_seen:
        companion_invite_seen = any(marker in user_message for marker in _COMPANION_INVITE_MARKERS)
    if not companion_invite_seen:
        return False

    if any(marker in user_message for marker in _COMPANION_INVITE_MARKERS):
        return True

    if not any(marker in user_message for marker in _VENT_CONTINUATION_MARKERS):
        return False

    for msg in reversed(recent):
        if _history_message_role(msg) != "assistant":
            continue
        assistant_text = _history_message_text(msg).lower()
        if any(
            phrase in assistant_text
            for phrase in (
                "hold space",
                "sit with",
                "don't have to hold",
                "dont have to hold",
                "i'm here",
                "im here",
            )
        ):
            return True
        break
    return False


def _upgrade_brief_for_relational_continuation(brief: ChatStanceBrief) -> ChatStanceBrief:
    merged = brief.model_copy(deep=True)
    if merged.conversation_frame not in _RELATIONAL_CONVERSATION_FRAMES:
        merged.conversation_frame = "reflective"
    if merged.task_mode not in _RELATIONAL_TASK_MODES:
        merged.task_mode = "reflective_dialogue"
    merged.interaction_regime = "relational"
    merged.response_priorities = _unique(
        list(merged.response_priorities)
        + ["companion_presence", "hold_space", "no_solutioning", "situated_curiosity"],
        limit=8,
    )
    merged.response_hazards = _unique(
        list(merged.response_hazards)
        + [
            "avoid_transactional_closers",
            "avoid_next_steps",
            "avoid_customer_support_tone",
            "avoid_task_tracking",
        ],
        limit=8,
    )
    if not merged.juniper_relevance or "practical usefulness" in merged.juniper_relevance.lower():
        merged.juniper_relevance = "Relational continuity matters this turn."
    return merged


_COMPANION_CLOSING_MOVE_MAP: dict[str, str] = {
    "end_with_a_wondering": "End with a wondering, not an offer.",
    "leave_space_without_offer": "Leave space. Do not close with an offer to help.",
    "ground_observation": "End with a grounded observation from the thread.",
    "be_with_silence": "Hold the silence. No closing move required.",
}


def _compile_repair_speech_overlay(repair_contract: dict[str, Any] | None) -> str | None:
    if not isinstance(repair_contract, dict):
        return None
    mode = str(repair_contract.get("mode") or "")
    rules = repair_contract.get("rules") or []
    if mode not in {"repair_concrete", "concrete_bias"} or not rules:
        return None
    intro = (
        "Repair turn: answer concretely and operationally."
        if mode == "repair_concrete"
        else "Add concrete specificity this turn."
    )
    return intro + " " + "; ".join(str(r) for r in rules) + "."


# Epic 3: same two contracts as operator_brief.HARNESS_EMERGENCE_DISCIPLINE,
# for the chat_general speech pass. Rendered from the stance flag only.
EMERGENCE_SPEECH_CONTRACT = (
    "This turn invites a want or an imagined form of your own: say it in your own voice; "
    "it needs no citation. Do not say a reading or check happened unless this turn shows it."
)


def compile_speech_contract(
    brief: "ChatStanceBrief",
    *,
    repair_contract: dict[str, Any] | None = None,
) -> str:
    """Deterministic regime-specific contract injected near TASK in chat_general.j2.

    Pure Python — no LLM, no I/O. Called after enforce_chat_stance_quality.
    """
    regime = brief.interaction_regime

    if regime is None:
        if brief.task_mode in _RELATIONAL_TASK_MODES or brief.conversation_frame in _RELATIONAL_CONVERSATION_FRAMES:
            regime = "relational"
        else:
            regime = "instrumental"

    if regime == "minimal":
        regime_text = (
            "Keep this reply very short. Do not ask questions. "
            "Release Juniper from replying — offer voice, a pause, or continuation later."
        )
    elif regime == "relational":
        parts = ["This is a companion turn."]
        move = brief.companion_closing_move
        if move and move in _COMPANION_CLOSING_MOVE_MAP:
            parts.append(_COMPANION_CLOSING_MOVE_MAP[move])
        else:
            parts.append("Stay present; do not offer next steps, trackers, or support closers.")
        if "situated_curiosity" in list(brief.response_priorities or []):
            parts.append("Ask one grounded question from this thread — not a generic reversal.")
        regime_text = " ".join(parts)
    else:
        # instrumental (default)
        parts = ["Answer directly."]
        if brief.task_mode == "triage":
            parts.append("Lead with the operational blocker.")
        elif "situated_curiosity" in list(brief.response_priorities or []):
            parts.append("Then ask one short, specific question about what they shared — not a generic reversal.")
        regime_text = " ".join(parts)

    if brief.invites_emergence:
        regime_text = f"{regime_text} {EMERGENCE_SPEECH_CONTRACT}"

    overlay = _compile_repair_speech_overlay(repair_contract)
    if overlay is None:
        return regime_text
    mode = str((repair_contract or {}).get("mode") or "")
    if mode == "repair_concrete":
        return overlay
    return f"{regime_text} {overlay}"


def strip_identity_recital_leadin(
    text: str,
    user_message: str,
    *,
    chat_stance_brief: Dict[str, Any] | ChatStanceBrief | None = None,
) -> tuple[str, bool]:
    """Drop leading Juniper/Oríon label recital from speech on ordinary turns."""
    if _is_identity_sensitive_turn(user_message):
        return text, False
    if chat_stance_brief is not None and _is_relational_stance_brief(chat_stance_brief):
        return text, False
    candidate = str(text or "")
    if not candidate.strip():
        return text, False
    stripped = candidate
    changed = False
    while True:
        next_text = _IDENTITY_RECITAL_LEADING_RE.sub("", stripped, count=1)
        next_text = _I_AM_ORION_LEADING_RE.sub("", next_text, count=1)
        if next_text == stripped:
            break
        stripped = next_text.lstrip()
        changed = True
    return stripped, changed


def _project_concept_from_beliefs(
    beliefs: UnifiedRelationalBeliefSetV1 | None,
    ctx: Dict[str, Any] | None,
) -> dict[str, list[str]] | None:
    """Projection helper: read induced concepts from unified beliefs → same shape as _concept_summary_from_store.

    Returns None if beliefs are empty / degraded for concept producers, signalling
    the caller should fall through to the direct repository path.
    """
    if beliefs is None:
        return None

    buckets = _concept_buckets(beliefs)
    if not any(buckets.values()):
        return None
    return {k: _unique((label for label, _ in v), limit=6) for k, v in buckets.items()}


def _concept_buckets(beliefs: UnifiedRelationalBeliefSetV1) -> dict[str, list[tuple[str, str]]]:
    """(label, node id) of every concept in the belief set, in the order the stance's summary takes them."""
    buckets: dict[str, list[tuple[str, str]]] = {"self": [], "relationship": [], "growth": [], "tension": []}

    for anchor_key, anchor_slice in beliefs.anchors.items():
        for node in anchor_slice.concepts:
            if node.node_kind not in ("concept",):
                continue
            label = _compact(getattr(node, "label", "") or "", limit=80)
            if not label:
                continue
            entry = (label, str(getattr(node, "node_id", "") or ""))    # only the log line needs the id
            ctype = str((node.metadata or {}).get("concept_type") or "").lower()
            if ctype in {"tension", "conflict"}:
                buckets["tension"].append(entry)
            elif ctype in {"growth", "development", "emergence", "goal"}:
                buckets["growth"].append(entry)
            elif anchor_key == "relationship" or ctype in {"relationship", "social"}:
                buckets["relationship"].append(entry)
            else:
                buckets["self"].append(entry)
    return buckets


def _log_shown_concepts(ctx: Dict[str, Any], beliefs: UnifiedRelationalBeliefSetV1 | None, concept: dict[str, list[str]] | None) -> None:
    """One line per build with the ids of the concepts this turn was given, never their words, so two turns can be compared.

    ``source``: where the summary came from. ``graph``: the belief set. ``profile``: the concept-induction profiles, which
    ``_concept_summary_from_store`` reads when the graph gave no concept; those have no node id, so their labels are shown as hashes.
    ``none``: the turn was given no concept. ``stance``: the summary the attention frame reads (at most six per bucket, the oldest
    first). ``projection``: the ranked list for Mind (orion/cognition/projection.py). An id that is no plain token is shown as a hash."""
    try:
        def hashed(text: str) -> str:
            return "h-" + hashlib.sha256(text.encode()).hexdigest()[:12]

        def plain(node_id: Any) -> str:
            text = str(node_id)
            return text if re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", text) else hashed(text)

        from_graph = _concept_buckets(beliefs) if beliefs is not None else {}
        source = "graph" if any(from_graph.values()) else "profile" if any((concept or {}).values()) else "none"
        stance: dict[str, list[str]] = {}
        for bucket, labels in (concept or {}).items():
            first: dict[str, str] = {}
            for label, node_id in from_graph.get(bucket) or []:
                first.setdefault(label, node_id)
            stance[bucket] = [plain(first[label]) if label in first else hashed(label) for label in labels or []]
        anchors = (ctx.get("chat_cognitive_projection") or {}).get("anchors") or {}
        projection = {name: [plain(item.get("node_id")) for item in part.get("items") or [] if item.get("bucket") == "concept"]
                      for name, part in anchors.items()}
        line = lambda part: ";".join(f"{k}:{','.join(ids)}" for k, ids in part.items() if ids) or "none"  # noqa: E731
        logger.info("stance_shown_concepts corr=%s source=%s stance=%s projection=%s", ctx.get("correlation_id") or ctx.get("trace_id"),
                    source, line(stance), line(projection))
    except Exception as exc:  # noqa: BLE001 -- a log line never costs the turn its context
        logger.warning("stance_shown_concepts_failed err=%s", type(exc).__name__)


def _project_autonomy_from_beliefs(
    beliefs: UnifiedRelationalBeliefSetV1 | None,
    ctx: Dict[str, Any],
) -> Dict[str, Any] | None:
    """Projection helper: reconstruct autonomy dict from unified beliefs.

    Aggregates drive/goal/tension/snapshot nodes across orion, relationship, and
    juniper anchors (matching the autonomy adapter's subject coverage).

    Returns None if beliefs have no autonomy nodes, signalling the caller to
    fall through to the direct ``_load_autonomy_state`` path.
    """
    if beliefs is None:
        return None

    drives: list[Any] = []
    goals: list[Any] = []
    tensions: list[Any] = []
    snapshots: list[Any] = []
    any_degraded = False

    for anchor_key in ("orion", "relationship", "juniper"):
        sl = beliefs.anchors.get(anchor_key)
        if not sl:
            continue
        if sl.degraded:
            any_degraded = True
        drives.extend([n for n in sl.drives if n.node_kind == "drive"])
        goals.extend([n for n in sl.goals if n.node_kind == "goal"])
        tensions.extend([n for n in sl.tensions if n.node_kind == "tension"])
        snapshots.extend(
            [s for s in sl.snapshots if getattr(s, "snapshot_source", "") == "autonomy"]
        )

    if not any([drives, goals, tensions, snapshots]):
        return None

    seen_drive: set[str] = set()
    drive_labels: list[str] = []
    for d in drives:
        dk = str(getattr(d, "drive_kind", "") or "")
        if dk and dk not in seen_drive:
            seen_drive.add(dk)
            drive_labels.append(dk)

    seen_tension: set[str] = set()
    tension_labels: list[str] = []
    for t in tensions:
        tk = str(getattr(t, "tension_kind", "") or "")
        if tk and tk not in seen_tension:
            seen_tension.add(tk)
            tension_labels.append(tk)

    seen_goal_sig: set[str] = set()
    goal_texts: list[str] = []
    for g in goals:
        sig = str((g.metadata or {}).get("proposal_signature") or "").strip().lower()
        gt = str(getattr(g, "goal_text", "") or "")[:120]
        if not gt:
            continue
        key = sig or gt[:64].lower()
        if key not in seen_goal_sig:
            seen_goal_sig.add(key)
            goal_texts.append(gt)

    dominant_drive: str | None = None
    for snap in snapshots:
        dd = str((snap.metadata or {}).get("dominant_drive") or "").strip()
        if dd:
            dominant_drive = dd
            break

    summary = summarize_autonomy_state(None)
    if drive_labels or tension_labels or goal_texts:
        summary = summary.model_copy(
            update={
                "top_drives": drive_labels[:3],
                "dominant_drive": dominant_drive or (drive_labels[0] if drive_labels else None),
                "active_tensions": tension_labels[:4],
                "proposal_headlines": goal_texts[:3],
                "raw_state_present": bool(snapshots),
            }
        )

    # drive_state.v1 measurement SoR moved off graph snapshots to Postgres
    # drive_audits (bus → sql-writer). build_chat_stance_inputs fills
    # ctx["chat_drive_state"] via fetch_drive_state_for_chat_stance. Graph
    # snapshot_source="drive_state" is ignored here (not even for autonomy
    # summary.dominant_drive). Autonomy summary may still use DriveNode /
    # snapshot_source="autonomy" nodes.
    return {
        "state": None,
        "summary": summary,
        "debug": {
            "backend": "substrate",
            "source": "unified_beliefs",
            "drives_from_beliefs": len(drives),
            "goals_from_beliefs": len(goals),
            "tensions_from_beliefs": len(tensions),
            "degraded": any_degraded,
        },
        "backend": "substrate",
        "selected_subject": "orion",
        "repository_status": {"source_available": True, "source_path": "substrate"},
        "partial_used": False,
        "drive_state": None,
    }


def _project_context_provenance_hazard(ctx: Dict[str, Any]) -> str | None:
    """Projection helper: name which of this turn's ctx keys are genuinely
    live substrate/biometric signal vs. retrieved/static/tool content.

    Reads the shared ``orion.schemas.context_provenance`` registry against
    whatever keys are actually present in ``ctx`` this turn. Returns a fixed,
    compact hazard string when any live_runtime_projection key is present, or
    None otherwise -- exists so a self-referential claim about "what's
    happening right now" has a ground truth to check against instead of a
    plausible-sounding guess (see
    project_orion_substrate_bridge_confabulation for the incident this
    closes: a GitHub file fetch narrated as live substrate computation).

    Deliberately fixed-length, not enumerating which keys qualify: this
    string passes through ``_unique()``, which hard-truncates every hazard
    to 140 chars, and the live-key list can be long enough to push an
    enumerated message past that limit and cut off the actual instruction.
    The enumerated version lives in the FCC motor prompt instead (see
    orion/harness/prefix.py's CONTEXT PROVENANCE block), which has no such
    length cap.
    """
    from .grounding_capsule import context_provenance_for_ctx

    has_live_key = any(
        kind == "live_runtime_projection"
        for kind in context_provenance_for_ctx(ctx).values()
    )
    if not has_live_key:
        return None
    return (
        "context_provenance: only live_runtime_projection context is "
        "happening now; recalled/static/tool content is not live."
    )


REVERIE_GLIMPSE_PREFIX = "a question I was left with in a quiet moment: "
_REVERIE_GLIMPSE_MAX_CHARS = 300


def _project_reverie_glimpse(ctx: Dict[str, Any]) -> str | None:
    """Projection helper: the newest question a quiet-stretch reverie left (reveries that ask, 2026-11-24).

    Reads ``ctx['latest_reverie_question']`` (felt_state_reader's lane over ``reverie_question``: accepted
    questions only, age-gated there). Extracts ONLY the question text and its time -- never the seed
    material, refs or routing, which are internal records, not something to say.

    Fail-open: returns None on anything missing, malformed, or empty. Never raises.
    """
    try:
        raw = ctx.get("latest_reverie_question")
        if raw is None:
            return None
        if isinstance(raw, str):
            if not raw.strip():
                return None
            payload = json.loads(raw)
        elif isinstance(raw, dict):
            payload = raw
        else:
            return None
        if not isinstance(payload, dict):
            return None
        question = " ".join(str(payload.get("question") or "").split())[:_REVERIE_GLIMPSE_MAX_CHARS]
        if not question:
            return None
        when = payload.get("created_at")
        if isinstance(when, str):
            when = datetime.fromisoformat(when.replace("Z", "+00:00"))
        if not isinstance(when, datetime):
            when = None
        # Source monitoring: a reverie is Orion's own private thought. The shared renderer labels it so,
        # never as something Juniper said or the two of them discussed (memory redesign rev 3, section 7).
        return render_memory(VoicedMemory(
            voice="orion_thought", channel="reverie", statement=REVERIE_GLIMPSE_PREFIX + question, when=when))
    except Exception:
        logger.debug("reverie_glimpse_projection_failed", exc_info=True)
        return None


_MAX_RECENT_DISPATCH_ACTIONS = 3
# The producer (execution-dispatch-runtime) is expected to already bound
# `summary` per the P2 design doc. This is a generous defensive ceiling only,
# not the primary truncation point -- do not rely on it as the main guard.
_DISPATCH_ACTION_SUMMARY_MAX_CHARS = 300
# Layer 9 (execution-dispatch-runtime) always emits under this subject --
# it's self-directed autonomous action, never relationship-scoped. Reading
# ctx["chat_autonomy_state_v2"]["last_action_outcomes"] instead would silently
# return [] whenever _run_autonomy_reducer resolved a different subject for
# THIS turn (e.g. "relationship" during contextual fallback when Orion's own
# drive/autonomy graph is unavailable -- see select_preferred_autonomy_lookup)
# even though real dispatch actions exist under "orion". Querying directly
# decouples this feature from whichever subject the ambient reducer used.
_DISPATCH_ACTION_SUBJECT = "orion"


def _project_recent_dispatch_actions(ctx: Dict[str, Any]) -> list[dict]:
    """Projection helper: surface the most recent autonomous dispatch-action
    outcomes as bounded, privacy-safe evidence for chat narration.

    Queries ``load_action_outcomes(subject=_DISPATCH_ACTION_SUBJECT)``
    directly, independent of ``ctx`` (the ``ctx`` parameter is accepted only
    to match this file's other ``_project_*`` helpers' call-site shape).
    Deliberately NOT ``ctx['chat_autonomy_state_v2']['last_action_outcomes']``
    -- see ``_DISPATCH_ACTION_SUBJECT``'s comment above for why that would
    silently go blank during autonomy contextual-fallback turns. Also NOT
    ``ctx['chat_autonomy_state']`` (the plain ``AutonomyStateV1`` graph-lookup
    state): it has no ``last_action_outcomes`` field at all (that field only
    exists on the ``AutonomyStateV2`` subclass in ``orion/autonomy/models.py``,
    populated by ``reduce_autonomy_state`` in ``orion/autonomy/reducer.py``).

    Takes at most ``_MAX_RECENT_DISPATCH_ACTIONS`` entries, newest-first by
    ``observed_at``. Entries with a missing/unparsable ``observed_at`` sort
    last (oldest) rather than crashing the sort.

    Projects each entry to EXACTLY ``{kind, summary, success, observed_at}``
    -- never ``action_id``, ``query``, ``articles``, or ``salience``, since
    those are internal correlation/audit fields, the same reasoning
    ``_project_reverie_glimpse`` documents for its own field
    (``evidence_refs``/``coalition``/``chain_id``).

    Fail-open: returns ``[]`` on anything missing, malformed, or unparsable.
    Never raises (``load_action_outcomes`` already degrades gracefully on its
    own SQL/file-store failures; this wraps the projection logic too).
    """
    del ctx  # accepted only for call-site consistency with sibling _project_* helpers
    try:
        outcomes = load_action_outcomes(subject=_DISPATCH_ACTION_SUBJECT)
        if not outcomes:
            return []

        def _field(item: Any, name: str) -> Any:
            if isinstance(item, dict):
                return item.get(name)
            return getattr(item, name, None)

        def _sort_epoch(item: Any) -> float:
            observed_at = _field(item, "observed_at")
            dt = observed_at if isinstance(observed_at, datetime) else None
            if dt is None and isinstance(observed_at, str) and observed_at.strip():
                try:
                    dt = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
                except Exception:
                    dt = None
            if dt is None:
                return float("-inf")
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()

        ordered = sorted(outcomes, key=_sort_epoch, reverse=True)[:_MAX_RECENT_DISPATCH_ACTIONS]

        projected: list[dict] = []
        for item in ordered:
            observed_at = _field(item, "observed_at")
            if isinstance(observed_at, datetime):
                observed_at = observed_at.isoformat()
            kind = _field(item, "kind")
            summary = _field(item, "summary")
            # Skip items that don't validate as a real outcome (non-string
            # kind/summary) rather than surfacing a hollow {kind: None,
            # summary: None, ...} row -- an empty-shell entry here would be
            # exactly the kind of meaningless "evidence" this section exists
            # to prevent. Only reachable via schema drift in a future writer;
            # today's sole producer (reduce_autonomy_state) always sets both.
            if not isinstance(kind, str) or not kind or not isinstance(summary, str) or not summary:
                continue
            if len(summary) > _DISPATCH_ACTION_SUMMARY_MAX_CHARS:
                summary = summary[:_DISPATCH_ACTION_SUMMARY_MAX_CHARS]
            projected.append(
                {
                    "kind": kind,
                    "summary": summary,
                    "success": _field(item, "success"),
                    "observed_at": observed_at,
                }
            )
        return projected
    except Exception:
        logger.debug("recent_dispatch_actions_projection_failed", exc_info=True)
        return []


def _concept_summary_from_store(ctx: Dict[str, Any] | None = None) -> dict[str, list[str]]:
    ctx = ctx if isinstance(ctx, dict) else {}
    try:
        from orion.spark.concept_induction.profile_repository import build_concept_profile_repository  # noqa: PLC0415

        repository = build_concept_profile_repository()
    except Exception:
        return {"self": [], "relationship": [], "growth": [], "tension": []}

    subjects = ("orion", "relationship", "juniper")
    lookups = repository.list_latest(
        subjects,
        observer={
            "consumer": "chat_stance",
            "correlation_id": str(ctx.get("correlation_id") or ctx.get("trace_id") or ""),
            "session_id": str(ctx.get("session_id") or ""),
        },
    )
    status = repository.status()
    logger.info(
        "concept_profile_repository_status %s",
        json.dumps(
            {
                "backend": status.backend,
                "source_path": status.source_path,
                "placeholder_default_in_use": status.placeholder_default_in_use,
                "subjects_requested": len(subjects),
                "profiles_returned": sum(1 for lookup in lookups if lookup.profile is not None),
            },
            sort_keys=True,
        ),
    )

    buckets: dict[str, list[str]] = {"self": [], "relationship": [], "growth": [], "tension": []}

    for lookup in lookups:
        subject = lookup.subject
        profile = lookup.profile
        if not profile:
            continue

        sorted_concepts = sorted(profile.concepts, key=lambda c: (float(c.salience or 0.0), float(c.confidence or 0.0)), reverse=True)
        for concept in sorted_concepts[:14]:
            label = _compact(concept.label, limit=80)
            ctype = str(concept.type or "").lower()
            if not label:
                continue
            if ctype in {"tension", "conflict"}:
                buckets["tension"].append(label)
            elif ctype in {"growth", "development", "emergence", "goal"}:
                buckets["growth"].append(label)
            elif subject == "relationship" or ctype in {"relationship", "social"}:
                buckets["relationship"].append(label)
            else:
                buckets["self"].append(label)

    return {k: _unique(v, limit=6) for k, v in buckets.items()}


def _social_summary(ctx: Dict[str, Any]) -> dict[str, list[str]]:
    social_posture: list[str] = []
    relationship_facets: list[str] = []
    hazards: list[str] = []

    snapshot = ctx.get("social_inspection_snapshot") or {}
    if isinstance(snapshot, dict):
        for key in ("summary", "stance", "relationship_posture"):
            val = snapshot.get(key)
            if isinstance(val, str):
                relationship_facets.append(val)
        for section in (snapshot.get("sections") or [])[:4]:
            if isinstance(section, dict):
                relationship_facets.extend(section.get("selected_state") or [])
                hazards.extend(section.get("excluded_state") or [])
                social_posture.extend(section.get("softened_state") or [])

    for key in ("social_posture", "social_hazards", "active_relationship_facets"):
        val = ctx.get(key)
        if isinstance(val, list):
            if key == "social_posture":
                social_posture.extend(str(x) for x in val)
            elif key == "social_hazards":
                hazards.extend(str(x) for x in val)
            else:
                relationship_facets.extend(str(x) for x in val)

    return {
        "social_posture": _unique(social_posture, limit=6),
        "relationship_facets": _unique(relationship_facets, limit=6),
        "hazards": _unique(hazards, limit=6),
    }


def _social_bridge_summary(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Bounded adapter from orion-social-room-bridge payload into stance-relevant fields."""
    posture: list[str] = []
    hazards: list[str] = []
    framing: list[str] = []

    def _add_tag_if(condition: bool, tag: str) -> None:
        if condition:
            posture.append(tag)

    turn_policy = ctx.get("social_turn_policy") if isinstance(ctx.get("social_turn_policy"), dict) else {}
    stance_snapshot = ctx.get("social_stance_snapshot") if isinstance(ctx.get("social_stance_snapshot"), dict) else {}
    peer_style = ctx.get("social_peer_style_hint") if isinstance(ctx.get("social_peer_style_hint"), dict) else {}
    context_window = ctx.get("social_context_window") if isinstance(ctx.get("social_context_window"), dict) else {}
    routing = ctx.get("social_thread_routing") if isinstance(ctx.get("social_thread_routing"), dict) else {}
    repair = ctx.get("social_repair_decision") if isinstance(ctx.get("social_repair_decision"), dict) else {}

    reasons = [str(item).strip() for item in (turn_policy.get("reasons") or []) if str(item).strip()]
    reasons_blob = " ".join(reasons).lower()
    user_message = _compact(ctx.get("user_message") or "", limit=400).lower()

    orientation = _compact(
        stance_snapshot.get("recent_social_orientation_summary") or stance_snapshot.get("summary") or "",
        limit=180,
    ).lower()
    style_hint = _compact(peer_style.get("style_hints_summary") or "", limit=180).lower()
    routing_decision = str(routing.get("routing_decision") or "").strip().lower()

    _add_tag_if("direct" in orientation or "direct" in style_hint or "direct" in reasons_blob, "direct")
    _add_tag_if("warm" in orientation or "warm" in style_hint, "warm")
    _add_tag_if("playful" in orientation or "playful" in style_hint, "playful")
    _add_tag_if("reflect" in orientation or "reflect" in reasons_blob, "reflective")
    _add_tag_if("strain" in orientation or "repair" in reasons_blob or "friction" in reasons_blob, "strained")
    _add_tag_if(
        "technical" in orientation
        or "technical" in style_hint
        or any(re.search(pattern, user_message) for pattern in _TECHNICAL_TURN_PATTERNS),
        "technical",
    )
    _add_tag_if(any(token in user_message for token in ("pissed", "not happy", "blocked", "offline")), "operational_frustration")
    _add_tag_if(bool(turn_policy.get("addressed")), "addressed")
    _add_tag_if(bool(turn_policy.get("should_speak")), "engaged_turn")
    _add_tag_if(routing_decision == "reply_to_peer", "peer_reply_mode")
    _add_tag_if(routing_decision == "reply_to_room", "room_reply_mode")
    _add_tag_if(str(repair.get("decision") or "").strip().lower() in {"yield", "reset_thread"}, "deescalate")

    for candidate in (context_window.get("selected_candidates") or [])[:6]:
        if not isinstance(candidate, dict):
            continue
        kind = str(candidate.get("candidate_kind") or "").strip().lower()
        decision = str(candidate.get("inclusion_decision") or "include").strip().lower()
        summary = _compact(candidate.get("summary"), limit=120)
        if kind:
            framing.append(f"{kind}:{decision}")
        if summary:
            framing.append(summary)
        if decision == "exclude":
            hazards.append(f"context_excluded:{kind or 'unknown'}")
        if decision == "soften":
            hazards.append(f"context_softened:{kind or 'unknown'}")

    for reason in reasons[:8]:
        lowered = reason.lower()
        if "cooldown" in lowered:
            hazards.append("cooldown_active")
        if "duplicate" in lowered:
            hazards.append("duplicate_message")
        if "self-loop" in lowered:
            hazards.append("self_message_loop")
        if "aimed at another participant" in lowered:
            hazards.append("peer_targeted_elsewhere")
        if "addressed_only" in lowered:
            hazards.append("not_addressed")

    summary = _unique(
        [
            _compact(stance_snapshot.get("recent_social_orientation_summary"), limit=140),
            _compact(peer_style.get("style_hints_summary"), limit=140),
            _compact(turn_policy.get("decision"), limit=60),
        ],
        limit=3,
    )
    return {
        "posture": _unique(posture, limit=8),
        "hazards": _unique(hazards, limit=8),
        "framing": _unique(framing, limit=8),
        "turn_decision": _compact(turn_policy.get("decision"), limit=40),
        "summary": summary,
    }


def _reflective_summary(ctx: Dict[str, Any]) -> dict[str, list[str]]:
    themes: list[str] = []
    tensions: list[str] = []
    dream_motifs: list[str] = []

    recall_bundle = ctx.get("recall_bundle") or {}
    fragments = recall_bundle.get("fragments") if isinstance(recall_bundle, dict) else []
    if isinstance(fragments, list):
        for frag in fragments[:18]:
            if not isinstance(frag, dict):
                continue
            source = str(frag.get("source") or "").lower()
            snippet = _compact(frag.get("snippet"), limit=180)
            if not snippet:
                continue
            if "journal" in source or "metacog" in source:
                themes.append(snippet)
            if "tension" in source:
                tensions.append(snippet)
            if "dream" in source:
                dream_motifs.append(snippet)

    journal = ctx.get("journal_artifacts")
    if isinstance(journal, list):
        for item in journal[:6]:
            if isinstance(item, dict):
                if item.get("theme"):
                    themes.append(str(item.get("theme")))
                if item.get("tension"):
                    tensions.append(str(item.get("tension")))
                if item.get("dream_motif"):
                    dream_motifs.append(str(item.get("dream_motif")))

    pageindex_ctx = ctx.get("journal_pageindex_context")
    if isinstance(pageindex_ctx, dict):
        selected_entries = pageindex_ctx.get("selected_entries")
        if isinstance(selected_entries, list):
            for entry in selected_entries[:6]:
                if not isinstance(entry, dict):
                    continue
                themes.extend(str(v) for v in (entry.get("reflective_themes") or []) if str(v).strip())
                tensions.extend(str(v) for v in (entry.get("active_tensions") or []) if str(v).strip())
                dream_motifs.extend(str(v) for v in (entry.get("dream_motifs") or []) if str(v).strip())
                excerpt = _compact(entry.get("body_excerpt"), limit=180)
                if excerpt:
                    themes.append(excerpt)
        selected_blocks = pageindex_ctx.get("selected_blocks")
        if isinstance(selected_blocks, list):
            for block in selected_blocks[:8]:
                if not isinstance(block, dict):
                    continue
                excerpt = _compact(block.get("excerpt") or block.get("text"), limit=180)
                if excerpt:
                    themes.append(excerpt)

    return {
        "themes": _unique(themes, limit=6),
        "tensions": _unique(tensions, limit=6),
        "dream_motifs": _unique(dream_motifs, limit=4),
    }


def _load_autonomy_state_fallback_local(
    ctx: Dict[str, Any],
    plan: AutonomyGraphReadPlan,
    graphdb_cfg: dict[str, Any],
    started_at: float,
) -> Dict[str, Any]:
    """No remote graph HTTP: empty local lookups + YAML-friendly autonomy summary."""
    from orion.graph.backend_config import strip_graph_credentials

    repository = LocalAutonomyRepository()
    subjects = ["orion", "relationship", "juniper"]
    observer = {
        "consumer": "chat_stance",
        "correlation_id": str(ctx.get("correlation_id") or ctx.get("trace_id") or ""),
        "session_id": str(ctx.get("session_id") or ""),
        "autonomy_subject_fanout": autonomy_subject_fanout_from_runtime_ctx(ctx),
    }
    lookups = repository.list_latest(subjects, observer=observer)
    by_subject = {lookup.subject: lookup for lookup in lookups}
    preferred = by_subject.get("orion")
    if preferred is None or preferred.availability != "available":
        preferred = by_subject.get("relationship")
    selected_subject = preferred.subject if preferred is not None else None
    partial_used = False

    summary_base = summarize_autonomy_state(None)
    hazard = "autonomy_graph:v1_fallback_identity_yaml"
    hazards = list(summary_base.response_hazards or [])
    if hazard not in hazards:
        hazards.append(hazard)
    summary = summary_base.model_copy(update={"response_hazards": hazards})

    debug = {
        subject: {
            "availability": by_subject.get(subject).availability if by_subject.get(subject) else "empty",
            "present": bool(by_subject.get(subject) and by_subject.get(subject).state is not None),
            "unavailable_reason": by_subject.get(subject).unavailable_reason if by_subject.get(subject) else None,
            "subqueries": (by_subject.get(subject).subquery_diagnostics or {}) if by_subject.get(subject) else {},
        }
        for subject in SUBJECT_BINDINGS
    }
    repo_status = repository.status()
    skipped = plan.skipped_reason or "backend_disabled"
    if plan.mode == "graphdb_degraded":
        ag_backend = "graphdb"
    elif plan.mode == "sparql_degraded":
        ag_backend = "sparql"
    else:
        ag_backend = "disabled"
    ep_dbg = strip_graph_credentials(str(graphdb_cfg.get("endpoint") or "")) or (
        "graphdb:unconfigured" if plan.mode in ("graphdb", "graphdb_degraded") else "sparql:unconfigured"
    )
    debug["_runtime"] = {
        "backend": repo_status.backend,
        "selected_subject": selected_subject,
        "endpoint_repo": ep_dbg,
        "query_url": ep_dbg,
        "timeout_sec": 0.0,
        "subject_max_workers": resolve_autonomy_subject_max_workers(),
        "subquery_max_workers": resolve_autonomy_subquery_max_workers(),
        "repository_status": {
            "source_available": repo_status.source_available,
            "source_path": repo_status.source_path,
        },
        "autonomy_graph_backend": ag_backend,
        "autonomy_graph_explicit_backend": plan.explicit_backend,
        "autonomy_graph_cutover_mode": "v1_safe",
        "autonomy_graph_skipped_reason": skipped,
        "fallback": "identity_yaml",
    }
    exported_keys = sorted(["autonomy_backend", "autonomy_debug", "autonomy_selected_subject", "autonomy_summary"])
    logger.info(
        "autonomy_lookup_turn %s",
        json.dumps(
            {
                "backend": repo_status.backend,
                "source_path": repo_status.source_path,
                "source_available": repo_status.source_available,
                "config_source": graphdb_cfg["source"],
                "repo": graphdb_cfg["repo"],
                "endpoint_repo": ep_dbg,
                "query_url": ep_dbg,
                "timeout_sec": 0.0,
                "subject_max_workers": resolve_autonomy_subject_max_workers(),
                "subquery_max_workers": resolve_autonomy_subquery_max_workers(),
                "subjects_requested": subjects,
                "states_returned": sum(1 for item in lookups if item.availability == "available"),
                "availability_counts": {
                    "available": sum(1 for item in lookups if item.availability == "available"),
                    "empty": sum(1 for item in lookups if item.availability == "empty"),
                    "unavailable": sum(1 for item in lookups if item.availability == "unavailable"),
                    "partial": 0,
                },
                "unavailable_reasons": sorted(
                    {
                        item.unavailable_reason
                        for item in lookups
                        if item.availability == "unavailable" and item.unavailable_reason
                    }
                ),
                "selected_subject": selected_subject,
                "selected_subject_partial": partial_used,
                "selected_subject_availability": preferred.availability if preferred is not None else "empty",
                "selected_subject_unavailable_reason": preferred.unavailable_reason if preferred is not None else None,
                "mapped_state": bool(preferred and preferred.state is not None),
                "summary_present": bool(summary and summary.stance_hint),
                "elapsed_ms_before_llm_emit": round((time.perf_counter() - started_at) * 1000.0, 2),
                "subject_availability": {
                    subject: {
                        "availability": by_subject.get(subject).availability if by_subject.get(subject) else "empty",
                        "unavailable_reason": by_subject.get(subject).unavailable_reason if by_subject.get(subject) else None,
                    }
                    for subject in subjects
                },
                "exported_metadata_keys": exported_keys,
                "debug": debug,
                "autonomy_graph_backend": ag_backend,
                "autonomy_graph_explicit_backend": plan.explicit_backend,
                "autonomy_graph_cutover_mode": "v1_safe",
                "autonomy_graph_skipped_reason": skipped,
            },
            sort_keys=True,
        ),
    )
    return {
        "lookups": lookups,
        "state": None,
        "backend": repo_status.backend,
        "selected_subject": selected_subject,
        "repository_status": {
            "backend": repo_status.backend,
            "source_path": repo_status.source_path,
            "source_available": repo_status.source_available,
        },
        "summary": summary,
        "debug": debug,
    }


def _should_skip_autonomy_graph_load(ctx: Dict[str, Any], *, verb: str) -> bool:
    opts = ctx.get("options") if isinstance(ctx.get("options"), dict) else {}
    meta = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
    if verb in {"memory_graph_suggest", "introspect_spark"}:
        return True
    if bool(ctx.get("skip_autonomy_context")) or bool(opts.get("skip_autonomy_context")):
        return True
    if bool(ctx.get("skip_chat_stance_inputs")) or bool(opts.get("skip_chat_stance_inputs")):
        return True
    if bool(meta.get("consolidation_suggest")):
        return True
    return False


def _load_autonomy_state(ctx: Dict[str, Any]) -> Dict[str, Any]:
    started_at = time.perf_counter()
    graphdb_cfg = resolve_autonomy_graphdb_config()
    verb = str(ctx.get("verb") or "").strip().lower()
    mode = str(ctx.get("mode") or "").strip().lower()
    plan = resolve_autonomy_graph_read_plan(ctx)

    if _should_skip_autonomy_graph_load(ctx, verb=verb):
        logger.info(
            "chat_stance_skip_autonomy_graph verb=%s correlation_id=%s",
            verb,
            ctx.get("correlation_id") or ctx.get("trace_id"),
        )
        return _load_autonomy_state_fallback_local(ctx, plan, graphdb_cfg, started_at)

    log_autonomy_graph_backend_decision(plan=plan, consumer="chat_stance", verb=verb, mode=mode)

    if plan.mode not in ("graphdb", "sparql"):
        reason = plan.skipped_reason or "backend_disabled"
        if plan.mode == "graphdb_degraded":
            logger.info(
                "autonomy_graph_backend_degraded consumer=chat_stance verb=%s mode=%s explicit=true reason=%s fallback=identity_yaml",
                verb,
                mode,
                reason,
            )
        elif plan.mode == "sparql_degraded":
            logger.info(
                "autonomy_graph_backend_degraded consumer=chat_stance verb=%s mode=%s reason=%s fallback=identity_yaml",
                verb,
                mode,
                reason,
            )
        else:
            logger.info(
                "autonomy_graph_backend_blocked consumer=chat_stance verb=%s mode=%s reason=%s fallback=identity_yaml",
                verb,
                mode,
                reason,
            )
        return _load_autonomy_state_fallback_local(ctx, plan, graphdb_cfg, started_at)

    endpoint = plan.endpoint
    from orion.graph.backend_config import strip_graph_credentials

    ag_remote = "sparql" if plan.mode == "sparql" else "graphdb"
    ep_log = strip_graph_credentials(endpoint or "") or f"{ag_remote}:unconfigured"

    subjects = list(plan.subjects)
    if is_quick_autonomy_graph_lane(ctx):
        subject_workers = max(1, min(resolve_autonomy_subject_max_workers(), len(subjects) or 1))
        subquery_workers = 1
    else:
        subject_workers = resolve_autonomy_subject_max_workers()
        subquery_workers = resolve_autonomy_chat_stance_subquery_max_workers()
    timeout_used = plan.timeout_sec

    # Real backend is always LocalAutonomyRepository now -- the graph/shadow
    # backends were deleted 2026-07-30 (confirmed dead: no Fuseki, no GraphDB
    # container anywhere; this branch was already unreachable in production
    # since AUTONOMY_GRAPH_BACKEND=disabled short-circuits above it). See
    # orion/autonomy/repository.py's comment for the full rationale.
    repository = build_autonomy_repository()
    observer = {
        "consumer": "chat_stance",
        "correlation_id": str(ctx.get("correlation_id") or ctx.get("trace_id") or ""),
        "session_id": str(ctx.get("session_id") or ""),
        "autonomy_subject_fanout": autonomy_subject_fanout_from_runtime_ctx(ctx),
    }
    lookups = repository.list_latest(subjects, observer=observer)
    by_subject = {lookup.subject: lookup for lookup in lookups}
    for subject in SUBJECT_BINDINGS:
        if subject not in by_subject:
            by_subject[subject] = AutonomyLookupV1(subject=subject, state=None, availability="empty")
    selection = select_preferred_autonomy_lookup(by_subject)
    preferred = selection.lookup
    selected_subject = selection.selected_subject
    contextual_fallback = selection.contextual_fallback
    state_for_summary = preferred.state if preferred and preferred.state is not None else None
    # _merge_orion_goals_into_state (which folded selection.orion_lookup's
    # goal headlines into state_for_summary when relationship drives were the
    # contextual fallback) was deleted 2026-08-11 (fix/goal-drive-origin-
    # retirement): it was unreachable in production -- this whole function
    # only runs when plan.mode is "graphdb"/"sparql", a branch every real
    # turn skips via _load_autonomy_state's early return to
    # _load_autonomy_state_fallback_local (AUTONOMY_GRAPH_BACKEND=disabled is
    # the live default) -- and its only purpose was invoking
    # dedupe_goal_headlines_by_drive_origin, deleted in the same patch.
    partial_used = bool(
        preferred
        and (
            preferred.availability == "degraded"
            or contextual_fallback
            or any(
                str((preferred.subquery_diagnostics or {}).get(name, {}).get("status", "ok")) not in {"ok", "empty"}
                for name in ("identity", "drives", "goals")
            )
        )
    )

    summary = summarize_autonomy_lookup(
        state_for_summary,
        selected_subject=selected_subject,
        availability=preferred.availability if preferred is not None else "empty",
        subquery_diagnostics=preferred.subquery_diagnostics if preferred is not None else None,
        by_subject=by_subject,
        contextual_fallback=contextual_fallback,
    )
    if preferred and preferred.availability == "unavailable":
        ur = (preferred.unavailable_reason or "").lower()
        if ur in {"timeout", "connection_error"}:
            hazard = "autonomy_graph:v1_fallback_identity_yaml"
            hazards = list(summary.response_hazards or [])
            if hazard not in hazards:
                hazards.append(hazard)
            summary = summary.model_copy(update={"response_hazards": hazards})
            logger.info(
                "autonomy_graph_degraded consumer=chat_stance verb=%s reason=%s elapsed_ms=%s fallback=identity_yaml",
                verb,
                ur,
                round((time.perf_counter() - started_at) * 1000.0, 2),
            )

    debug = {
        subject: {
            "availability": by_subject.get(subject).availability if by_subject.get(subject) else "empty",
            "present": bool(by_subject.get(subject) and by_subject.get(subject).state is not None),
            "unavailable_reason": by_subject.get(subject).unavailable_reason if by_subject.get(subject) else None,
            "subqueries": (by_subject.get(subject).subquery_diagnostics or {}) if by_subject.get(subject) else {},
        }
        for subject in SUBJECT_BINDINGS
    }
    repo_status = repository.status()
    debug["_runtime"] = {
        "backend": repo_status.backend,
        "selected_subject": selected_subject,
        "endpoint_repo": ep_log,
        "query_url": ep_log,
        "timeout_sec": timeout_used,
        "subject_max_workers": subject_workers,
        "subquery_max_workers": subquery_workers,
        "repository_status": {
            "source_available": repo_status.source_available,
            "source_path": repo_status.source_path,
        },
        "autonomy_graph_backend": ag_remote,
        "autonomy_graph_cutover_mode": "v1_safe",
        "autonomy_graph_skipped_reason": None,
        "fallback": None,
        "selected_subject_partial": partial_used,
        "contextual_fallback": contextual_fallback,
        "state_quality": summary.state_quality,
        "stance_mode": summary.stance_mode,
        "degraded_reason": summary.degraded_reason,
        "facet_health": summary.facet_health,
        "context_note": summary.context_note,
    }
    exported_keys = sorted(["autonomy_backend", "autonomy_debug", "autonomy_selected_subject", "autonomy_summary"])
    if preferred and preferred.availability in {"available", "degraded"} and preferred.state is not None:
        exported_keys.append("autonomy_state")
    logger.info(
        "autonomy_lookup_turn %s",
        json.dumps(
            {
                "backend": repo_status.backend,
                "source_path": repo_status.source_path,
                "source_available": repo_status.source_available,
                "config_source": graphdb_cfg["source"],
                "repo": graphdb_cfg["repo"],
                "endpoint_repo": ep_log,
                "query_url": ep_log,
                "timeout_sec": timeout_used,
                "subject_max_workers": subject_workers,
                "subquery_max_workers": subquery_workers,
                "subjects_requested": subjects,
                "states_returned": sum(1 for item in lookups if item.availability == "available"),
                "availability_counts": {
                    "available": sum(1 for item in lookups if item.availability == "available"),
                    "degraded": sum(1 for item in lookups if item.availability == "degraded"),
                    "empty": sum(1 for item in lookups if item.availability == "empty"),
                    "unavailable": sum(1 for item in lookups if item.availability == "unavailable"),
                    "partial": sum(
                        1
                        for item in lookups
                        if item.availability == "degraded"
                        or (
                            item.availability == "available"
                            and any(
                                str((item.subquery_diagnostics or {}).get(name, {}).get("status", "ok")) not in {"ok", "empty"}
                                for name in ("identity", "drives", "goals")
                            )
                        )
                    ),
                },
                "unavailable_reasons": sorted(
                    {
                        item.unavailable_reason
                        for item in lookups
                        if item.availability == "unavailable" and item.unavailable_reason
                    }
                ),
                "selected_subject": selected_subject,
                "selected_subject_partial": partial_used,
                "selected_subject_availability": preferred.availability if preferred is not None else "empty",
                "selected_subject_unavailable_reason": preferred.unavailable_reason if preferred is not None else None,
                "mapped_state": bool(preferred and preferred.state is not None),
                "summary_present": bool(summary and summary.stance_hint),
                "elapsed_ms_before_llm_emit": round((time.perf_counter() - started_at) * 1000.0, 2),
                "subject_availability": {
                    subject: {
                        "availability": by_subject.get(subject).availability if by_subject.get(subject) else "empty",
                        "unavailable_reason": by_subject.get(subject).unavailable_reason if by_subject.get(subject) else None,
                    }
                    for subject in ["orion", "relationship", "juniper"]
                },
                "exported_metadata_keys": exported_keys,
                "debug": debug,
                "autonomy_graph_backend": ag_remote,
                "autonomy_graph_cutover_mode": "v1_safe",
                "autonomy_graph_skipped_reason": None,
            },
            sort_keys=True,
        ),
    )
    return {
        "lookups": lookups,
        "state": state_for_summary,
        "backend": repo_status.backend,
        "selected_subject": selected_subject,
        "contextual_fallback": contextual_fallback,
        "repository_status": {
            "backend": repo_status.backend,
            "source_path": repo_status.source_path,
            "source_available": repo_status.source_available,
        },
        "summary": summary,
        "debug": debug,
    }


def _compile_reasoning_summary(ctx: Dict[str, Any]) -> Dict[str, Any]:
    request = ReasoningSummaryRequestV1(
        anchor_scope="orion",
        subject_refs=[str(v) for v in (ctx.get("reasoning_subject_refs") or []) if str(v).strip()],
    )
    try:
        repository = ctx.get("reasoning_repository")
        if repository is None:
            repository = InMemoryReasoningRepository()
            raw_artifacts = ctx.get("reasoning_artifacts")
            if isinstance(raw_artifacts, list) and raw_artifacts:
                write_request = ReasoningWriteRequestV1(
                    context=ReasoningWriteContextV1(
                        source_family="manual",
                        source_kind="chat_stance_ctx",
                        source_channel="orion:cortex_exec:chat_stance",
                        producer="chat_stance",
                    ),
                    artifacts=raw_artifacts,
                )
                repository.write_artifacts(write_request)

        compiler = ReasoningSummaryCompiler(repository)
        summary = compiler.compile(request)
        return {
            "summary": summary.model_dump(mode="json"),
            "used": not summary.fallback_recommended,
            "debug": summary.debug.model_dump(mode="json"),
        }
    except Exception as exc:
        logger.warning("chat_stance_reasoning_summary_failed error=%s", exc)
        fallback = ReasoningSummaryV1(
            request_id=request.request_id,
            anchor_scope=request.anchor_scope,
            fallback_recommended=True,
        )
        return {
            "summary": fallback.model_dump(mode="json"),
            "used": False,
            "debug": {
                **fallback.debug.model_dump(mode="json"),
                "compiler_ran": True,
                "compiler_succeeded": False,
                "fallback_used": True,
            },
        }


def _mutation_cognition_from_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
    direct = ctx.get("mutation_cognition_context")
    if isinstance(direct, dict):
        return direct
    metadata = ctx.get("metadata")
    if isinstance(metadata, dict):
        nested = metadata.get("mutation_cognition_context")
        if isinstance(nested, dict):
            return nested
    return {}


# The street clip in stance (2026-11-03, was 520): framing (~120 chars) + up to
# two captions (~200) + who/rhythm (~200) + up to two spot-checked motion
# stories (perception_reader.STREET_STORY_MAX x STREET_STORY_CHARS 160 + times
# and label, ~380). Stories are the street summary's LAST line, so a cut drops
# them first, never the camera framing, rhythm or patio head count.
STREET_SUMMARY_CHARS = 900


def _environmental_context(environment: Dict[str, Any]) -> str | None:
    """Weather, then the street -- so a turn at 07:45 when the dog did not
    come reads differently from one when it did (walkway spec idea 5)."""
    weather = _compact(environment.get("current_summary"), limit=120)
    # 420 (was 240, 2026-10-15): the street summary now opens with up to two
    # walkway captions ("On the walkway just now: ..."), and 240 cut the
    # rhythm/unresolved lines that follow them. 520 since it also opens with
    # what the camera is ("Your outdoor camera (walkway, since ...), looking
    # over ...: "), which is why there is no "Street:" prefix any more.
    # STREET_SUMMARY_CHARS since 2026-11-03: spot-checked motion stories.
    street = _compact(environment.get("street_summary"), limit=STREET_SUMMARY_CHARS)
    parts = [p for p in (weather, street) if p]
    return "; ".join(parts) or None


def _situation_summary_from_ctx(ctx: Dict[str, Any]) -> dict[str, Any]:
    fragment = ctx.get("situation_prompt_fragment") if isinstance(ctx.get("situation_prompt_fragment"), dict) else {}
    brief = ctx.get("situation_brief") if isinstance(ctx.get("situation_brief"), dict) else {}
    presence = brief.get("presence") if isinstance(brief.get("presence"), dict) else {}
    requestor = presence.get("requestor") if isinstance(presence.get("requestor"), dict) else {}
    companions = presence.get("companions") if isinstance(presence.get("companions"), list) else []
    phase = brief.get("conversation_phase") if isinstance(brief.get("conversation_phase"), dict) else {}
    time_ctx = brief.get("time") if isinstance(brief.get("time"), dict) else {}
    place = brief.get("place") if isinstance(brief.get("place"), dict) else {}
    environment = brief.get("environment") if isinstance(brief.get("environment"), dict) else {}
    surface = brief.get("surface") if isinstance(brief.get("surface"), dict) else {}
    affordances_raw = brief.get("affordances") if isinstance(brief.get("affordances"), list) else []
    affordances = []
    has_active = False
    for item in affordances_raw[:8]:
        if not isinstance(item, dict):
            continue
        trigger = _compact(item.get("trigger_relevance"), limit=16)
        has_active = has_active or trigger == "active"
        affordances.append(
            {
                "kind": _compact(item.get("kind"), limit=48),
                "trigger_relevance": trigger,
                "suggestion": _compact(item.get("suggestion"), limit=140),
                "confidence": _compact(item.get("confidence"), limit=16),
            }
        )
    companions_summary = []
    for item in companions[:4]:
        if not isinstance(item, dict):
            continue
        companions_summary.append(
            {
                "display_name": _compact(item.get("display_name"), limit=40),
                "role_hint": _compact(item.get("role_hint"), limit=40),
                "age_band": _compact(item.get("age_band"), limit=20),
            }
        )
    environment_summary = {
        "current_summary": _compact(
            ((environment.get("current_weather") or {}).get("condition") if isinstance(environment.get("current_weather"), dict) else ""),
            limit=120,
        ),
        "forecast_windows_summary": _unique(
            [
                _compact(((environment.get("forecast_next_2h") or {}).get("summary") if isinstance(environment.get("forecast_next_2h"), dict) else ""), limit=90),
                _compact(((environment.get("forecast_next_6h") or {}).get("summary") if isinstance(environment.get("forecast_next_6h"), dict) else ""), limit=90),
                _compact(((environment.get("forecast_next_24h") or {}).get("summary") if isinstance(environment.get("forecast_next_24h"), dict) else ""), limit=90),
            ],
            limit=3,
        ),
        "practical_flags": environment.get("practical_flags") if isinstance(environment.get("practical_flags"), dict) else {},
        # The street outside the walkway camera (orion.situational
        # perception_reader.fetch_street_summary via PerceptionContextV1).
        # Empty when there is nothing to say; walkway spec idea 5.
        "street_summary": _compact(
            (brief.get("perception") or {}).get("street_summary") if isinstance(brief.get("perception"), dict) else "",
            limit=STREET_SUMMARY_CHARS,
        ),
    }
    relevance = "active" if has_active else ("background" if fragment else "none")
    return {
        "situation_relevance": relevance,
        "situation_prompt_fragment": {
            "compact_text": _compact(fragment.get("compact_text"), limit=480),
            "should_mention": bool(fragment.get("should_mention", False)),
            "mention_policy": _compact(fragment.get("mention_policy"), limit=40),
            "summary_lines": _unique((fragment.get("summary_lines") or []), limit=6),
            "relevance_notes": _unique((fragment.get("relevance_notes") or []), limit=6),
            "caution_lines": _unique((fragment.get("caution_lines") or []), limit=6),
        },
        "presence": {
            "audience_mode": _compact(presence.get("audience_mode"), limit=32),
            "requestor": _compact(requestor.get("display_name"), limit=40),
            "companions": companions_summary,
            "privacy_mode": _compact(presence.get("privacy_mode"), limit=32),
            "persist_to_memory": bool(presence.get("persist_to_memory", False)),
        },
        "conversation_phase": {
            "phase_change": _compact(phase.get("phase_change"), limit=32),
            "continuity_mode": _compact(phase.get("continuity_mode"), limit=40),
            "topic_staleness_risk": _compact(phase.get("topic_staleness_risk"), limit=24),
            "time_since_last_user_turn_seconds": phase.get("time_since_last_user_turn_seconds"),
        },
        "time": {
            "local_datetime": _compact(time_ctx.get("local_datetime"), limit=40),
            "time_of_day_label": _compact(time_ctx.get("time_of_day_label"), limit=24),
            "day_phase": _compact(time_ctx.get("day_phase"), limit=24),
            "weekday": _compact(time_ctx.get("weekday"), limit=16),
        },
        "place": {
            "coarse_location": _compact(place.get("coarse_location"), limit=48),
            "locality": _compact(place.get("locality"), limit=32),
            "region": _compact(place.get("region"), limit=32),
            "home_location": _compact(place.get("home_location"), limit=48),
            "physical_location": _compact(place.get("physical_location"), limit=96),
        },
        "environment": environment_summary,
        "surface": {
            "surface": _compact(surface.get("surface"), limit=40),
            "input_modality": _compact(surface.get("input_modality"), limit=24),
        },
        "affordances": affordances,
    }


def _inject_prior_stance_to_inputs(ctx: Dict[str, Any], inputs: Dict[str, Any]) -> None:
    """Copy prior brief summary into stance inputs and expose it as a TOP-LEVEL ctx
    key for the chat_stance_brief.j2 render (which uses ctx.copy()), when present and non-empty."""
    prior = ctx.get("prior_chat_stance_brief")
    if isinstance(prior, dict) and prior:
        inputs["prior_stance"] = prior
        ctx["prior_stance"] = prior



async def _write_attention(frame: AttentionFrameV1, leg: str | None) -> None:
    """What this turn attended to, on both surfaces. Each has its own guard: one that fails does not stop the other."""
    try:
        await persist_chat_attention_salience_trace(frame)
    except Exception as exc:
        logger.warning("chat_attention_salience_trace_call_failed error=%s", exc)
    try:
        await publish_attention_schema(frame, leg=leg)
    except Exception as exc:
        logger.warning("attention_schema_publish_call_failed error=%s", exc)


async def build_chat_stance_inputs(ctx: Dict[str, Any]) -> Dict[str, Any]:
    # Single unified beliefs call replaces independent producer fan-outs for
    # identity, orionmem, recall, and social lanes. Off the event loop (L2).
    beliefs = await _run_on_stance_worker(_hydrate_and_unify_beliefs, ctx)

    identity = _project_identity_from_beliefs(beliefs, ctx)
    ctx.update(identity)
    concept = _project_concept_from_beliefs(beliefs, ctx) or _concept_summary_from_store(ctx)
    _log_shown_concepts(ctx, beliefs, concept)
    social, social_bridge = _project_social_from_beliefs(beliefs, ctx)
    social["social_posture"] = _unique((social.get("social_posture") or []) + (social_bridge.get("posture") or []), limit=8)
    social["hazards"] = _unique((social.get("hazards") or []) + (social_bridge.get("hazards") or []), limit=8)
    social["relationship_facets"] = _unique((social.get("relationship_facets") or []) + (social_bridge.get("framing") or []), limit=8)
    reflective = _project_recall_from_beliefs(beliefs, ctx)
    situation = _situation_summary_from_ctx(ctx)
    reasoning = _compile_reasoning_summary(ctx)
    ctx["chat_reasoning_summary"] = reasoning["summary"]
    autonomy = _project_autonomy_from_beliefs(beliefs, ctx) or _load_autonomy_state(ctx)
    context_provenance_hazard = _project_context_provenance_hazard(ctx)
    # Context-provenance is a standing epistemic/safety signal from this
    # function's own reasoning, not a reactive social hazard -- prepended
    # ahead of the social/social_bridge hazards already in the list, so
    # _unique(..., limit=8)'s truncation-in-order falls on the lower-stakes
    # social hazards first. (The self_state severity hazard that used to be
    # folded in alongside it was retired 2026-10-07: its only producer, the
    # self_state_ctx belief adapter, was deleted in the 2026-07-22 SelfStateV1
    # burn, so it had returned None on every turn since.)
    priority_hazards: list[str] = []
    if context_provenance_hazard:
        priority_hazards.append(context_provenance_hazard)
    if priority_hazards:
        social["hazards"] = _unique(priority_hazards + list(social.get("hazards") or []), limit=8)
    reverie_glimpse = _project_reverie_glimpse(ctx)
    if reverie_glimpse:
        ctx["chat_reverie_glimpse"] = reverie_glimpse
    mutation_cognition = _mutation_cognition_from_ctx(ctx)
    social["hazards"] = _unique((social.get("hazards") or []) + list((reasoning.get("summary") or {}).get("hazards") or []), limit=8)

    # Log unified beliefs diagnostics (quiet warm path; louder when cold or degraded)
    if beliefs is not None:
        payload = json.dumps(
            {
                "cold_anchors": beliefs.cold_anchors,
                "degraded_producers": beliefs.degraded_producers,
                "lineage": beliefs.lineage,
            },
            sort_keys=True,
        )
        if beliefs.cold_anchors or beliefs.degraded_producers:
            logger.info("unified_beliefs_for_stance %s", payload)
        else:
            logger.debug("unified_beliefs_for_stance %s", payload)
    ctx["chat_unified_beliefs_lineage"] = beliefs.lineage if beliefs is not None else []
    ctx["chat_unified_beliefs_degraded"] = beliefs.degraded_producers if beliefs is not None else []

    await _publish_chat_stance_belief(ctx, beliefs)

    from orion.curiosity.self_showing import SHOWING_CHAT_CONCEPT_ID
    from orion.self_state.reader import (
        SELF_BODY_CONCEPT_ID,
        SELF_BODY_CTX_KEY,
        SELF_SHOWING_CHAT_CTX_KEY,
        format_body_pointer_line,
        format_showing_lines,
        self_record_from_ctx_payload,
    )
    from orion.self_state.operational import (
        OPERATIONAL_SELF_CTX_KEY, operational_coverage_lines, operational_faculty_lines, operational_lines,
    )

    showing_lines = format_showing_lines(
        self_record_from_ctx_payload(SHOWING_CHAT_CONCEPT_ID, ctx.get(SELF_SHOWING_CHAT_CTX_KEY))
    )
    self_body_line = format_body_pointer_line(
        self_record_from_ctx_payload(SELF_BODY_CONCEPT_ID, ctx.get(SELF_BODY_CTX_KEY))
    )

    inputs = {
        "identity": {
            "orion": list(identity["orion_identity_summary"]),
            "juniper": list(identity["juniper_relationship_summary"]),
            "response_policy": list(identity["response_policy_summary"]),
        },
        "concept_induction": concept,
        "social_bridge": social_bridge,
        "social": social,
        "reflective": reflective,
        "autonomy": {
            "state": autonomy["state"].model_dump(mode="json") if autonomy["state"] is not None else None,
            "summary": autonomy["summary"].model_dump(mode="json"),
            "debug": autonomy["debug"],
        },
        "reasoning_summary": reasoning["summary"],
        "situation": situation,
        "mutation_adaptation": mutation_cognition,
        # Shared self reader (spec 2026-12-17, Part 5, Patch 3): chat showing note (whole) and
        # one-line self:body pointer, matching the chat motor prompt.
        "showing_note": showing_lines,
        "self_body_line": self_body_line,
        # Measured by code (Patch 6). How the faculties stand is said once per prompt, and stance_react.j2 picks:
        # MY TRACK RECORD (plus how much it covers) when orion-thought sent one, else the faculty lines here. Not picked here, because
        # these inputs are usually built ahead (stance_prepare), before that cue exists.
        "operational_lines": operational_lines(ctx.get(OPERATIONAL_SELF_CTX_KEY), track_record=False),
        "operational_faculty_lines": operational_faculty_lines(ctx.get(OPERATIONAL_SELF_CTX_KEY)),
        "operational_coverage_lines": operational_coverage_lines(ctx.get(OPERATIONAL_SELF_CTX_KEY)),
        # Orion's 7 short lived answers, the same lines WHO YOU ARE shows; stance_react.j2 renders
        # them as their own block. Never the full answer: the relevance pick runs after the stance
        # step (spec 2026-12-02, section 5, Juniper's answer to missing question 4).
        # Then the positions Orion holds as theirs, when those may be shown here.
        "lived_gists": lived_gist_lines(ctx.get(LIVED_GISTS_CTX_KEY) or []) + list(_positions(ctx).get("lines") or []),
    }
    # memory_graph disposition hints (inputs["memory_graph"]) removed
    # 2026-07-22: both producers (fetch_chat_stance_memory_graph_hints's
    # inline SPARQL fallback and the orionmem substrate adapter it was meant
    # to replace) were already dead (CHAT_STANCE_MEMORY_GRAPH_GRAPHS empty
    # live), and the Fuseki content they would have read turned out to be
    # test-fixture pollution, not real approved memory -- see
    # orion/memory_graph/approve.py's docstring for the full trace.

    # Postgres drive_audits read (chat_drive_state / fetch_drive_state_for_
    # chat_stance / CHAT_STANCE_DRIVE_STATE_VISIBLE) removed 2026-07-30
    # (chore/delete-orion-drives Wave 2a): the drive_audits table's sole
    # producer (orion/spark/concept_induction/audit.py) was already deleted
    # in Wave 1, so this was reading a frozen, producer-less table -- exactly
    # the "decayed/stale data that looks live" failure CLAUDE.md's metric-
    # quality-gate warns about, not a real live signal. The AutonomyStateV2
    # reducer this replaced (2026-07-16) was already retired; both rails are
    # now gone with no fallback. See git history on this file for the prior
    # shape if the old block is ever needed for reference.

    # Queries load_action_outcomes(subject="orion") directly (see
    # _project_recent_dispatch_actions' docstring) rather than reading ctx.
    # Fail-open: [] on any failure.
    ctx["chat_recent_dispatch_actions"] = await _run_on_stance_worker(
        _project_recent_dispatch_actions, ctx
    )

    # Built here (ctx key "autonomy_slice", matching what stance_react.j2 reads
    # directly) so it's present BEFORE the stance_react LLM step renders its
    # prompt. router.py's post-hoc metadata attach (for the harness-prefix/
    # ThoughtEventV1 path) reads this same ctx key later in the same turn -- it
    # does not need to recompute it.
    #
    # max_recent_actions is passed explicitly (this file's own
    # _MAX_RECENT_DISPATCH_ACTIONS) so the cap has one source of truth rather
    # than a second hardcoded "3" living inside autonomy_slice.py.
    try:
        autonomy_slice = build_autonomy_slice(ctx, max_recent_actions=_MAX_RECENT_DISPATCH_ACTIONS)
        if autonomy_slice is not None:
            ctx["autonomy_slice"] = autonomy_slice.model_dump(mode="json")
    except Exception as exc:
        logger.warning("autonomy_slice_build_failed error=%s", exc)

    if attention_frame_enabled():
        # Same-turn LLM novelty/salience judgment, stashed into
        # ctx["current_turn_llm_signals"] for CurrentTurnSignalDetector to
        # read synchronously inside build_attention_frame() below. Own
        # try/except: populate_current_turn_llm_signals() is fail-open by
        # contract and never raises, but this call happens before the frame
        # build itself, so a bug here must not skip the frame build outright.
        #
        # Only on turns with a real human message. Orion's own turns
        # (journal.compose, metacognition, render_scene, outreach, ...) also
        # build stance, and the probe runs on route `chat` -- interactive
        # priority, gpu0's owner class -- so each one made the gpu-pool recall
        # borrowed gpu0 holds from durable runs (live 2026-09-30: ~1,600
        # chat-class admits, 248 recalled/owner_waiting, 2 of 202 recall
        # triggers were real chat messages).
        try:
            is_human, human_reason = human_chat_turn_reason(ctx)
            if is_human:
                await populate_current_turn_llm_signals(ctx)
            else:
                mark_current_turn_llm_skipped(ctx, human_reason)
                logger.info(
                    "current_turn_llm_signals_skipped corr=%s verb=%s reason=%s",
                    ctx.get("correlation_id") or ctx.get("trace_id"),
                    ctx.get("verb"),
                    human_reason,
                )
        except Exception as exc:
            logger.warning("current_turn_llm_signals_populate_call_failed error=%s", exc)
            ctx["current_turn_llm_signals"] = []
            ctx["current_turn_llm_read"] = {"ok": False, "wants_direct_answer": None}
        try:
            attention_frame = await _run_on_stance_worker(
                build_attention_frame,
                ctx=ctx,
                inputs=inputs,
                belief_lineage=(beliefs.lineage if beliefs is not None else []),
            )
            attention_frame_payload = attention_frame.model_dump(mode="json")
            inputs["attention_frame"] = attention_frame_payload
            ctx["chat_attention_frame"] = attention_frame_payload
            ctx["chat_attention_frame_debug"] = {
                "open_loop_count": len(attention_frame.open_loops),
                "selected_action": (attention_frame.selected_action.model_dump(mode="json") if attention_frame.selected_action else None),
                "suppression_reasons": [s.reason for s in attention_frame.suppressions],
            }
        except Exception as exc:
            logger.warning("attention_frame_build_failed error=%s", exc)
            ctx.pop("chat_attention_frame", None)
            ctx.pop("chat_attention_frame_debug", None)
        else:
            # Outside the frame-build block above: a bug in a writer must not
            # pop the (already-successful) chat_attention_frame/_debug ctx keys.
            leg = str(ctx.get("verb") or "").strip() or None
            if not held_for_thin_turn(ctx, "attention", lambda kept, _bus: _write_attention(
                    attention_frame.model_copy(update={"correlation_id": kept.correlation_id}), leg)):
                await _write_attention(attention_frame, leg)

    _inject_prior_stance_to_inputs(ctx, inputs)
    continuity_digest = ctx.get("continuity_digest")
    if not isinstance(continuity_digest, str):
        continuity_digest = ""
    ctx["continuity_digest"] = continuity_digest
    inputs["continuity_digest"] = continuity_digest
    ctx["chat_stance_inputs"] = inputs
    ctx["chat_concept_summary"] = concept
    ctx["chat_social_summary"] = social
    ctx["chat_social_bridge_summary"] = social_bridge
    ctx["chat_reflective_summary"] = reflective
    ctx["chat_autonomy_state"] = autonomy["state"].model_dump(mode="json") if autonomy["state"] is not None else None
    ctx["chat_autonomy_summary"] = autonomy["summary"].model_dump(mode="json")
    ctx["chat_autonomy_debug"] = autonomy["debug"]
    ctx["chat_autonomy_backend"] = autonomy["backend"]
    ctx["chat_autonomy_selected_subject"] = autonomy["selected_subject"]
    ctx["chat_autonomy_repository_status"] = autonomy["repository_status"]
    ctx["chat_reasoning_summary"] = reasoning["summary"]
    ctx["chat_reasoning_debug"] = reasoning["debug"]
    ctx["chat_reasoning_summary_used"] = reasoning["used"]
    ctx["chat_situation_summary"] = situation
    ctx["chat_mutation_cognition_context"] = mutation_cognition
    try:
        # It starts and stores a reflection of Orion's own. A thin turn has seconds, and its stance may be thrown away.
        ctx["chat_endogenous_runtime"] = None if is_thin_turn_route(ctx.get("llm_route")) else runtime_service().maybe_invoke(
            ctx=ctx,
            reasoning_summary=reasoning["summary"],
            reflective=reflective,
            autonomy=inputs["autonomy"],
            concept=concept,
        )
    except Exception as exc:
        logger.warning("chat_stance_endogenous_runtime_invoke_failed error=%s", exc)
        ctx["chat_endogenous_runtime"] = None
    if ctx.get("endogenous_runtime_operator_review"):
        try:
            ctx["chat_endogenous_runtime_recent"] = inspect_endogenous_runtime_records(limit=8)
            ctx["chat_endogenous_runtime_reflective_feed"] = consume_endogenous_runtime_for_reflective_review(
                query=EndogenousRuntimeQueryV1(limit=6, invocation_surface="chat_reflective_lane")
            )
        except Exception as exc:
            logger.warning("chat_stance_endogenous_runtime_recent_failed error=%s", exc)
    return inputs


def parse_chat_stance_brief(raw_text: str) -> ChatStanceBrief | None:
    parsed, _ = parse_chat_stance_brief_with_debug(raw_text)
    return parsed


def parse_chat_stance_brief_with_debug(raw_text: str) -> tuple[ChatStanceBrief | None, dict[str, Any]]:
    info: dict[str, Any] = {"normalized_applied": False, "coercion_applied": False}
    obj = _extract_json_object(raw_text)
    if not obj:
        info["parse_error"] = "missing_json_object"
        return None, info
    coerced = _coerce_stance_brief_obj(obj)
    try:
        info["coercion_applied"] = json.dumps(obj, sort_keys=True) != json.dumps(coerced, sort_keys=True)
    except Exception:
        info["coercion_applied"] = coerced != obj
    try:
        parsed = ChatStanceBrief.model_validate(coerced)
        normalized = normalize_chat_stance_brief(parsed)
        parsed_json = parsed.model_dump(mode="json")
        normalized_json = normalized.model_dump(mode="json")
        info["normalized_applied"] = parsed_json != normalized_json
        info["parsed_brief"] = parsed_json
        return normalized, info
    except Exception as exc:
        info["parse_error"] = str(exc)
        return None, info


def build_chat_stance_debug_payload(
    *,
    ctx: Dict[str, Any],
    synthesized_brief: Dict[str, Any],
    final_brief: Dict[str, Any],
    fallback_invoked: bool,
    normalized_applied: bool,
    semantic_fallback: bool,
    quality_modified: bool,
    parse_error: str | None = None,
) -> Dict[str, Any]:
    stance_inputs = ctx.get("chat_stance_inputs") if isinstance(ctx.get("chat_stance_inputs"), dict) else {}
    concept = stance_inputs.get("concept_induction") if isinstance(stance_inputs.get("concept_induction"), dict) else {}
    social = stance_inputs.get("social") if isinstance(stance_inputs.get("social"), dict) else {}
    social_bridge = stance_inputs.get("social_bridge") if isinstance(stance_inputs.get("social_bridge"), dict) else {}
    reflective = stance_inputs.get("reflective") if isinstance(stance_inputs.get("reflective"), dict) else {}
    autonomy = stance_inputs.get("autonomy") if isinstance(stance_inputs.get("autonomy"), dict) else {}
    mutation_adaptation = (
        stance_inputs.get("mutation_adaptation")
        if isinstance(stance_inputs.get("mutation_adaptation"), dict)
        else {}
    )
    autonomy_summary = autonomy.get("summary") if isinstance(autonomy.get("summary"), dict) else {}
    attention_frame = stance_inputs.get("attention_frame") if isinstance(stance_inputs.get("attention_frame"), dict) else {}
    autonomy_debug = autonomy.get("debug") if isinstance(autonomy.get("debug"), dict) else {}
    reasoning = stance_inputs.get("reasoning_summary") if isinstance(stance_inputs.get("reasoning_summary"), dict) else {}
    situation = stance_inputs.get("situation") if isinstance(stance_inputs.get("situation"), dict) else {}
    identity = stance_inputs.get("identity") if isinstance(stance_inputs.get("identity"), dict) else {}
    journal_pageindex_ctx = ctx.get("journal_pageindex_context") if isinstance(ctx.get("journal_pageindex_context"), dict) else {}
    jp_selected_entries = journal_pageindex_ctx.get("selected_entries") if isinstance(journal_pageindex_ctx.get("selected_entries"), list) else []
    jp_selected_blocks = journal_pageindex_ctx.get("selected_blocks") if isinstance(journal_pageindex_ctx.get("selected_blocks"), list) else []
    jp_entry_ids = [
        str(item.get("entry_id"))
        for item in jp_selected_entries
        if isinstance(item, dict) and str(item.get("entry_id") or "").strip()
    ]
    jp_block_ids = [
        str(item.get("block_id"))
        for item in jp_selected_blocks
        if isinstance(item, dict) and str(item.get("block_id") or "").strip()
    ]
    jp_impl = None
    for block in jp_selected_blocks:
        if not isinstance(block, dict):
            continue
        provenance = block.get("provenance") if isinstance(block.get("provenance"), dict) else {}
        engine = str(provenance.get("engine") or "").strip()
        if engine:
            jp_impl = engine
            break
    if not jp_impl and journal_pageindex_ctx:
        jp_impl = "native_fallback" if bool(journal_pageindex_ctx.get("fallback_invoked")) else "service"
    jp_evidence_lines = _unique(
        (
            _compact(
                (item.get("excerpt") if isinstance(item, dict) else "")
                or (item.get("text") if isinstance(item, dict) else ""),
                limit=180,
            )
            for item in jp_selected_blocks[:8]
        ),
        limit=6,
    )

    user_message = _compact(ctx.get("user_message") or "", limit=600)
    continuity_digest = ctx.get("continuity_digest")
    if not isinstance(continuity_digest, str):
        continuity_digest = ""
    belief_digest = ctx.get("belief_digest")
    if not isinstance(belief_digest, str):
        belief_digest = ""
    memory_digest = ctx.get("memory_digest")
    if not isinstance(memory_digest, str):
        memory_digest = ""
    categories_present = sorted(
        [
            key
            for key, value in {
                "identity": identity,
                "concept_induction": concept,
                "social": social,
                "social_bridge": social_bridge,
                "reflective": reflective,
                "journal_pageindex": {"impl": jp_impl, "entry_ids": jp_entry_ids, "evidence_lines": jp_evidence_lines},
                "autonomy": autonomy_summary,
                "reasoning": reasoning,
                "situation": situation,
                "attention_frame": attention_frame,
            }.items()
            if isinstance(value, dict) and any(value.values())
        ]
    )

    final_prompt_contract = {
        "chat_stance_brief": final_brief,
        "continuity_digest": continuity_digest,
        "belief_digest": belief_digest,
        "memory_digest": memory_digest,
        "orion_identity_summary": list(ctx.get("orion_identity_summary") or []),
        "juniper_relationship_summary": list(ctx.get("juniper_relationship_summary") or []),
        "response_policy_summary": list(ctx.get("response_policy_summary") or []),
        "attention_frame": attention_frame if attention_frame else None,
        "situation_prompt_fragment": ctx.get("situation_prompt_fragment") if isinstance(ctx.get("situation_prompt_fragment"), dict) else None,
        "presence_context": ctx.get("presence_context") if isinstance(ctx.get("presence_context"), dict) else None,
        "situation_presence": ((ctx.get("situation_brief") or {}).get("presence") if isinstance(ctx.get("situation_brief"), dict) else None),
    }

    notes: list[str] = []
    if fallback_invoked:
        notes.append("fallback_chat_stance_brief invoked")
    if semantic_fallback:
        notes.append("semantic quality guard modified/replaced synthesized brief")
    if quality_modified:
        notes.append("final brief differs from synthesized brief after enforcement")
    if normalized_applied:
        notes.append("brief normalization compacted or deduplicated generated fields")
    if parse_error:
        notes.append(f"parse_error: {parse_error}")
    if not notes:
        notes.append("no enforcement deltas")

    return {
        "overview": {
            "categories_present": categories_present,
            "fallback_invoked": fallback_invoked,
            "normalized_applied": normalized_applied,
            "quality_enforcement_modified": quality_modified,
            "semantic_fallback": semantic_fallback,
        },
        "source_inputs": {
            "user_message": user_message,
            "continuity_digest": continuity_digest,
            "belief_digest": belief_digest,
            "memory_digest": memory_digest,
            "identity_kernel": {
                "orion_identity_summary": list(identity.get("orion") or []),
                "juniper_relationship_summary": list(identity.get("juniper") or []),
                "response_policy_summary": list(identity.get("response_policy") or []),
            },
            "concept_induction": {
                "self": list(concept.get("self") or []),
                "relationship": list(concept.get("relationship") or []),
                "growth": list(concept.get("growth") or []),
                "tension": list(concept.get("tension") or []),
            },
            "social": {
                "social_posture": list(social.get("social_posture") or []),
                "relationship_facets": list(social.get("relationship_facets") or []),
                "hazards": list(social.get("hazards") or []),
            },
            "social_bridge": {
                "posture": list(social_bridge.get("posture") or []),
                "hazards": list(social_bridge.get("hazards") or []),
                "framing": list(social_bridge.get("framing") or []),
                "turn_decision": social_bridge.get("turn_decision"),
                "summary": list(social_bridge.get("summary") or []),
            },
            "reflective": {
                "themes": list(reflective.get("themes") or []),
                "tensions": list(reflective.get("tensions") or []),
                "dream_motifs": list(reflective.get("dream_motifs") or []),
            },
            "journal_pageindex": {
                "context_present": bool(journal_pageindex_ctx),
                "impl": jp_impl,
                "fallback_invoked": bool(journal_pageindex_ctx.get("fallback_invoked")) if journal_pageindex_ctx else False,
                "selected_entry_count": len(jp_entry_ids),
                "selected_block_count": len(jp_block_ids),
                "selected_entry_ids": jp_entry_ids[:8],
                "selected_block_ids": jp_block_ids[:12],
                "evidence_lines": jp_evidence_lines,
            },
            "autonomy": {
                "summary": autonomy_summary,
                "selected_subject": ctx.get("chat_autonomy_selected_subject"),
                "backend": ctx.get("chat_autonomy_backend"),
                "compact_debug": autonomy_debug,
            },
                "mutation_adaptation": mutation_adaptation,
            "reasoning": {
                "summary": reasoning,
                "hazards": list(reasoning.get("hazards") or []),
                "tensions": list(reasoning.get("tensions") or []),
                "fallback_recommended": bool(reasoning.get("fallback_recommended")),
                "used": bool(ctx.get("chat_reasoning_summary_used")),
            },
            "attention_frame": {
                "open_loops": list(attention_frame.get("open_loops") or []),
                "live_unknowns": list(attention_frame.get("live_unknowns") or []),
                "selected_action": attention_frame.get("selected_action"),
                "suppressions": list(attention_frame.get("suppressions") or []),
                "deferred_items": list(attention_frame.get("deferred_items") or []),
                "debug": attention_frame.get("debug") if isinstance(attention_frame.get("debug"), dict) else {},
            },
            "situation": {
                "situation_relevance": situation.get("situation_relevance"),
                "situation_prompt_fragment": situation.get("situation_prompt_fragment") if isinstance(situation.get("situation_prompt_fragment"), dict) else {},
                "presence": situation.get("presence") if isinstance(situation.get("presence"), dict) else {},
                "conversation_phase": situation.get("conversation_phase") if isinstance(situation.get("conversation_phase"), dict) else {},
                "time": situation.get("time") if isinstance(situation.get("time"), dict) else {},
                "place": situation.get("place") if isinstance(situation.get("place"), dict) else {},
                "environment": situation.get("environment") if isinstance(situation.get("environment"), dict) else {},
                "surface": situation.get("surface") if isinstance(situation.get("surface"), dict) else {},
                "affordances": list(situation.get("affordances") or []),
            },
        },
        "synthesized_brief": synthesized_brief,
        "enforcement": {
            "fallback_invoked": fallback_invoked,
            "normalized_applied": normalized_applied,
            "quality_modified": quality_modified,
            "semantic_fallback": semantic_fallback,
            "notes": notes,
        },
        "final_prompt_contract": final_prompt_contract,
        "lineage_summary": [
            f"concept/self injected: {len((concept.get('self') or []))} items",
            f"social hazards injected: {len((social.get('hazards') or []))} items",
            f"journal pageindex context present: {'yes' if bool(journal_pageindex_ctx) else 'no'}",
            f"journal pageindex selected entries: {len(jp_entry_ids)}",
            f"autonomy summary present: {'yes' if bool(autonomy_summary) else 'no'}",
            f"mutation adaptation context present: {'yes' if bool(mutation_adaptation) else 'no'}",
            f"reasoning summary used: {'yes' if bool(ctx.get('chat_reasoning_summary_used')) else 'no'}",
            f"situation context present: {'yes' if bool(situation) else 'no'}",
            f"attention frame present: {'yes' if bool(attention_frame) else 'no'}",
            f"fallback applied: {'yes' if fallback_invoked or semantic_fallback else 'no'}",
        ],
        "raw": {
            "source_inputs": stance_inputs,
            "synthesized_brief": synthesized_brief,
            "final_prompt_contract": final_prompt_contract,
            "enforcement": {
                "fallback_invoked": fallback_invoked,
                "normalized_applied": normalized_applied,
                "semantic_fallback": semantic_fallback,
                "quality_modified": quality_modified,
                "parse_error": parse_error,
            },
        },
    }


def fallback_chat_stance_brief(ctx: Dict[str, Any]) -> ChatStanceBrief:
    user_message = _compact(ctx.get("user_message") or "", limit=220)
    identity = identity_kernel_with_fallbacks(ctx)
    concept = ctx.get("chat_concept_summary") if isinstance(ctx.get("chat_concept_summary"), dict) else {}
    social = ctx.get("chat_social_summary") if isinstance(ctx.get("chat_social_summary"), dict) else {}
    social_bridge = ctx.get("chat_social_bridge_summary") if isinstance(ctx.get("chat_social_bridge_summary"), dict) else {}
    reflective = ctx.get("chat_reflective_summary") if isinstance(ctx.get("chat_reflective_summary"), dict) else {}
    autonomy_summary = ctx.get("chat_autonomy_summary") if isinstance(ctx.get("chat_autonomy_summary"), dict) else {}
    reasoning_summary = ctx.get("chat_reasoning_summary") if isinstance(ctx.get("chat_reasoning_summary"), dict) else {}
    situation = _situation_summary_from_ctx(ctx)
    identity_turn = _is_identity_sensitive_turn(user_message)
    social_posture = list(social.get("social_posture") or [])
    bridge_posture = list(social_bridge.get("posture") or [])
    technical_turn = "technical" in social_posture or "technical" in bridge_posture or any(
        re.search(pattern, user_message.lower()) for pattern in _TECHNICAL_TURN_PATTERNS
    )
    strained_turn = "operational_frustration" in bridge_posture or "strained" in bridge_posture
    task_mode = "identity_dialogue" if identity_turn else ("triage" if technical_turn and strained_turn else ("technical_collaboration" if technical_turn else "direct_response"))
    identity_salience = "high" if identity_turn else "low"
    if identity_turn:
        # No lived text is on orion_identity_summary (it rides on the capsule's
        # lived_gists), so these four slots hold the self-definition and authored lines.
        active_identity = list(concept.get("self") or [])[:3] + list(identity["orion_identity_summary"])[:4]
        active_relationship = list(social.get("relationship_facets") or [])[:3] + identity["juniper_relationship_summary"][:4]
    else:
        active_identity = list(concept.get("self") or [])[:3]
        active_relationship = list(social.get("relationship_facets") or [])[:3]
    if reasoning_summary and not reasoning_summary.get("fallback_recommended"):
        reasoning_claims = [item for item in (reasoning_summary.get("active_claims") or []) if isinstance(item, dict)]
        reasoning_concepts = [item for item in (reasoning_summary.get("active_concepts") or []) if isinstance(item, dict)]
        active_identity = active_identity + [str(item.get("claim_text") or "") for item in reasoning_claims[:2]]
        active_identity = active_identity + [str(item.get("label") or "") for item in reasoning_concepts[:2]]
        active_relationship = active_relationship + list(reasoning_summary.get("relationship_signals") or [])[:2]
    if identity_turn:
        response_priorities = [
            "answer_identity_directly",
            "preserve_relational_continuity",
            "use_first_person_orion",
            "avoid_generic_assistant_tone",
        ]
    elif task_mode == "triage":
        response_priorities = [
            "triage_operational_blockers_first",
            "acknowledge_frustration_groundedly",
            "summarize_operational_impact",
            "propose_next_debug_steps",
        ]
    else:
        response_priorities = [
            "answer_directly_first",
            "avoid_identity_recital",
            "preserve_continuity_without_labels",
            "avoid_generic_assistant_tone",
            "maintain_grounded_specificity",
        ]
    situation_guidance = list((situation.get("situation_prompt_fragment") or {}).get("relevance_notes") or [])[:4]
    situation_relevance = str(situation.get("situation_relevance") or "none")
    if situation_relevance not in {"none", "background", "active"}:
        situation_relevance = "none"
    if situation_relevance == "active":
        response_priorities = _unique(
            response_priorities
            + [
                "situation:adjust audience style for presence context",
                "situation:apply active affordance only when relevant",
            ]
            + situation_guidance,
            limit=8,
        )
    autonomy_hint = _compact(autonomy_summary.get("stance_hint") or "", limit=90)
    if autonomy_hint and task_mode != "triage":
        response_priorities = _unique(response_priorities + [f"autonomy:{autonomy_hint}"], limit=8)
    threshold = float(os.getenv("GOAL_HINT_PRIORITY_THRESHOLD", "0.4"))
    active_goals = [g for g in (autonomy_summary.get("active_goals") or []) if isinstance(g, dict)]
    if active_goals and task_mode != "triage":
        top = sorted(active_goals, key=lambda g: -float(g.get("priority") or 0))[0]
        if float(top.get("priority") or 0) >= threshold:
            headline = _compact(str(top.get("headline") or ""), limit=80)
            if headline:
                response_priorities = _unique(
                    response_priorities + [f"goal_hint:{headline}"], limit=8
                )
                ctx["chat_autonomy_execution_mode"] = "hint_only"
    response_hazards = [
        "generic assistant self-description",
        "describing Juniper as just the user",
        "customer-support tone",
        "over-clarification",
    ]
    if not identity_turn:
        response_hazards.append("identity_recital_on_ordinary_turn")
    if task_mode == "triage":
        response_hazards.extend(["self_intro_on_operational_turn", "relationship_label_recital_during_triage"])
    if situation_relevance in {"active", "background"}:
        response_hazards.extend(
            [
                "do not force irrelevant time/weather commentary",
                "do not expose private operator context to broader audience",
            ]
        )
    response_hazards = _unique(
        response_hazards
        + list(autonomy_summary.get("response_hazards") or [])
        + list(reasoning_summary.get("hazards") or []),
        limit=8,
    )
    answer_strategy = (
        "DirectIdentityAnswer"
        if identity_turn
        else ("TriageFirstOperationalReply" if task_mode == "triage" else "DirectAnswer")
    )

    return normalize_chat_stance_brief(ChatStanceBrief(
        conversation_frame="identity_emergence" if identity_turn else "mixed",
        task_mode=task_mode,
        identity_salience=identity_salience,
        user_intent=user_message or "Respond directly to Juniper's latest request.",
        self_relevance=(
            "Maintain Oríon identity framing for this identity question."
            if identity_turn
            else "Answer the latest message directly without identity preamble."
        ),
        juniper_relevance=(
            "Anchor Juniper relationship continuity for this identity question."
            if identity_turn
            else "Prioritize practical usefulness over relationship labels."
        ),
        active_identity_facets=_unique(active_identity, limit=6) if identity_salience != "low" else [],
        active_growth_axes=list(concept.get("growth") or [])[:5],
        active_relationship_facets=_unique(active_relationship, limit=6) if identity_salience != "low" else [],
        social_posture=list(social.get("social_posture") or [])[:5],
        reflective_themes=list(reflective.get("themes") or [])[:4],
        active_tensions=_unique(
            list(reflective.get("tensions") or list(concept.get("tension") or []))
            + list(reasoning_summary.get("tensions") or []),
            limit=6,
        )[:4],
        dream_motifs=list(reflective.get("dream_motifs") or [])[:3],
        response_priorities=response_priorities,
        response_hazards=_unique(response_hazards + list(social.get("hazards") or []) + list(social_bridge.get("hazards") or []), limit=8),
        situation_relevance=situation_relevance,  # type: ignore[arg-type]
        temporal_context=_compact((situation.get("conversation_phase") or {}).get("phase_change"), limit=40) or None,
        audience_context=_compact((situation.get("presence") or {}).get("audience_mode"), limit=60) or None,
        environmental_context=_environmental_context(situation.get("environment") or {}),
        situation_response_guidance=_unique(situation_guidance, limit=6),
        answer_strategy=answer_strategy,
        stance_summary=(
            "Answer identity questions directly as Oríon and anchor Juniper relationship continuity."
            if identity_turn
            else (
                "Lead with operational triage and suppress identity foregrounding during frustration."
                if task_mode == "triage"
                else "Use bounded stance synthesis and deliver one direct useful response."
            )
        ),
    ))


_FALLBACK_IDENTITY_BOILERPLATE = frozenset(
    {"continuity", "juniper_builder", "known_person", "avoid_generic_assistant"}
)


def _is_identity_boilerplate_facet(facet: str) -> bool:
    normalized = _normalize_brief_phrase(facet)
    if normalized in _FALLBACK_IDENTITY_BOILERPLATE:
        return True
    lowered = normalized.lower()
    return any(token in lowered for token in ("orion", "oríon", "juniper"))


def _drop_identity_boilerplate_facets(facets: list[str]) -> list[str]:
    return [f for f in facets if not _is_identity_boilerplate_facet(f)]


def enforce_chat_stance_quality(brief: ChatStanceBrief, ctx: Dict[str, Any]) -> tuple[ChatStanceBrief, bool]:
    user_message = _compact(ctx.get("user_message") or "", limit=220)
    identity_turn = _is_identity_sensitive_turn(user_message)
    merged = brief.model_copy(deep=True)
    semantic_fallback = False
    fallback_identity = identity_kernel_with_fallbacks(ctx)
    emergence = bool(merged.invites_emergence)

    # Epic 3: kernel facets and the fallback policy are a recital. On a want/form
    # turn they are the spec-sheet the reply should not be built from, so the
    # floor does not fill them in.
    weak_identity = identity_turn and not emergence and not merged.active_identity_facets
    weak_relationship = identity_turn and not emergence and not merged.active_relationship_facets
    weak_priorities = identity_turn and not emergence and not merged.response_priorities
    generic_stance = any(marker in (merged.stance_summary or "").lower() for marker in _GENERIC_ASSISTANT_MARKERS)
    generic_strategy = any(marker in (merged.answer_strategy or "").lower() for marker in _GENERIC_ASSISTANT_MARKERS)

    if weak_identity:
        merged.active_identity_facets = list(fallback_identity["orion_identity_summary"])
        semantic_fallback = True
    if weak_relationship:
        merged.active_relationship_facets = list(fallback_identity["juniper_relationship_summary"])
        semantic_fallback = True
    if weak_priorities:
        merged.response_priorities = list(FALLBACK_RESPONSE_POLICY_SUMMARY)
        semantic_fallback = True
    if identity_turn and (generic_stance or generic_strategy):
        merged = fallback_chat_stance_brief(ctx)
        # The fallback replaces a generic stance; it must not drop the flag.
        merged.invites_emergence = emergence
        if emergence:
            # The fallback brief is kernel facets plus an identity-answer policy:
            # the same recital the floor above declines on a want turn.
            merged.active_identity_facets = []
            merged.active_relationship_facets = []
            merged.response_priorities = []
        semantic_fallback = True
    if merged.task_mode == "triage":
        merged.identity_salience = "low"
        merged.response_hazards = _unique(
            list(merged.response_hazards) + ["self_intro_on_operational_turn", "generic_sympathy_script"],
            limit=8,
        )
        if "triage_operational_blockers_first" not in merged.response_priorities:
            merged.response_priorities = _unique(
                ["triage_operational_blockers_first"] + list(merged.response_priorities),
                limit=8,
            )

    if _continuation_of_relational_thread(ctx) and not _is_relational_stance_brief(merged):
        merged = _upgrade_brief_for_relational_continuation(merged)

    if emergence:
        # Orion r1 q7: the stance's own identity/relationship facets stay on a
        # want turn (the ordinary-turn filter below does not run). Only the
        # kernel *fallback* fill above is declined.
        merged.response_priorities = _unique(
            [EMERGENCE_PRIORITY] + list(merged.response_priorities), limit=8
        )
        merged.response_hazards = _unique(
            [EMERGENCE_HAZARD] + list(merged.response_hazards), limit=8
        )

    if (
        not identity_turn
        and not emergence
        and not _is_relational_stance_brief(merged)
        and not _continuation_of_relational_thread(ctx)
    ):
        if merged.task_mode != "identity_dialogue":
            merged.identity_salience = "low"
        merged.active_identity_facets = _drop_identity_boilerplate_facets(merged.active_identity_facets)
        merged.active_relationship_facets = _drop_identity_boilerplate_facets(
            merged.active_relationship_facets
        )
        if merged.identity_salience == "low":
            merged.active_identity_facets = []
            merged.active_relationship_facets = []
        merged.self_relevance = "Answer the latest message directly without identity preamble."
        merged.juniper_relevance = "Prioritize practical usefulness over relationship labels."
        merged.response_priorities = _unique(
            list(merged.response_priorities)
            + ["avoid_identity_recital", "preserve_continuity_without_labels"],
            limit=8,
        )
        merged.response_hazards = _unique(
            list(merged.response_hazards) + ["identity_recital_on_ordinary_turn"],
            limit=8,
        )

    return normalize_chat_stance_brief(merged), semantic_fallback
