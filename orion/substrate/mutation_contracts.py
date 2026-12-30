from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from orion.core.schemas.substrate_mutation import MutationClassV1, MutationPatchV1, MutationRiskTierV1


@dataclass(frozen=True)
class MutationClassContract:
    mutation_class: MutationClassV1
    allowed_targets: tuple[str, ...]
    allowed_fields: tuple[str, ...]
    bounds: dict[str, tuple[float, float]]
    risk_tier: MutationRiskTierV1
    required_evidence_types: tuple[str, ...]
    trial_method: str
    evaluation_metrics: tuple[str, ...]
    auto_promote_default: bool = False
    # Per-metric pass floor; metrics not listed pass at >= 0.0 (metric_passed's
    # default). A strictly-positive floor stops "exactly zero evidence" passing.
    metric_minimums: dict[str, float] = field(default_factory=dict)


# Target surfaces whose mutation is parked -- proposals for them are refused
# unconditionally and their evidence is not even collected. Single source of
# truth: mutation_proposals.py derives its parked mutation-class set from
# this via SURFACE_TO_CLASS, mutation_detectors.py filters signals against it
# directly, and services/orion-hub/scripts/api_routes.py's signal-intake
# health check uses it (via mutation_detectors.PARKED_TELEMETRY_ZONES) to
# avoid reporting a cycle "healthy" when every matched row can only ever
# produce a parked-surface signal. Changing this one set re-derives all three.
#
# "routing" (chat_reflective_lane_threshold) was parked here 2026-09-03, then
# retired outright 2026-09-05 once live traffic confirmed it wasn't just
# under-evidenced but structurally unreachable (see mutation_proposals.py's
# retirement note, and this change's PR description). Nothing is currently
# parked -- an empty set is the correct, expected state, not a placeholder.
PARKED_TARGET_SURFACES: frozenset[str] = frozenset()

# Mutation classes that must never be decided/auto-promoted/applied for
# real, no matter how a proposal for them reached the store. This is a
# DIFFERENT gate than PARKED_TARGET_SURFACES above: that one only stops
# `plan_for_pressure()` (mutation_proposals.py) from ever CREATING a new
# "routing" proposal through the normal detector -> pressure -> factory
# path. It does nothing for a proposal that reaches the store any other
# way -- a hand-built one from `build_placeholder_routing_proposal()`
# (kept alive for historical inspection, see CONTRACTS below), a replayed
# historical row, or a direct `SubstrateMutationStore.add_proposal()` call.
# Review-confirmed 2026-09-05: without this, `mutation_decision.py`'s
# `DecisionPolicy.auto_promote_allowlist` and `mutation_apply.py`'s
# `PatchApplier.apply()` would both still happily decide and *actually
# write* `chat_reflective_lane_threshold` for a `routing_threshold_patch`
# proposal that bypassed proposal-creation-time refusal -- the "no surface
# currently has live apply" claim this change makes elsewhere was not
# backed by a real code-level gate until this set existed. Checked in both
# `DecisionEngine.decide()` and `PatchApplier.apply()` (defense in depth,
# same pattern PR #2088 already used for the rollback-cooldown gate).
#
# "graph_consolidation_param_patch" retired 2026-10-16 (rung 6 rebuild). Live
# for 6 weeks it adopted nothing: its evidence was "a graph review ran"
# (normal operation, re-read every 30 s tick with no cursor -> ~65k signals a
# day from ~30 real reviews), its patch was one hardcoded constant, its trial
# needed reviews that resolve (0 of 300+ in 10 days did), and even an adoption
# only staged a profile nobody activates. 930 proposals, 930 rejections in the
# week before retirement. Its replacement as rung 6's live class was
# prediction_expectation_patch.
#
# "prediction_expectation_patch" retired 2026-11-03 (the rung 6 expectation
# tuner, PR #2715). It tuned the smoothing rate and variance floor of the
# execution/chat/street-handoff surprise readings. 16 proposals, 1 adoption
# (execution alpha 0.2 -> 0.05, 2026-10-26), 15 rejections; the raw reading it
# learned from was mostly zeros. Its producer (prediction_expectation_tuner.py),
# assessor (prediction_expectation.py), trial evaluator, apply branch and
# control-surface accessors are deleted; the runtime scores with its
# calibrated constants again. The literal stays in MutationClassV1 and the
# contract below stays so the stored historical proposals still parse and
# display. Successor: the self-monitor organ (design PR #2827).
#
# "field_topology_weight_patch" retired 2026-12-30 (issue #3291). Its producer
# compared the daily causal geometry snapshot with the designed field topology,
# but the snapshot's channel names never match a topology channel, so it made 0
# proposals. The producer, its learned-weight store, the diffusion overlay and
# the Hub routes are deleted. No stored row has this class, so unlike the
# classes above it keeps no contract below.
RETIRED_MUTATION_CLASSES: frozenset[str] = frozenset(
    {
        "routing_threshold_patch",
        "graph_consolidation_param_patch",
        "prediction_expectation_patch",
        "field_topology_weight_patch",
    }
)

# Single shared reason string for "routing" specifically, for the Hub
# endpoints/injected-cognition-context callers that report on it
# (services/orion-hub/scripts/api_routes.py, mutation_cognition_context.py).
# One canonical constant so the two API responses describing the same
# retired surface can't independently drift.
ROUTING_TARGET_RETIRED_REASON = "routing_target_retired_2026_09_05"


CONTRACTS: dict[MutationClassV1, MutationClassContract] = {
    "routing_threshold_patch": MutationClassContract(
        # Retired 2026-09-05 (was parked 2026-09-03) -- confirmed
        # unreachable, see PARKED_TARGET_SURFACES' comment above and this
        # change's PR description. Kept here, unlike a merely-parked class,
        # because this dict defines a mutation_class's *shape* (fields,
        # bounds, evaluation_metrics), which the 147 historical proposal
        # rows already in Postgres still need for scoring/trial-replay/
        # display (ClassSpecificScorer.evaluate(), SubstrateTrialRunner,
        # the orion-hub replay-inspection endpoint) -- deleting the entry
        # broke those with a bare KeyError, confirmed live by this
        # change's own test run. The actual "can this ever be decided/
        # applied for real again" gate is `RETIRED_MUTATION_CLASSES` above,
        # not this contract's presence or absence.
        mutation_class="routing_threshold_patch",
        allowed_targets=("routing",),
        allowed_fields=("chat_reflective_lane_threshold", "autonomy_route_threshold"),
        bounds={
            "chat_reflective_lane_threshold": (0.0, 1.0),
            "autonomy_route_threshold": (0.0, 1.0),
        },
        risk_tier="low",
        required_evidence_types=("telemetry:runtime_outcome", "telemetry:route_selection"),
        trial_method="replay_route_comparison",
        evaluation_metrics=("success_rate_delta", "latency_ms_delta"),
        auto_promote_default=True,
    ),
    "recall_weighting_patch": MutationClassContract(
        mutation_class="recall_weighting_patch",
        allowed_targets=("recall",),
        allowed_fields=("semantic_weight", "episodic_weight", "recency_weight"),
        bounds={"semantic_weight": (0.0, 1.0), "episodic_weight": (0.0, 1.0), "recency_weight": (0.0, 1.0)},
        risk_tier="low",
        required_evidence_types=("telemetry:recall_miss", "telemetry:retrieval_quality"),
        trial_method="replay_recall_comparison",
        evaluation_metrics=("retrieval_quality_delta", "hallucination_rate_delta"),
        auto_promote_default=True,
    ),
    "recall_strategy_profile_candidate": MutationClassContract(
        mutation_class="recall_strategy_profile_candidate",
        allowed_targets=("recall_strategy",),
        allowed_fields=(
            "failure_category",
            "v1_v2_comparison_evidence",
            "anchor_plan_summary",
            "selected_evidence_cards",
            "contributing_recall_evidence_history",
            "recall_strategy_readiness",
            "suggested_operator_action",
            "why_v2_may_improve",
            "not_applied_status",
            "shadow_only_status",
        ),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:recall_miss", "telemetry:recall_compare"),
        trial_method="operator_review_only",
        evaluation_metrics=(),
        auto_promote_default=False,
    ),
    "recall_anchor_policy_candidate": MutationClassContract(
        mutation_class="recall_anchor_policy_candidate",
        allowed_targets=("recall_anchor_policy",),
        allowed_fields=(
            "failure_category",
            "v1_v2_comparison_evidence",
            "anchor_plan_summary",
            "selected_evidence_cards",
            "contributing_recall_evidence_history",
            "recall_strategy_readiness",
            "suggested_operator_action",
            "why_v2_may_improve",
            "not_applied_status",
            "shadow_only_status",
        ),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:missing_exact_anchor", "telemetry:recall_compare"),
        trial_method="operator_review_only",
        evaluation_metrics=(),
        auto_promote_default=False,
    ),
    "recall_page_index_profile_candidate": MutationClassContract(
        mutation_class="recall_page_index_profile_candidate",
        allowed_targets=("recall_page_index_profile",),
        allowed_fields=(
            "failure_category",
            "v1_v2_comparison_evidence",
            "anchor_plan_summary",
            "selected_evidence_cards",
            "contributing_recall_evidence_history",
            "recall_strategy_readiness",
            "suggested_operator_action",
            "why_v2_may_improve",
            "not_applied_status",
            "shadow_only_status",
        ),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:page_index_gap", "telemetry:recall_compare"),
        trial_method="operator_review_only",
        evaluation_metrics=(),
        auto_promote_default=False,
    ),
    "recall_graph_expansion_policy_candidate": MutationClassContract(
        mutation_class="recall_graph_expansion_policy_candidate",
        allowed_targets=("recall_graph_expansion_policy",),
        allowed_fields=(
            "failure_category",
            "v1_v2_comparison_evidence",
            "anchor_plan_summary",
            "selected_evidence_cards",
            "contributing_recall_evidence_history",
            "recall_strategy_readiness",
            "suggested_operator_action",
            "why_v2_may_improve",
            "not_applied_status",
            "shadow_only_status",
        ),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:semantic_neighbor", "telemetry:recall_compare"),
        trial_method="operator_review_only",
        evaluation_metrics=(),
        auto_promote_default=False,
    ),
    "graph_consolidation_param_patch": MutationClassContract(
        mutation_class="graph_consolidation_param_patch",
        allowed_targets=("graph_consolidation",),
        allowed_fields=("query_limit_nodes", "query_limit_edges", "normal_revisit_seconds"),
        bounds={"query_limit_nodes": (8, 256), "query_limit_edges": (16, 512), "normal_revisit_seconds": (300, 172800)},
        risk_tier="medium",
        required_evidence_types=("telemetry:review_churn", "telemetry:queue_stall"),
        trial_method="replay_consolidation_comparison",
        evaluation_metrics=("queue_resolution_delta", "requeue_rate_delta"),
        auto_promote_default=True,
    ),
    # Retired 2026-11-03 (RETIRED_MUTATION_CLASSES above). Kept, like
    # routing_threshold_patch's entry, only so the stored historical
    # proposals still score and display; nothing can decide or apply it.
    # Was rung 6 (2026-10-16): Orion revised how surprised they expect to be,
    # per EWMA-scored prediction-error domain. target_ref is the domain.
    "prediction_expectation_patch": MutationClassContract(
        mutation_class="prediction_expectation_patch",
        allowed_targets=("execution", "chat", "street_handoff"),
        allowed_fields=("alpha", "min_variance"),
        bounds={"alpha": (0.01, 0.6), "min_variance": (1e-13, 0.03)},
        risk_tier="low",
        required_evidence_types=("telemetry:prediction_raw_reading",),
        trial_method="replay_log_score_holdout",
        # Lower confidence bound of the paired per-reading log-score gain on
        # readings the candidate was not chosen on. > 0 means "better with
        # ~95% confidence", not "better on average by any sliver".
        # And the mean gain had to be worth a live change.
        evaluation_metrics=("holdout_log_score_gain_lower_bound", "holdout_log_score_gain_mean"),
        metric_minimums={"holdout_log_score_gain_lower_bound": 1e-9, "holdout_log_score_gain_mean": 0.01},
        auto_promote_default=True,
    ),
    "approved_prompt_profile_variant_promotion": MutationClassContract(
        mutation_class="approved_prompt_profile_variant_promotion",
        allowed_targets=("prompt_profile",),
        allowed_fields=("profile_variant_id",),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:quality_score", "telemetry:operator_approval"),
        trial_method="replay_prompt_profile_comparison",
        evaluation_metrics=("quality_score_delta", "safety_incident_delta"),
        auto_promote_default=False,
    ),
    "cognitive_contradiction_reconciliation": MutationClassContract(
        mutation_class="cognitive_contradiction_reconciliation",
        allowed_targets=("cognitive_contradiction_reconciliation",),
        allowed_fields=("pressure_kind", "affected_surface", "suggested_operator_action", "blast_radius", "reversible_recommendation", "not_applied_status"),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:contradiction", "telemetry:lineage"),
        trial_method="operator_review_only",
        evaluation_metrics=("operator_acceptance_rate",),
        auto_promote_default=False,
    ),
    "cognitive_identity_continuity_adjustment": MutationClassContract(
        mutation_class="cognitive_identity_continuity_adjustment",
        allowed_targets=("cognitive_identity_continuity_adjustment",),
        allowed_fields=("pressure_kind", "affected_surface", "suggested_operator_action", "blast_radius", "reversible_recommendation", "not_applied_status"),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:identity_continuity", "telemetry:memory"),
        trial_method="operator_review_only",
        evaluation_metrics=("operator_acceptance_rate",),
        auto_promote_default=False,
    ),
    "cognitive_stance_continuity_adjustment": MutationClassContract(
        mutation_class="cognitive_stance_continuity_adjustment",
        allowed_targets=("cognitive_stance_continuity_adjustment",),
        allowed_fields=("pressure_kind", "affected_surface", "suggested_operator_action", "blast_radius", "reversible_recommendation", "not_applied_status"),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:stance_drift",),
        trial_method="operator_review_only",
        evaluation_metrics=("operator_acceptance_rate",),
        auto_promote_default=False,
    ),
    "cognitive_social_continuity_repair": MutationClassContract(
        mutation_class="cognitive_social_continuity_repair",
        allowed_targets=("cognitive_social_continuity_repair",),
        allowed_fields=("pressure_kind", "affected_surface", "suggested_operator_action", "blast_radius", "reversible_recommendation", "not_applied_status"),
        bounds={},
        risk_tier="medium",
        required_evidence_types=("telemetry:social_continuity",),
        trial_method="operator_review_only",
        evaluation_metrics=("operator_acceptance_rate",),
        auto_promote_default=False,
    ),
}


def contract_for(mutation_class: MutationClassV1) -> MutationClassContract:
    return CONTRACTS[mutation_class]


def validate_patch(patch: MutationPatchV1) -> list[str]:
    contract = contract_for(patch.mutation_class)
    warnings: list[str] = []
    if patch.target_ref not in contract.allowed_targets:
        warnings.append("target_ref_not_allowed")
    for field, value in patch.patch.items():
        if field not in contract.allowed_fields:
            warnings.append(f"field_not_allowed:{field}")
            continue
        bound = contract.bounds.get(field)
        if bound is not None and isinstance(value, (int, float)):
            lo, hi = bound
            if float(value) < lo or float(value) > hi:
                warnings.append(f"field_out_of_bounds:{field}")
    if not patch.rollback_payload:
        warnings.append("rollback_payload_required")
    return warnings


def metric_passed(metrics: dict[str, float], key: str, minimum: float = 0.0) -> bool:
    value: Any = metrics.get(key)
    if not isinstance(value, (int, float)):
        return False
    return float(value) >= minimum
