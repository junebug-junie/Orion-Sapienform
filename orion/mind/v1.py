"""Orion Mind wire contracts (Pydantic only)."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.mind.synthesis_v1 import (
    ActiveCognitiveFrontierV1,
    MindStanceHandoffV1,
    SemanticSynthesisV1,
)

MindTriggerV1 = Literal["user_turn", "scheduled", "operator", "replay"]
TrustLevelV1 = Literal["low", "med", "high"]
HypothesisTagV1 = Literal["assumption", "hypothesis", "simulation_result"]
MergePolicyV1 = Literal["deterministic_merge"]
BindingV1 = Literal["advisory", "mandatory"]
MindQualityV1 = Literal[
    "meaningful_synthesis",
    "shadow_synthesis",
    "fallback_contract_only",
    "empty",
    "error",
    "invalid_handoff",
]


class MindRunPolicyV1(BaseModel):
    n_loops_max: int = Field(default=1, ge=1, le=32)
    wall_time_ms_max: int = Field(default=120_000, ge=1, le=3_600_000)
    llm_enabled_per_loop: list[bool] = Field(default_factory=list)
    router_profile_id: str = Field(default="default")


class MindRunRequestV1(BaseModel):
    schema_version: Literal["mind.run.v1"] = "mind.run.v1"
    correlation_id: str
    session_id: str | None = None
    trace_id: str | None = None
    trigger: MindTriggerV1 = "user_turn"
    snapshot_inputs: dict[str, Any] = Field(default_factory=dict)
    policy: MindRunPolicyV1 = Field(default_factory=MindRunPolicyV1)
    upstream_artifacts: dict[str, Any] | None = None
    utterance_origin: Literal["juniper", "orion"] | None = None
    # The turn's GPU pool hold (durable/background turns, e.g. world-pulse reads). When set, every
    # Mind phase runs on that seat (route `agent` + this ref as options.gpu_lease;
    # orion.llm.resource_lease.held_call_route), never on the small metacog lane. None keeps the
    # configured MIND_*_MODEL_ROUTE. Added 2026-11-12 (Juniper: world-pulse work never on fast or
    # metacog). The model ignores unknown fields, so either service may deploy first.
    gpu_lease: GpuLeaseRefV1 | None = None
    # False = this run never spawns the unheld background metacog trigger, which runs on circe gpu3.
    # Set by the producer (copied from StanceReactRequestV1; False on a session round-up, issue #4131).
    background_metacog: bool = True


class MindSnapshotFacetV1(BaseModel):
    trust: TrustLevelV1 = "med"
    source: str = "orch"
    compact_json: dict[str, Any] = Field(default_factory=dict)
    bytes_approx: int = Field(ge=0, default=0)


class MindUniverseSnapshotV1(BaseModel):
    schema_version: Literal["mind.universe.v1"] = "mind.universe.v1"
    facets: dict[str, MindSnapshotFacetV1] = Field(default_factory=dict)
    total_bytes_approx: int = Field(ge=0, default=0)


class MindHypothesisV1(BaseModel):
    tag: HypothesisTagV1 = "hypothesis"
    text: str = ""


class MindProvenanceV1(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str = "deterministic"
    temperature: float = 0.0
    input_hash: str = ""


class MindStancePatchV1(BaseModel):
    loop_index: int = Field(ge=0)
    structured: dict[str, Any] = Field(default_factory=dict)
    narrative_notes: str | None = None
    noop_reason: str | None = None
    hypotheses: list[MindHypothesisV1] = Field(default_factory=list)
    provenance: MindProvenanceV1 = Field(default_factory=MindProvenanceV1)


class MindStanceTrajectoryV1(BaseModel):
    patches: list[MindStancePatchV1] = Field(default_factory=list)
    merged_stance_brief: dict[str, Any] = Field(default_factory=dict)
    merge_policy: MergePolicyV1 = "deterministic_merge"


class MindShadowSynthesisV1(BaseModel):
    """Non-authoritative Mind stance candidate for comparison/debug.

    Shadow synthesis may inform inspection and later evaluation, but it is not
    allowed to replace ChatStanceBrief or skip stance synthesis.
    """

    schema_version: Literal["mind.shadow_synthesis.v1"] = "mind.shadow_synthesis.v1"
    present: bool = False
    authorized_for_stance_skip: bool = False
    stance_candidate: dict[str, Any] = Field(default_factory=dict)
    attention_focus: list[str] = Field(default_factory=list)
    curiosity_candidate: list[str] = Field(default_factory=list)
    relationship_frame: str | None = None
    projection_refs_used: list[str] = Field(default_factory=list)
    hazards: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str | None = None


class MindControlDecisionV1(BaseModel):
    route_kind: str = "no_chat"
    allowed_verbs: list[str] = Field(default_factory=list)
    recall_profile_override: str | None = None
    mode_suggestion: Literal["brain", "agent", "workflow_only", "no_chat"] = "brain"
    mode_binding: BindingV1 = "advisory"
    budgets: dict[str, Any] = Field(default_factory=dict)
    refusals: list[dict[str, Any]] = Field(default_factory=list)


class MindHandoffBriefV1(BaseModel):
    summary_one_paragraph: str | None = None
    machine_contract: dict[str, Any] = Field(default_factory=dict)
    mandatory_keys: list[str] = Field(default_factory=list)
    advisory_keys: list[str] = Field(default_factory=list)
    stance_payload: dict[str, Any] = Field(default_factory=dict)
    mind_quality: MindQualityV1 = "empty"
    shadow_synthesis: MindShadowSynthesisV1 | None = None
    mind_authorized_for_stance_skip: bool = False
    semantic_synthesis: SemanticSynthesisV1 | None = None
    active_frontier: ActiveCognitiveFrontierV1 | None = None
    stance_handoff: MindStanceHandoffV1 | None = None


class MindRunResultV1(BaseModel):
    mind_run_id: UUID
    ok: bool
    error_code: str | None = None
    diagnostics: list[str] = Field(default_factory=list)
    snapshot_hash: str = ""
    trajectory: MindStanceTrajectoryV1 = Field(default_factory=MindStanceTrajectoryV1)
    decision: MindControlDecisionV1 = Field(default_factory=MindControlDecisionV1)
    brief: MindHandoffBriefV1 = Field(default_factory=MindHandoffBriefV1)
    mind_quality: MindQualityV1 = "empty"
    timing_ms_by_phase: dict[str, float] = Field(default_factory=dict)
