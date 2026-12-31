"""Orion's Feeling primitives: grounded appraisal state and low-dimensional core-affect readout.

Design: docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md (Patch 0: pure
offline primitives + historical replay; no live writer, bus channel, or consumer yet).

Core contract:
- Feeling is an appraisal system first; ``CoreAffectReadoutV1`` (valence, activation) is a
  low-dimensional readout projected from structured appraisals, never the primary data model.
- ``unknown`` is NEVER silently converted to ``0.0`` (``valence=None`` and ``activation=None``
  whenever ``status == "unknown"``).
- ``mixed`` states (simultaneous positive and negative evidence) are preserved explicitly via
  ``positive_mass``, ``negative_mass``, and ``mixed=True`` rather than cancelling silently to 0.
- Every evidence item cites an openable stored row (``source_table`` + ``source_ref``). No LLM
  self-rating and no hand-weighted field-pressure composites.
- Quadrant region words (``QuadrantRegion``) are on no stored, cached or served contract here. A
  human-facing page derives one with ``orion.feeling.classify_region``; anything Orion reads
  carries only the coordinates, masses and evidence.
"""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Union

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

FEELING_FRAME_KIND = "feeling.frame.v1"
FEELING_TRANSITION_KIND = "feeling.transition.v1"
# Reserved for Patch 1 shadow runtime (not written in Patch 0).
FEELING_STATE_REDIS_KEY = "orion:feeling:latest"

DetailValue = Union[float, int, str, bool, None]

FeelingEvidenceFamily = Literal[
    "homeostatic_velocity",
    "relief",
    "predictive",
    "relational",
    "embodied",
    "capability",
]
EVIDENCE_FAMILIES: tuple[FeelingEvidenceFamily, ...] = (
    "homeostatic_velocity",
    "relief",
    "predictive",
    "relational",
    "embodied",
    "capability",
)
# Continuous always-on families whose availability determines whether core affect is known.
# Event-driven families (predictive, relational, relief, capability) legitimately read
# ``no_recent_event`` during quiet stretches without turning the whole frame unknown.
ALWAYS_ON_FAMILIES: tuple[FeelingEvidenceFamily, ...] = (
    "homeostatic_velocity",
    "embodied",
)

EvidenceDirection = Literal["positive", "negative", "mobilizing", "neutral"]
AppraisalStatus = Literal["known", "no_recent_event", "unread"]
CoreAffectStatus = Literal["known", "partial", "mixed", "unknown"]
QuadrantRegion = Literal[
    "settled",
    "energized",
    "low_energy",
    "tense",
    "neutral",
    "mixed",
    "unknown",
]
FeelingTransitionKind = Literal[
    "onset",
    "escalation",
    "valence_up",
    "valence_shift",
    "stagnation",
    "recovered",
]


class FeelingEvidenceItemV1(BaseModel):
    """One grounded piece of evidence from an existing authoritative surface."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1)
    family: FeelingEvidenceFamily
    source_table: str = Field(min_length=1)
    source_ref: str = Field(min_length=1)
    occurred_at: AwareDatetime
    direction: EvidenceDirection
    magnitude: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    label: str = Field(min_length=1)
    detail: Dict[str, DetailValue] = Field(default_factory=dict)

    @field_validator("detail")
    @classmethod
    def _detail_floats_must_be_finite(cls, value: Dict[str, DetailValue]) -> Dict[str, DetailValue]:
        for k, v in value.items():
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"detail[{k!r}] must be finite, got {v!r}")
        return value

    @property
    def evidence_ref(self) -> str:
        return f"{self.source_table}:{self.source_ref}"


class DomainAppraisalV1(BaseModel):
    """Appraisal summary for one evidence family.

    When ``status != "known"`` (``no_recent_event`` or ``unread``), all numeric intensities
    and ``item_count`` must be zero so absent or stale data can never inject spurious signal.
    """

    model_config = ConfigDict(extra="forbid")

    family: FeelingEvidenceFamily
    status: AppraisalStatus
    positive: float = Field(default=0.0, ge=0.0, le=1.0)
    negative: float = Field(default=0.0, ge=0.0, le=1.0)
    mobilization: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    item_count: int = Field(default=0, ge=0)
    why: str = ""

    @model_validator(mode="after")
    def _non_known_must_be_zero(self) -> "DomainAppraisalV1":
        if self.status != "known":
            if self.item_count != 0 or any(
                v != 0.0 for v in (self.positive, self.negative, self.mobilization, self.confidence)
            ):
                raise ValueError("non-known domain appraisal must carry zero scores and item_count=0")
        return self


class FeelingAppraisalV1(BaseModel):
    """Structured multi-domain appraisal state before core-affect projection."""

    model_config = ConfigDict(extra="forbid")

    homeostatic_velocity: DomainAppraisalV1
    relief: DomainAppraisalV1
    predictive: DomainAppraisalV1
    relational: DomainAppraisalV1
    embodied: DomainAppraisalV1
    capability: DomainAppraisalV1

    @model_validator(mode="after")
    def _slots_match_family_names(self) -> "FeelingAppraisalV1":
        for fam in EVIDENCE_FAMILIES:
            dom = getattr(self, fam)
            if dom.family != fam:
                raise ValueError(f"slot {fam!r} holds mismatched family {dom.family!r}")
        return self

    def by_family(self) -> Dict[FeelingEvidenceFamily, DomainAppraisalV1]:
        return {
            "homeostatic_velocity": self.homeostatic_velocity,
            "relief": self.relief,
            "predictive": self.predictive,
            "relational": self.relational,
            "embodied": self.embodied,
            "capability": self.capability,
        }


class CoreAffectReadoutV1(BaseModel):
    """Low-dimensional valence x activation readout projected from ``FeelingAppraisalV1``.

    ``valence`` and ``activation`` are ``None`` whenever ``status == "unknown"``.
    ``coverage`` is the share of the six families that reported, where "read, and nothing happened"
    (``no_recent_event``) counts as reporting and ``unread`` does not. No ``region`` field: see the
    module docstring.
    """

    model_config = ConfigDict(extra="forbid")

    valence: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    activation: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    positive_mass: float = Field(default=0.0, ge=0.0, le=1.0)
    negative_mass: float = Field(default=0.0, ge=0.0, le=1.0)
    mixed: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    status: CoreAffectStatus

    @model_validator(mode="after")
    def _unknown_and_mixed_invariants(self) -> "CoreAffectReadoutV1":
        if self.status == "unknown":
            if self.valence is not None or self.activation is not None:
                raise ValueError("unknown core affect must have valence=None and activation=None")
            if self.mixed:
                raise ValueError("unknown core affect cannot be mixed")
            if any(v != 0.0 for v in (self.positive_mass, self.negative_mass, self.confidence, self.coverage)):
                raise ValueError("unknown core affect must have zero masses, confidence, and coverage")
        else:
            if self.valence is None or self.activation is None:
                raise ValueError("non-unknown core affect must provide valence and activation")
            if self.mixed != (self.status == "mixed"):
                raise ValueError("mixed flag must match status == 'mixed'")
        return self


class FeelingFrameV1(BaseModel):
    """One pure Feeling evaluation tick.

    Patch 0: produced offline by ``orion.feeling.reducer.reduce_feeling_frame`` and replayed over
    historical Postgres rows. Patch 1: cached in Redis ``orion:feeling:latest`` by durable-runs.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["feeling.frame.v1"] = FEELING_FRAME_KIND
    tick_id: str = Field(min_length=1)
    observed_at: AwareDatetime
    appraisal: FeelingAppraisalV1
    readout: CoreAffectReadoutV1
    evidence: List[FeelingEvidenceItemV1] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)
    baseline_version: str = "v1"
    # Live arousal freshness audit (Orion Round 3 Q3): seconds since the arousal reading's own
    # timestamp when accepted (None when missing/stale/future/unknown/invalid), plus the shadow
    # node's local-day count of failed/stale Redis arousal reads so freshness is readable from Postgres.
    arousal_age_sec: Optional[float] = Field(default=None, ge=0.0)
    arousal_read_failures_today: Optional[int] = Field(default=None, ge=0)
    warnings: List[str] = Field(default_factory=list)


class FeelingTransitionV1(BaseModel):
    """A budgeted, meaningful change in Feeling (attention/history candidate).

    Carries continuous coordinates, factual descriptions of what changed, and openable
    ``evidence_refs``. Like the frame, it has no ``region``, so quadrant words never enter
    ``temporal_self_event`` or any downstream organ prompt.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["feeling.transition.v1"] = FEELING_TRANSITION_KIND
    transition_id: str = Field(min_length=1)
    kind: FeelingTransitionKind
    at: AwareDatetime
    valence: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    activation: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    prev_valence: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    prev_activation: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mixed: bool = False
    events_today: int = Field(ge=1)
    # Stored while there was no daily limit (FEELING_NOTICED_ENABLED): there can be a month of these, so Prime's list never has one as a line.
    no_daily_limit: bool = False
    causes: List[str] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)
    domain_statuses: Dict[FeelingEvidenceFamily, AppraisalStatus] = Field(default_factory=dict)
    arousal_age_sec: Optional[float] = Field(default=None, ge=0.0)
    arousal_read_failures_today: Optional[int] = Field(default=None, ge=0)
    summary: str = Field(min_length=1)


def parse_feeling_frame(raw: object) -> Optional[FeelingFrameV1]:
    """Redis/JSON value -> FeelingFrameV1, or None for absent/malformed (readers treat as unknown)."""
    if raw is None:
        return None
    try:
        if isinstance(raw, FeelingFrameV1):
            return raw
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        if isinstance(raw, str):
            return FeelingFrameV1.model_validate_json(raw)
        if isinstance(raw, dict):
            return FeelingFrameV1.model_validate(raw)
    except Exception:  # noqa: BLE001 -- malformed is unknown, never a reading
        return None
    return None


__all__ = [
    "ALWAYS_ON_FAMILIES",
    "AppraisalStatus",
    "CoreAffectReadoutV1",
    "CoreAffectStatus",
    "DetailValue",
    "DomainAppraisalV1",
    "EVIDENCE_FAMILIES",
    "EvidenceDirection",
    "FEELING_FRAME_KIND",
    "FEELING_STATE_REDIS_KEY",
    "FEELING_TRANSITION_KIND",
    "FeelingAppraisalV1",
    "FeelingEvidenceFamily",
    "FeelingEvidenceItemV1",
    "FeelingFrameV1",
    "FeelingTransitionKind",
    "FeelingTransitionV1",
    "QuadrantRegion",
    "parse_feeling_frame",
]
