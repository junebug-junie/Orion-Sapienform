"""Understanding Step 1a (shadow): Orion's standing picture between chat turns, as versioned, cited claims.

Design: docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md (PR #5641, epic issue #5159).

* A version is immutable. ``grade_status`` is computed on read from the grade log, never stored on the version row.
* Every claim cites at least one stored ``temporal_self_event``. A citation's ``label`` is code-rendered evidence text
  (orion/understanding/evidence.py), never the raw ``label`` column and never model-written.
* A run that yields no version is an ``UnderstandingMissV1`` with its reason. It is never an empty version.
* A miss can still take claims out of the picture: the ones whose evidence is gone, and the ones the model said no longer
  hold. So the picture is the latest version's claims without those a later miss dropped.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

UNDERSTANDING_VERSION_KIND = "mind.understanding.v1"
UNDERSTANDING_MISS_KIND = "mind.understanding.miss.v1"

CLAIM_TEXT_MIN = 12
CLAIM_TEXT_MAX = 280
CITATION_LABEL_MAX = 280

UnderstandingTriggerKind = Literal["chat_turn", "away_winner"]
UnderstandingGradeStatus = Literal["not_checked_yet", "graded", "never_checked", "thrown_out"]
UnderstandingDropReason = Literal["evidence_expired", "evidence_unreadable", "superseded", "contradicted", "resolved",
                                  "not_returned"]  # the model left the claim out and said nothing about it
UnderstandingMissOutcome = Literal["nothing_changed", "no_valid_claims", "model_error", "capped", "skipped_presence_off"]
UnderstandingRefusalReason = Literal[
    "unresolved_ref",  # a citation of an event that does not exist, or no citation at all
    "bad_handle",  # a citation that is no handle: a joining word, a range, a raw id
    "disallowed_kind",
    "unknown_concern",
    "evidence_expired",
    "empty_claim",  # under CLAIM_TEXT_MIN
    "too_long",
    "restatement_only",
    "unreadable_evidence",
    "duplicate_claim",
]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UnderstandingCitationV1(_Forbid):
    event_id: str = Field(min_length=1)
    source_kind: str = Field(min_length=1)
    occurred_at: AwareDatetime
    label: str = Field(min_length=1, max_length=CITATION_LABEL_MAX)


class UnderstandingClaimV1(_Forbid):
    claim_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=CLAIM_TEXT_MIN, max_length=CLAIM_TEXT_MAX)
    citations: list[UnderstandingCitationV1] = Field(min_length=1)
    concern_id: Optional[str] = None
    open_thread_ref: Optional[str] = None
    carried_from_claim_id: Optional[str] = None


class UnderstandingDroppedClaimV1(_Forbid):
    claim_id: str = Field(min_length=1)
    reason: UnderstandingDropReason
    detail: Optional[str] = Field(default=None, max_length=200)


class UnderstandingVersionV1(_Forbid):
    schema_version: Literal["mind.understanding.v1"] = "mind.understanding.v1"
    version_id: str = Field(min_length=1)
    parent_version_id: Optional[str] = None
    created_at: AwareDatetime
    trigger_kind: UnderstandingTriggerKind
    trigger_ref: str
    prime_state_ref: Optional[str] = None
    model_id: str = Field(min_length=1)
    route: str = Field(min_length=1)
    elapsed_ms: float = Field(ge=0.0)
    claims: list[UnderstandingClaimV1] = Field(min_length=1)
    dropped_claims: list[UnderstandingDroppedClaimV1] = Field(default_factory=list)
    refused_claims_by_reason: dict[UnderstandingRefusalReason, int] = Field(default_factory=dict)
    gathered_by_kind: dict[str, int] = Field(default_factory=dict)
    refused_citations_by_kind: dict[str, int] = Field(default_factory=dict)
    expectation_ids: list[str] = Field(default_factory=list)  # empty until Step 3
    grade_status: UnderstandingGradeStatus = "not_checked_yet"


class UnderstandingMissV1(_Forbid):
    miss_id: str = Field(min_length=1)
    created_at: AwareDatetime
    trigger_kind: UnderstandingTriggerKind
    trigger_ref: str
    outcome: UnderstandingMissOutcome
    refused_claims_by_reason: dict[UnderstandingRefusalReason, int] = Field(default_factory=dict)
    gathered_by_kind: dict[str, int] = Field(default_factory=dict)
    refused_citations_by_kind: dict[str, int] = Field(default_factory=dict)
    dropped_claims: list[UnderstandingDroppedClaimV1] = Field(default_factory=list)
    detail: Optional[str] = None
