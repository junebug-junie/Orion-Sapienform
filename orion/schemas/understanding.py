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

UNDERSTANDING_WORKFLOW = "mind.understanding"
UNDERSTANDING_RUN_PREFIX = "mind-understanding-"
# The graph's node order, admitted shell included (services/orion-durable-runs/app/understanding_graph.py).
UNDERSTANDING_NODES: tuple[str, ...] = ("gather", "resource_request", "resource_wait", "synthesize", "verify_and_persist",
                                        "schedule_grade", "finish")

UnderstandingTriggerKind = Literal["chat_turn", "away_winner", "expectation_miss"]  # the last only while UNDERSTANDING_MISS_ANSWERS_ENABLED
UnderstandingGradeStatus = Literal["not_checked_yet", "graded", "never_checked", "thrown_out"]
UnderstandingDropReason = Literal["evidence_expired", "evidence_unreadable", "superseded", "contradicted", "resolved",
                                  "not_returned"]  # the model left the claim out, or named it in no way code can read
UnderstandingDropRefusal = Literal["no_reason", "bad_reason"]  # a drop needs one of the two reasons the model can give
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
    "not_linked",  # it replaces a claim about something else (only while UNDERSTANDING_MISS_ANSWERS_ENABLED)
]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UnderstandingRunBriefV1(_Forbid):
    """One run's whole input. Everything else is read when the run gathers, before it waits for its seat.

    ``understanding`` is a required literal: it keeps this brief from matching another workflow's in the request union."""

    understanding: Literal["mind.understanding"]
    trigger_kind: UnderstandingTriggerKind
    trigger_ref: str = Field(min_length=1, max_length=300)  # a temporal_self_event id, away:<start of the 6 hours>, or expectation_miss:<guess id>; never a winner's id (blind)
    trigger_at: AwareDatetime  # when the trigger was stored: the poller's cursor
    llm_route: Literal["metacog_background"] = "metacog_background"
    timeout_sec: float = Field(gt=0)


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
    released_concern_id: Optional[str] = None  # the concern it was about, once Prime let go of it; cleared by a new link
    # The words of that concern (either one) as Prime last held it. Its state is only in Redis, so nothing else keeps them.
    concern_text: Optional[str] = None


class UnderstandingDroppedClaimV1(_Forbid):
    claim_id: str = Field(min_length=1)
    reason: UnderstandingDropReason
    detail: Optional[str] = Field(default=None, max_length=200)  # may be the model's own words: never decide by it
    # A stored claim took its place, so it is not lost, whatever the reason says. Never true for one the model ended.
    merged: bool = False


class _RunCounts(_Forbid):
    """What one run saw, refused and changed. Stored with a version and with a miss, so every rate has its parts."""

    claims_before: int = Field(default=0, ge=0)  # after: a version's claims, or this minus a miss's dropped_claims
    dropped_claims: list[UnderstandingDroppedClaimV1] = Field(default_factory=list)
    refused_claims_by_reason: dict[UnderstandingRefusalReason, int] = Field(default_factory=dict)
    # The part of refused_claims_by_reason that hit an earlier claim as it stood: evidence decaying, not the model failing.
    # Step 1b's breaker is set from the rest.
    refused_carried_by_reason: dict[UnderstandingRefusalReason, int] = Field(default_factory=dict)
    refused_drops_by_reason: dict[UnderstandingDropRefusal, int] = Field(default_factory=dict)
    refused_citations_by_kind: dict[str, int] = Field(default_factory=dict)
    concern_restatements: int = Field(default=0, ge=0)  # new claims that only restate one event and pass by their concern
    seen_by_kind: dict[str, int] = Field(default_factory=dict)  # in the window, before the cap per kind
    read_by_kind: dict[str, int] = Field(default_factory=dict)  # after it; the next two are parts of this
    unreadable_by_kind: dict[str, int] = Field(default_factory=dict)
    too_old_by_kind: dict[str, int] = Field(default_factory=dict)
    gathered_by_kind: dict[str, int] = Field(default_factory=dict)


class UnderstandingVersionV1(_RunCounts):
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
    # Never stored: a version is immutable and its guesses come after it. Filled when a version is read, like grade_status, while Expecting is on.
    expectation_ids: list[str] = Field(default_factory=list)
    grade_status: UnderstandingGradeStatus = "not_checked_yet"


class UnderstandingMissV1(_RunCounts):
    miss_id: str = Field(min_length=1)
    created_at: AwareDatetime
    trigger_kind: UnderstandingTriggerKind
    trigger_ref: str
    outcome: UnderstandingMissOutcome
    detail: Optional[str] = None
