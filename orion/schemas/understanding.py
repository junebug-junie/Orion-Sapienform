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

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

UNDERSTANDING_VERSION_KIND = "mind.understanding.v1"
UNDERSTANDING_MISS_KIND = "mind.understanding.miss.v1"

CLAIM_TEXT_MIN = 12
CLAIM_TEXT_MAX = 280
CITATION_LABEL_MAX = 280
ENDS_WHEN_MAX = 200

UNDERSTANDING_WORKFLOW = "mind.understanding"
UNDERSTANDING_RUN_PREFIX = "mind-understanding-"
# The graph's node order, admitted shell included (services/orion-durable-runs/app/understanding_graph.py).
# expect_menu, expect and place_guesses are Expecting (docs/superpowers/specs/2026-12-24-expecting-loop-design.md): they pass
# through resource_request and resource_wait a second time, for a hold of their own.
UNDERSTANDING_NODES: tuple[str, ...] = ("gather", "resource_request", "resource_wait", "synthesize", "verify_and_persist",
                                        "schedule_grade", "expect_menu", "expect", "place_guesses", "finish")
MAX_CLAIMS = 8  # a version never holds more
EXPECT_MAX_HOURS = 72

# expectation_miss: a guess of Orion's went wrong by enough to look at the picture again (understanding_poll.py)
UnderstandingTriggerKind = Literal["chat_turn", "away_winner", "expectation_miss"]
UnderstandingGradeStatus = Literal["not_checked_yet", "graded", "never_checked", "thrown_out"]
UnderstandingDropReason = Literal["evidence_expired", "evidence_unreadable", "superseded", "contradicted", "resolved",
                                  "not_returned",  # the model left the claim out, or named it in no way code can read
                                  # Code's own four (Expecting, part 2 and 3):
                                  "finished",  # expects nothing, no new evidence for 72 h, and no concern Prime still holds
                                  "time_up",  # its expect_by passed, and it went unanswered twice
                                  "over_limit",  # more than MAX_CLAIMS
                                  "record_lost"]  # its guesses did 20 to 1 worse than the usual rate
UnderstandingDropRefusal = Literal["no_reason", "bad_reason",  # a drop needs one of the two reasons the model can give
                                   "no_event"]  # and, when the model is shown Orion's own words, an event that shows it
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
    "unlinked_replacement",  # says it replaces a claim, and shares no event, no result and no subject with it
    "over_limit",  # a new claim that found the picture full
    "record_lost",  # the words of a claim that already lost its record
    "unsaid_name",  # a name from Orion's words about themself that no event it cites says
    "from_self",  # copies Orion's words about themself, which no event it cites says (orion/understanding/self_context.py)
]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UnderstandingRunBriefV1(_Forbid):
    """One run's whole input. Everything else is read when the run gathers, before it waits for its seat.

    ``understanding`` is a required literal: it keeps this brief from matching another workflow's in the request union."""

    understanding: Literal["mind.understanding"]
    trigger_kind: UnderstandingTriggerKind
    # a temporal_self_event id, away:<start of the 6 hours> or expectation:<expectation_id>; never a winner's id (blind)
    trigger_ref: str = Field(min_length=1, max_length=300)
    trigger_at: AwareDatetime  # when the trigger was stored: the poller's cursor
    llm_route: Literal["metacog_background"] = "metacog_background"
    timeout_sec: float = Field(gt=0)
    wake_line: Optional[float] = Field(default=None, gt=0.0, lt=1.0)  # expectation_miss: the line Feeling had set when it started this run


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
    # What it says about the time ahead. All three are empty on a claim stored before 2026-12-25, and may be on any other.
    expects: Optional[str] = Field(default=None, min_length=1, max_length=CLAIM_TEXT_MAX)  # what follows from it; never scored
    expect_by: Optional[AwareDatetime] = None  # code's sum of "within N hours", at most EXPECT_MAX_HOURS
    ends_when: Optional[str] = Field(default=None, min_length=1, max_length=ENDS_WHEN_MAX)  # what would let Orion put it away


class UnderstandingDroppedClaimV1(_Forbid):
    claim_id: str = Field(min_length=1)
    reason: UnderstandingDropReason
    detail: Optional[str] = Field(default=None, max_length=200)  # may be the model's own words: never decide by it
    # A stored claim took its place, so it is not lost, whatever the reason says. Never true for one the model ended.
    merged: bool = False
    # What the model said shows it, of the stored events the claim did not rest on. Asked for only beside Orion's own words (step 9b).
    event_ids: list[str] = Field(default_factory=list)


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
    # The guesses made from it (mind_expectation). Filled when a version is read, like grade_status, and never stored: they are
    # placed after the version, and a stored version never changes.
    expectation_ids: list[str] = Field(default_factory=list)
    grade_status: UnderstandingGradeStatus = "not_checked_yet"


class UnderstandingPictureReadV1(_Forbid):
    """GET /understanding/picture (Step 2): the picture as text, or why there is none."""

    schema_version: Literal["understanding.picture.v1"] = "understanding.picture.v1"
    usable: bool
    reason: Optional[str] = None  # orion/understanding/picture.py PictureAbsent
    text: Optional[str] = Field(default=None, min_length=1)
    version_id: Optional[str] = None
    age_sec: Optional[float] = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _text_or_reason(self) -> "UnderstandingPictureReadV1":
        whole = self.text and self.version_id and self.age_sec is not None and not self.reason
        if bool(whole) != self.usable or (not self.usable and (self.text or not self.reason)):
            raise ValueError("a usable picture has its text, version and age; any other has only a reason")
        return self


class PrimePictureReadV1(_Forbid):
    """POST /understanding/prime-read (Step 1b): what one Prime thought gets of the picture. ``offered`` with no text: held
    back. The thought knows that much, because the section is not there; no log line and no field Orion reads says it."""

    schema_version: Literal["understanding.prime_read.v1"] = "understanding.prime_read.v1"
    offered: bool
    reason: Optional[str] = None  # why it was not offered: PictureAbsent or NotForPrime (orion/understanding/picture.py)
    text: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _reason_unless_offered(self) -> "PrimePictureReadV1":
        if self.offered == bool(self.reason) or (self.text and not self.offered):
            raise ValueError("a picture that is not offered has a reason and no text")
        return self


class PrimePictureAskV1(_Forbid):
    thought_id: str = Field(min_length=1, max_length=200)


class IntentHeadStartV1(_Forbid):
    """One message of Juniper's (Step 2): did the turn start from the picture, or run Mind as before, and why."""

    correlation_id: str = Field(min_length=1, max_length=200)
    at: AwareDatetime
    outcome: Literal["used", "fallback"]
    reason: Optional[str] = Field(default=None, min_length=1, max_length=80)
    version_id: Optional[str] = None
    picture_age_sec: Optional[float] = Field(default=None, ge=0.0)
    gather_ms: float = Field(ge=0.0)  # reading the picture and Prime's block
    mind_ms: Optional[float] = Field(default=None, ge=0.0)  # the Mind run a fallback still did

    @model_validator(mode="after")
    def _named_fallback(self) -> "IntentHeadStartV1":
        if (self.outcome == "fallback") != bool(self.reason):
            raise ValueError("a fallback names its reason, and only a fallback has one")
        return self


class UnderstandingMissV1(_RunCounts):
    miss_id: str = Field(min_length=1)
    created_at: AwareDatetime
    trigger_kind: UnderstandingTriggerKind
    trigger_ref: str
    outcome: UnderstandingMissOutcome
    detail: Optional[str] = None
