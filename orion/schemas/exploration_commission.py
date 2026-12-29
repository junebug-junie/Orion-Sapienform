"""Work Prime asks for on one thread of its agenda: an investigation, or a replicant's review of a finding (issue #5159, step 7b).

Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, "Explorers, investigators and replicants". One durable run
``exploration.commission`` in orion-durable-runs does either kind (services/orion-durable-runs/app/commission_graph.py). orion-mind keeps the
request and its end on the agenda (``AgendaWorkV1`` in orion/schemas/agenda.py).

``parent_request_id`` names the earlier piece of work this one goes on from. An investigation of a thread that was investigated before also stands
in that one's work chain. That is what a longer piece of work (step 8 of the design) would be built from. Nothing makes one today.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta
from typing import Annotated, Literal, Optional, Union

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

EXPLORATION_COMMISSION_WORKFLOW = "exploration.commission"
RECORDS_MAX = 12            # records one investigation may open
FINDINGS_MAX = 4            # findings of the thread it is given
QUESTION_CAP = 300
CLAIM_CAP = 600
REPORTS_MAX = 20            # request_ids in one GET /exploration/commissions
START_BY = timedelta(minutes=4)     # a request older than this starts no run. orion-mind gives it up a minute later (WORK_STARTS_IN)

Id = Annotated[str, Field(min_length=1, max_length=80)]
Ref = Annotated[str, Field(min_length=1, max_length=500)]
Line = Annotated[str, Field(min_length=1, max_length=QUESTION_CAP)]

CommissionAsk = Literal["investigate", "review"]
CommissionState = Literal["running", "done", "refused", "failed"]
# "not_connected" is as good an answer as "connected".
Verdict = Literal["connected", "not_connected", "unclear"]
Stance = Literal["support", "challenge", "refuse"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CommissionRequestV1(_Strict):
    """What Prime asked for. ``finding_ids``: for a review the one finding, for an investigation the newest findings of the thread."""

    request_id: Id
    ask: CommissionAsk
    thread_id: Id
    question: Line
    finding_ids: list[Id] = Field(min_length=1, max_length=FINDINGS_MAX)
    thought_id: Id
    asked_at: AwareDatetime
    parent_request_id: Optional[Id] = None

    @model_validator(mode="after")
    def _a_review_is_of_one_finding(self) -> "CommissionRequestV1":
        if self.ask == "review" and len(self.finding_ids) != 1:
            raise ValueError("a review is of one finding")
        return self


class ExplorationCommissionBriefV1(_Strict):
    """The brief of one ``exploration.commission`` run. ``ends_by``: past it the run ends and says what it was still waiting for."""

    exploration: Literal["exploration.commission"]
    request: CommissionRequestV1
    ends_by: AwareDatetime


class InvestigationAnswerV1(_Strict):
    """What an investigation came back with. Every ref in it is a record that run opened (orion/exploration/investigation.py)."""

    kind: Literal["investigation"] = "investigation"
    verdict: Verdict
    claim: str = Field(min_length=1, max_length=CLAIM_CAP)
    refs_for: list[Ref] = Field(default_factory=list, max_length=RECORDS_MAX)
    refs_against: list[Ref] = Field(default_factory=list, max_length=RECORDS_MAX)
    still_open: list[Line] = Field(default_factory=list, max_length=4)
    would_be_false_if: Line                                     # what it looked for
    curiosity_question: Optional[Line] = None                   # a proposal. Nothing sends it anywhere
    opened: int = Field(ge=0, le=RECORDS_MAX)

    @model_validator(mode="after")
    def _it_rests_on_something(self) -> "InvestigationAnswerV1":
        if set(self.refs_for) & set(self.refs_against):
            raise ValueError("a record is cited for and against at once")
        if self.verdict == "connected" and not self.refs_for:
            raise ValueError("connected needs a record that speaks for it")
        if self.verdict == "not_connected" and not (self.refs_for or self.refs_against):
            raise ValueError("not_connected needs a record it rests on")
        if self.verdict == "unclear" and not self.still_open:
            raise ValueError("unclear says what is still open")
        return self


class ReviewAnswerV1(_Strict):
    kind: Literal["review"] = "review"
    stance: Stance
    reason: str = Field(min_length=1, max_length=CLAIM_CAP)
    by: Literal["replica:curiosity"] = "replica:curiosity"


CommissionAnswer = Annotated[Union[InvestigationAnswerV1, ReviewAnswerV1], Field(discriminator="kind")]


class CommissionReceiptV1(BaseModel):
    """``POST /exploration/commissions``. ``accepted``: a durable run exists. A refusal always says why, and starts nothing."""

    model_config = ConfigDict(extra="ignore")

    request_id: Id
    status: Literal["accepted", "refused"]
    reason: Optional[str] = Field(default=None, max_length=QUESTION_CAP)

    @model_validator(mode="after")
    def _no_silent_no(self) -> "CommissionReceiptV1":
        if self.status == "refused" and not self.reason:
            raise ValueError("a refusal says why")
        return self


class CommissionReportV1(BaseModel):
    """What one commission is at now, from ``GET /exploration/commissions``. ``waits_for``: why a running one is not working at this moment."""

    model_config = ConfigDict(extra="ignore")

    request_id: Id
    ask: CommissionAsk
    state: CommissionState
    waits_for: Optional[str] = Field(default=None, max_length=QUESTION_CAP)
    reason: Optional[str] = Field(default=None, max_length=QUESTION_CAP)
    answer: Optional[CommissionAnswer] = None
    at: AwareDatetime

    @model_validator(mode="after")
    def _an_end_says_what(self) -> "CommissionReportV1":
        if self.state == "done" and self.answer is None:
            raise ValueError("a commission that is done has an answer")
        if self.state in ("refused", "failed") and not self.reason:
            raise ValueError(f"a commission that {self.state} says why")
        return self


class CommissionReportsV1(BaseModel):
    """``unknown``: ids no run exists for."""

    model_config = ConfigDict(extra="ignore")

    reports: list[CommissionReportV1]
    unknown: list[Id]


def commission_run_id(request_id: str) -> str:
    """One run for one request: a request sent twice is the same run."""
    return f"exploration-commission-{request_id}"


def investigation_work_id(request_id: str) -> str:
    """The explorer's row of one investigation, also when the answer that named it was lost."""
    return hashlib.sha256(f"investigation:{request_id}".encode()).hexdigest()[:32]


# --- between the run and orion-explorer, which keeps the record of the work ------------------------------------------------------------


class InvestigationOpenV1(_Strict):
    """``POST /exploration/investigations``. The same ``request_id`` again gives the same row back."""

    request_id: Id
    finding_ids: list[Id] = Field(min_length=1, max_length=FINDINGS_MAX)
    question: Line
    parent_request_id: Optional[Id] = None


class InvestigationRecordV1(_Strict):
    """One record as the run may see it. ``status`` ``unavailable``: it could not be read, which is never "nothing there"."""

    ref: Ref
    status: Literal["opened", "unavailable"]
    words: Optional[str] = Field(default=None, max_length=300)
    reason: Optional[str] = Field(default=None, max_length=300)


class InvestigationOptionV1(_Strict):
    ref: Ref
    words: str = Field(min_length=1, max_length=300)


class InvestigationFindingV1(_Strict):
    finding_id: Id
    label: str = Field(min_length=1, max_length=300)
    evidence_refs: list[Ref] = Field(min_length=1, max_length=40)


class InvestigationPageV1(_Strict):
    """The state of one investigation: what it opened so far, in order, and where it could look next."""

    work_id: Id
    state: Literal["running", "done", "failed", "expired"]
    findings: list[InvestigationFindingV1] = Field(max_length=FINDINGS_MAX)
    records: list[InvestigationRecordV1] = Field(max_length=RECORDS_MAX)
    options: list[InvestigationOptionV1] = Field(max_length=20)


class EvidencePageV1(_Strict):
    """``GET /exploration/evidence``: what these findings say and rest on, in words. ``words`` leaves out a record that has none."""

    findings: list[InvestigationFindingV1] = Field(min_length=1, max_length=FINDINGS_MAX)
    words: dict[str, str]


class InvestigationStepV1(_Strict):
    """``POST /exploration/investigations/{work_id}/steps``: open one record as step ``n`` (1 to RECORDS_MAX). A step that is stored already is not
    done again."""

    n: int = Field(ge=1, le=RECORDS_MAX)
    ref: Ref


class InvestigationEndV1(_Strict):
    state: Literal["done", "failed", "expired"]
    reason: Optional[str] = Field(default=None, max_length=300)
    answer: Optional[InvestigationAnswerV1] = None

    @model_validator(mode="after")
    def _done_has_an_answer(self) -> "InvestigationEndV1":
        if (self.state == "done") != (self.answer is not None):
            raise ValueError("an investigation that is done, and only that, has an answer")
        if self.state != "done" and not self.reason:
            raise ValueError("an end without an answer says why")
        return self


__all__ = [
    "CLAIM_CAP", "CommissionAnswer", "CommissionAsk", "CommissionReceiptV1", "CommissionReportV1", "CommissionReportsV1", "CommissionRequestV1",
    "EXPLORATION_COMMISSION_WORKFLOW", "EvidencePageV1", "ExplorationCommissionBriefV1", "FINDINGS_MAX", "InvestigationAnswerV1", "InvestigationEndV1",
    "InvestigationFindingV1", "InvestigationOpenV1", "InvestigationOptionV1", "InvestigationPageV1", "InvestigationRecordV1",
    "InvestigationStepV1", "QUESTION_CAP", "RECORDS_MAX", "REPORTS_MAX", "ReviewAnswerV1", "START_BY", "commission_run_id", "investigation_work_id",
]
