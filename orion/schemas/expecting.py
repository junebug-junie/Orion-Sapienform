"""Expecting: a guess Orion makes from their standing picture, and what came of it.

Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md (PR #5885). orion-prediction is the only writer of
guesses and results; orion-durable-runs is the only writer of answers. Every row is insert-only.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

ExpectationWord = Literal["much less", "less", "as usual", "more", "much more"]
ExpectationResult = Literal["happened", "did_not_happen", "unknown"]
MissAnswer = Literal["changed", "dropped", "wrong_link", "disputed", "bad_luck", "not_answered"]
# clock: the same clock window on earlier days. just_wrote / quiet: the same, given whether Juniper wrote in the last 30
# minutes. act_kind: how often that kind of act came true. forecast: a chance the prediction service already states.
UsualRateKind = Literal["clock", "just_wrote", "quiet", "act_kind", "forecast"]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExpectationMenuItemV1(_Forbid):
    """One thing code can check, with how often it usually happens."""

    key: str = Field(min_length=1, max_length=300)
    family: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=400)
    usual: float = Field(gt=0.0, lt=1.0)
    usual_n: int = Field(ge=0)  # how many windows or acts the rate rests on
    usual_kind: UsualRateKind = "clock"
    opened_at: AwareDatetime
    deadline: AwareDatetime
    act_id: Optional[str] = None
    orion_can_cause: bool = False


class MindExpectationV1(_Forbid):
    expectation_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    with_picture: bool  # False: the comparison, asked without the claims. No claim gets credit or blame for it
    claim_ids: list[str] = Field(default_factory=list)
    root_claim_ids: list[str] = Field(default_factory=list)  # for each, the first claim with those exact words
    item: ExpectationMenuItemV1
    word: ExpectationWord
    stated: float = Field(gt=0.0, lt=1.0)
    why: str = Field(default="", max_length=400)
    placed_at: AwareDatetime


class MindExpectationResultV1(_Forbid):
    expectation_id: str = Field(min_length=1)
    result: ExpectationResult
    unknown_reason: Optional[str] = Field(default=None, max_length=200)
    seen_ref: Optional[str] = None  # the event or act it was settled by
    surprise_nats: Optional[float] = Field(default=None, ge=0.0)  # None when unknown
    weight: Optional[float] = None  # ln(stated / usual) of what happened. None when unknown
    settled_at: AwareDatetime


class UnderstandingMissAnswerV1(_Forbid):
    """What Orion said about one guess that did worse than the usual rate."""

    answer_id: str = Field(min_length=1)
    expectation_id: str = Field(min_length=1)
    root_claim_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    shown_count: int = Field(ge=1, le=2)  # a miss is shown at most twice
    answer: MissAnswer
    reason: str = Field(default="", max_length=400)
    new_claim_id: Optional[str] = None  # for "changed"
    record_before: float
    wake_line: float = Field(gt=0.0, lt=1.0)  # the chance at or under which a miss started a run, as Feeling had set it
    answered_at: AwareDatetime
