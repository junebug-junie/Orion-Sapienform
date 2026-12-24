"""Expecting: what Orion's standing picture says is more or less likely than usual, and how it turned out.

Design: docs/superpowers/specs/2026-12-24-expecting-loop-design.md (PR #5885), Patches 1 and 2. Mind design step 3.

THE REPLAY SAID NO (2026-12-24, 147 past moments, two runs): guesses made with the picture did not beat the usual rate. It is built switched
off (UNDERSTANDING_EXPECTING_ENABLED), because Juniper asked for that.

The menu and the placed guesses cross HTTP between orion-durable-runs (asks the model) and orion-prediction (owns the two tables and
settles). The model never writes a number: it picks one of five words, and code turns the word into a chance."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

ExpectingWord = Literal["much less", "less", "none", "more", "much more"]  # "none": as usual, the picture says nothing about it
ExpectationResult = Literal["happened", "did_not_happen", "unknown"]
MissAnswer = Literal["changed", "dropped", "link_wrong", "bad_luck", "not_answered"]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExpectationItemV1(_Forbid):
    """One thing that may happen, with how often it usually does. Built by code."""

    key: str = Field(min_length=1)
    family: str = Field(min_length=1)
    text: str = Field(min_length=1)
    usual: float = Field(gt=0.0, lt=1.0)
    usual_n: int = Field(ge=0)  # how many windows (or acts) the usual rate rests on
    deadline: AwareDatetime
    act_id: Optional[str] = None  # set: the act ledger settles it
    orion_can_cause: bool = False


class ExpectationMenuRequestV1(_Forbid):
    run_id: str = Field(min_length=1)
    picture_words: str = ""  # the claims' words: a topic they name comes first
    concerns: dict[str, str] = Field(default_factory=dict)  # prime_concern:<id> -> its words: orion-prediction can not read Prime's state


class ExpectationMenuV1(_Forbid):
    at: AwareDatetime
    last_message_at: Optional[AwareDatetime] = None
    already_placed: int = 0  # this run placed its guesses before a restart: ask nothing again
    items: list[ExpectationItemV1] = Field(default_factory=list)


class ExpectationClaimRefV1(_Forbid):
    claim_id: str = Field(min_length=1)
    root_claim_id: str = Field(min_length=1)  # the first claim with exactly these words: a claim's record belongs to its words


class ExpectationGuessV1(_Forbid):
    word: ExpectingWord
    why: str = ""
    claims: list[ExpectationClaimRefV1] = Field(default_factory=list)


class ExpectationPairV1(_Forbid):
    item: ExpectationItemV1
    with_picture: ExpectationGuessV1
    without_picture: ExpectationGuessV1  # the same model, the same menu, no claims shown: the comparison


class ExpectationPlaceRequestV1(_Forbid):
    run_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    pairs: list[ExpectationPairV1]


class ExpectationPlacedV1(_Forbid):
    expectation_ids: list[str] = Field(default_factory=list)  # the ones made with the picture
    skipped: dict[str, int] = Field(default_factory=dict)


class ReturnedClaimV1(_Forbid):
    """A claim that comes back because what it made Orion expect did not come true. Facts only."""

    claim_id: str
    root_claim_id: str
    expectation_ids: list[str] = Field(min_length=1)
    seen_refs: list[str] = Field(default_factory=list)  # the events or acts that settled them
    lines: list[str] = Field(min_length=1)
    record: float  # the sum of ln(stated / usual) over every guess that named these words
    settled: int
    times_shown: int = Field(ge=0)  # before this run


class UnderstandingMissAnswerV1(_Forbid):
    """One row of understanding_miss_answer."""

    answer_id: str
    run_id: str
    claim_id: str
    root_claim_id: str
    expectation_ids: list[str]
    answer: MissAnswer
    reason: Optional[str] = None  # the model's own words
    refused: Optional[str] = None  # why code did not accept what the model answered
    new_claim_id: Optional[str] = None
    record_before: float
    closed: bool  # false: shown once and not answered, so it comes back one more time
    created_at: AwareDatetime
