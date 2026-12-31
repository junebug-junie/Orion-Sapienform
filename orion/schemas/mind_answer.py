"""One answer Orion gave when something came back to them, or the silence. Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, part 6c.

Insert-only, one row for each showing in a prompt that ran. No answer is ever filled in: a question Orion did not answer is stored as
``not_answered``, and "I am not sure yet" is a full answer. Switch: WAY_ROUND_ANSWERS_ENABLED.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

MIND_ANSWER_KIND = "mind.answer.v1"
SHOWN_MAX = 2  # nothing is asked more than twice
REASON_MAX = 400

MindAnswerWord = Literal["keep", "change", "let_go", "not_sure", "not_answered"]


class MindAnswerV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_id: str = Field(min_length=1, max_length=64)  # orion/mind_answer.py answer_id_for: the source, what it is about, and the run
    source_ref: str = Field(min_length=3, max_length=300, pattern=r"^[a-z_]+:\S+$")  # what came back: mind_expectation:, curiosity_finding_bet:, reading_resonance:, act:
    about_ref: str = Field(min_length=3, max_length=300, pattern=r"^[a-z_]+:\S+$")  # what the answer is about: understanding_claim:, prior:, act:
    run_id: str = Field(min_length=1, max_length=200)
    shown_count: int = Field(ge=1, le=SHOWN_MAX)  # with this showing
    answer: MindAnswerWord
    reason: str = Field(default="", max_length=REASON_MAX)
    pursue: bool = False  # Orion asked to go after it
    pursuit_id: Optional[str] = Field(default=None, max_length=64)  # the pursuit that opened
    pursue_refused: Optional[str] = Field(default=None, max_length=300)  # why none opened, for example that five are open already
    answered_at: AwareDatetime

    @model_validator(mode="after")
    def _what_became_of_it(self) -> "MindAnswerV1":
        if self.pursue != (self.pursuit_id is not None or self.pursue_refused is not None):
            raise ValueError("a pursue has a pursuit or a reason why there is none, and nothing else has either")
        if self.pursuit_id is not None and self.pursue_refused is not None:
            raise ValueError("a pursuit that opened was not refused")
        return self
