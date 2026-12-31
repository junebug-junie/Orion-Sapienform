"""What passes between the parts of one look Prime asks a camera for (design docs/superpowers/specs/2026-12-25-prime-looks-design.md).

    orion-mind --PrimeLookAskV1 (cortex verb skills.perception.prime_look.v1)--> orion-cortex-exec
    orion-cortex-exec --PrimeLookAskV1 (POST LOOK_PATH)--> orion-vision-council --PrimeLookResultV1--> back the same way
    orion-mind --CameraAnswerV1 (POST ANSWER_PATH)--> orion-durable-runs, which stores it as one experience of the camera organ

HTTP and cortex only, no bus channel of its own. Every side refuses a field it does not know.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

LOOK_PATH = "/looks/prime"
ANSWER_PATH = "/prime/look-answer"

QUESTION_CAP = 300
WHY_CAP = 300
EXPECT_CAP = 200
ANSWER_CAP = 800
REASON_CAP = 300
LOOK_ID_PATTERN = r"^look_[0-9a-f]{16}$"

# answered     what the picture shows, in words
# cannot_tell  the model saw the picture and says it does not hold the answer. A real answer
# no_picture   no whole picture new enough to be called now
# failed       it was tried and nothing usable came: no seat on the GPU pool, a model error, an empty or cut-off answer
# refused      it was not tried: not Prime's own request, a camera that can not be asked, another look under way
# unknown      no answer in time. Never a success, and never asked again
LookStatus = Literal["answered", "cannot_tell", "no_picture", "failed", "refused", "unknown"]
REAL_ANSWERS = ("answered", "cannot_tell")


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PrimeLookAskV1(_Forbid):
    """One question for one camera. ``answer_within_sec`` is the time left when it is sent: whoever holds it answers sooner."""

    look_id: str = Field(pattern=LOOK_ID_PATTERN)
    camera: str = Field(min_length=1, max_length=40)       # the plain word Prime uses
    question: str = Field(min_length=1, max_length=QUESTION_CAP)
    asked_at: AwareDatetime
    answer_within_sec: float = Field(gt=0.0, le=120.0)


class PrimeLookResultV1(_Forbid):
    look_id: str = Field(pattern=LOOK_ID_PATTERN)
    status: LookStatus
    answer: Optional[str] = Field(default=None, max_length=ANSWER_CAP)
    reason: Optional[str] = Field(default=None, max_length=REASON_CAP)
    picture_at: Optional[AwareDatetime] = None

    @model_validator(mode="after")
    def _a_real_answer_has_words_and_a_picture(self) -> "PrimeLookResultV1":
        if self.status in REAL_ANSWERS and not ((self.answer or "").strip() and self.picture_at):
            raise ValueError(f"{self.status} needs the words and the time of the picture")
        if self.status not in REAL_ANSWERS and self.answer:
            raise ValueError(f"{self.status} carries a reason, not an answer")
        return self


class CameraAnswerV1(_Forbid):
    """The experience: what one still picture showed when Prime asked. The picture itself is not in it."""

    look_id: str = Field(pattern=LOOK_ID_PATTERN)
    camera: str = Field(min_length=1, max_length=40)
    stream_id: str = Field(min_length=1, max_length=40)
    question: str = Field(min_length=1, max_length=QUESTION_CAP)
    expected: Optional[str] = Field(default=None, max_length=EXPECT_CAP)
    status: Literal["answered", "cannot_tell"]
    answer: str = Field(min_length=1, max_length=ANSWER_CAP)
    picture_at: AwareDatetime
    asked_at: AwareDatetime
    answered_at: AwareDatetime
    thought_id: str = Field(min_length=1, max_length=200)
    concern_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("question", "answer")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("blank")
        return value


__all__ = ["ANSWER_CAP", "ANSWER_PATH", "CameraAnswerV1", "EXPECT_CAP", "LOOK_PATH", "LookStatus", "PrimeLookAskV1", "PrimeLookResultV1",
           "QUESTION_CAP", "REAL_ANSWERS", "REASON_CAP", "WHY_CAP"]
