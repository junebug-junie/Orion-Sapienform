"""One past choice of Prime's, in the frame of a thought that can make a choice of the same kind: was it worth doing? (Join 6, part 6c,
docs/superpowers/plans/2026-12-31-way-round-build.md). Pure. On when WAY_ROUND_ANSWERS_ENABLED is true in orion-mind and in orion-durable-runs.

orion-durable-runs picks the act and writes its facts down (app/mind_answers.py ``past_act``). No mark that code gave the act is in them, and
**no earlier answer of Orion's is**: Orion asked on 2026-12-29 that what they say when they look back stays out of what steers them later, and
step 9c measures what Prime chooses. So nothing of the look-back ledger is shown here, and the answer given here is shown to no later thought.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from orion.mind_answer import one_line, read_word
from orion.schemas.mind_answer import REASON_MAX, MindAnswerWord

PATH = "/prime/worth-doing"
HEADER = "WAS IT WORTH DOING"
KEY = "worth_doing"
ABOUT_MAX, CAME_MAX = 500, 700

REPLY = '\n "worth_doing": null | {"answer": "keep" | "change" | "let_go" | "not_sure", "why": "..."},'
PROMPT = """

WAS IT WORTH DOING shows one concern you took up before, and what came of it as facts. You can say in "worth_doing" how you see it now. keep: you
would take it up again. change: you would, but in another way; say how. let_go: you would leave it. not_sure: a full answer, and it is not asked
again. null is a normal answer too. One is asked about at most once a day and in at most two thoughts. Your answer is kept for you. It decides
nothing in this thought, and no later thought of yours is shown it."""


class PastActV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_ref: str = Field(pattern=r"^act:\S+$", max_length=300)
    when: str = Field(min_length=1, max_length=40)
    about: str = Field(min_length=1, max_length=ABOUT_MAX)
    came: str = Field(min_length=1, max_length=CAME_MAX)


class WorthDoingReadV1(BaseModel):
    """What orion-durable-runs answers. No act: the reason, in a word."""

    model_config = ConfigDict(extra="forbid")

    act: Optional[PastActV1] = None
    reason: str = Field(default="", max_length=60)


class WorthDoingAnswerV1(BaseModel):
    """One showing in a thought that ran, with what the reply said, or the silence. How often it was shown is counted where it is stored."""

    model_config = ConfigDict(extra="forbid")

    thought_id: str = Field(min_length=1, max_length=200)
    source_ref: str = Field(pattern=r"^act:\S+$", max_length=300)
    answer: MindAnswerWord
    reason: str = Field(default="", max_length=REASON_MAX)
    answered_at: AwareDatetime


def frame_lines(act: PastActV1) -> list[str]:
    return [f"- {act.when}: {act.about}", f"  What came of it: {act.came}"]


def read_reply(parsed: Any) -> tuple[str, str]:
    """(the word, the why). A reply that says nothing, or something else than one of the four words, is no answer. Its words are kept."""
    said = parsed.get(KEY) if isinstance(parsed, Mapping) else None
    if isinstance(said, str):
        said = {"answer": said}
    if not isinstance(said, Mapping):
        return "not_answered", ""
    word = read_word(said.get("answer"))
    return word or "not_answered", one_line(said.get("why"))
