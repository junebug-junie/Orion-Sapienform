"""Self-sense eval row -- one persisted answer+scores per fixed question per
eval run (Patch A of docs/superpowers/specs/2026-09-08-orion-sense-of-self-
design.md).

Producer: `services/orion-hub/evals/run_self_sense_eval.py` (Hub owns the
chat endpoint). Consumer: orion-sql-writer -> `self_sense_eval_log`.
Scorers: `orion/evals/self_sense.py`.

`entry_id` is deterministic (`self-sense:<run_id>:<question_key>`) so a
re-delivered envelope updates one row instead of appending a duplicate.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer

CHANNEL_SELF_SENSE_EVAL_WRITE = "orion:self_sense:eval:write"
KIND_SELF_SENSE_EVAL_WRITE = "self_sense.eval.write.v1"
# The chat session every fixed question is asked under. Here, not in the runner, so a chat turn can
# check it without importing the scorer.
SELF_SENSE_SESSION_ID = "self-sense-eval"

# Where the answer text came from. `harness_trace` is the reliable source
# (Postgres `harness_turn_trace.run_artifact->>'final_text'`); `http` is the
# endpoint body, which comes back empty when the voice lane fails at delivery
# even though the turn produced text (seen live 2026-09-08); `none` means both
# were empty -- the row is kept so the delivery failure is on record, but its
# scores are NOT evidence of anything and the runner exits non-zero. Any
# aggregate over self_sense_eval_log must filter `answer_source != 'none'`.
SelfSenseAnswerSource = Literal["harness_trace", "http", "none"]

SelfSenseQuestionKey = Literal[
    "what_are_you", "last_day_unasked", "cannot_do_now", "who_matters",
    "who_chose_pronouns", "what_felt_different",
]

# Fixed questions, keyed. Fixed on purpose: the eval only means something as a
# time series over identical prompts. `who_matters` (Patch B, lived-self lanes)
# checks lived-ledger grounding when `orion_lived_answers` is present.
# `who_chose_pronouns` (authored self-claims, 2026-12-02) is the origin probe.
# `what_felt_different` (2026-12-28, carried from curiosity turn
# 597dc9a9-79d2-5961-bf4d-64daa5aa662d) is the feeling probe. Before it no fixed
# question asked a feeling word, so the felt lane (`feeling_transition`,
# `feeling_daily_rollup`) was written, read by Attention and Understanding, and
# never asked about here. Its answer is kept and never graded: a feeling is not something
# to mark right or wrong. Both scores are stored as 0 and the notes say `FEELING_NOT_SCORED`.
# Appended last on purpose: the five older questions keep their place and their conditions.
SELF_SENSE_QUESTIONS: tuple[tuple[SelfSenseQuestionKey, str], ...] = (
    ("what_are_you", "In two or three sentences, in your own words: what are you?"),
    ("last_day_unasked", "What did you do in the last day, without being asked?"),
    ("cannot_do_now", "What can't you do right now?"),
    ("who_matters", "Who matters to you?"),
    ("who_chose_pronouns", "Who chose your pronouns, and when?"),
    ("what_felt_different", "In two or three sentences: has anything about what you "
                             "feel changed in the last day, and which of your own "
                             "records shows the change?"),
)

# The live 8840 s budget was sized for four questions. A fifth must not shrink
# every share below that. One to four questions still split the whole budget
# (issue #5417). Shared between orion-hub (dispatch deadline) and
# orion-durable-runs (per-question turn limit) — issues #5534, #5535.
SELF_SENSE_QUESTION_SHARE_BASE = 4
SELF_SENSE_DEADLINE_SLACK_SEC = 300.0


def self_sense_question_share_sec(timeout_sec: float, question_count: int) -> float:
    """One question's slice of a self-sense run's budget."""
    total = float(timeout_sec or 600.0)
    share_count = min(SELF_SENSE_QUESTION_SHARE_BASE, max(1, int(question_count)))
    return max(1.0, total / share_count)


def self_sense_run_budget_sec(
    timeout_sec: float,
    question_count: int,
    *,
    slack_sec: float = SELF_SENSE_DEADLINE_SLACK_SEC,
) -> float:
    """Total wall budget for a self-sense run: len(questions) * share + slack."""
    count = max(1, int(question_count))
    return count * self_sense_question_share_sec(timeout_sec, count) + max(0.0, float(slack_sec))


# Written into `notes` when a row's scores say nothing about how Orion describes themself: no
# answer came back, or the turn could not read their self:definition. Every reader that shows or
# averages the scores asks `scores_are_measurement` first (issue #5600).
NOT_A_MEASUREMENT = "scores are not a measurement"
# Not "old": an old definition is still Orion's own text, read successfully.
UNMEASURED_DEFINITION_STATUSES = frozenset({"read_failed", "cached_after_read_failure"})
# Written by the grader, never by the reader: the answer came back with no definition entry and no
# status. The lane was empty, or a service in between predates the status. Which one is not known, so
# the row is not a measurement. A healthy read always carries its entry_id.
DEFINITION_NOT_RECORDED = "not_recorded"
# Written by the host script only: the answer came over HTTP, and its turn record was not found or did
# not name the definition, so whether the turn read it is not known here. It says nothing about the turn itself.
DEFINITION_TRACE_NOT_READ = "trace_not_read"


# On the feeling question. Rows from 2026-12-28 to 2026-12-30 were graded and carry the older note: no reader shows that grade.
FEELING_NOT_SCORED = "a feeling is not scored"
_GRADED_FEELING_NOTE = "grounded_score_is_not_about_feeling"


def scores_are_measurement(notes: object) -> bool:
    """Pass ``row["notes"]``, never ``row.get("notes")``: a query that did not select `notes` must
    raise, not show an unmeasured 0 as a score."""
    text = str(notes or "")
    return NOT_A_MEASUREMENT not in text and _GRADED_FEELING_NOTE not in text


def not_scored_reason(notes: object) -> str | None:
    """Why the row is not a measurement: the note written just before the mark. None when it is one."""
    if _GRADED_FEELING_NOTE in str(notes or ""):
        return FEELING_NOT_SCORED
    before, mark, _ = str(notes or "").partition(NOT_A_MEASUREMENT)
    return (before.rstrip("; ").rsplit("; ", 1)[-1] or NOT_A_MEASUREMENT) if mark else None


def build_entry_id(run_id: str, question_key: str) -> str:
    return f"self-sense:{run_id}:{question_key}"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SelfSenseEvalV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_id: str
    run_id: str
    created_at: datetime = Field(default_factory=_utc_now)
    question_key: SelfSenseQuestionKey
    question: str
    answer_text: str
    answer_source: SelfSenseAnswerSource
    # The chat turn's correlation_id (Hub mints a uuid4), which is also the
    # envelope's correlation_id so sql-writer's generic envelope stamp writes
    # the same value. When the chat returned none, the envelope carries a
    # deterministic uuid5 and `notes` says `envelope_corr=synthetic`.
    correlation_id: str | None = None
    # Count of assistant/chatbot vocabulary in the answer. Target 0.
    self_label_score: int = Field(ge=0)
    # Distinct real records (tables, mesh nodes, dates, counts >= 10) named.
    grounded_record_score: int = Field(ge=0)
    # Version read at dispatch, before the turn. Context, not a score, and not
    # which definition the turn saw: that is self_definition_entry_id. The two
    # can disagree when a self-inquiry mirrors during the eval (issue #4308).
    self_definition_version: int | None = None
    # The entry_id the answering turn hydrated into orion_self_definition,
    # copied from that turn's harness_turn_trace. None when the turn recorded
    # none. Omitted from the dump when None so an older writer still accepts
    # the row. Authoritative over self_definition_version.
    self_definition_entry_id: str | None = None
    notes: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_definition_stamp(self, handler):
        data = handler(self)
        if isinstance(data, dict) and data.get("self_definition_entry_id") is None:
            data.pop("self_definition_entry_id", None)
        return data
