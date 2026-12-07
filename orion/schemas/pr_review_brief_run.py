"""pr.review_brief: after Hub stores a parsed review, durable-runs writes the dig brief.

Spec: docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md
(decisions 1, 2, 21, 28). Hub peels the fence, upserts ``body_change_review_event`` (status
pending), and submits one run on the existing ``POST /runs`` path. The graph is code-only:
it does not ask Orion another question. It loads that pending row, builds a write-time body
map the same way a real field-note packet does, judges the fence against the prompt-time map
already on the row, appends the dig ledger, and sets the row to ``written``.

The fence text and the prompt-time map stay on the pending row. They are not fields of this
brief, so the admission request does not carry Orion's words.

ADDITIVE ``DurableWorkflowV1`` value on ``extra="forbid"`` / ``Literal`` models: deploy the
state consumers (orion-sql-writer, orion-hub, orion-actions) and orion-cortex-orch before
orion-durable-runs submits the first run, or an old validator drops this run's state rows.
Same order as ``pr.field_note``.
"""
from __future__ import annotations

import re

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PR_REVIEW_BRIEF_WORKFLOW = "pr.review_brief"
# services/orion-durable-runs/app/pr_review_brief_graph.py. No harness step.
PR_REVIEW_BRIEF_NODES: tuple[str, ...] = ("write", "finish")
PR_REVIEW_BRIEF_RUN_PREFIX = "pr-review-brief-"


def run_id_for(turn_id: str, attempt: int = 0) -> str:
    """Stable id for the first submit of a turn. A later submit after a failed run uses ``-a<k>``.

    The dig ledger dedupes on ``turn_id``, so a second run of the same turn does not add a second
    live brief.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", str(turn_id))[:80].strip("-") or "turn"
    base = f"{PR_REVIEW_BRIEF_RUN_PREFIX}{safe}"
    return base if int(attempt) <= 0 else f"{base}-a{int(attempt)}"


class PrReviewBriefRunBriefV1(BaseModel):
    """Identity of the pending row. ``review_brief`` is a required literal so this brief cannot
    be mistaken for another member of ``DurableRunRequestV1.brief``."""

    model_config = ConfigDict(extra="forbid")

    review_brief: Literal["pr.review_brief"]
    turn_id: str = Field(min_length=1, max_length=200)
    pr_number: int = Field(ge=1)
    thread_id: str = Field(min_length=1, max_length=200)
    roundup_id: str | None = Field(default=None, max_length=200)
    round_index: int = Field(default=0, ge=0)
    # The run does not hold a GPU lease. POST /runs still requires an admission object; this
    # bound is the caller's own cap, not a pool hold.
    timeout_sec: float = Field(default=120.0, ge=5.0, le=600.0)
    no_questions: bool = False
