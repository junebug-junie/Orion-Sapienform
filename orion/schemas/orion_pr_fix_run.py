"""orion_pr_fix.orion_turn: Orion's fresh-session self-fix turn for a PR Orion authored.

When Orion (`orion-sapienform`) opens a pull request and their review round-up raises questions or
defects, Hub chains a fresh single-PR governor turn (this workflow) instead of letting Claude
keep-up take over the PR. Running in a new session avoids context rot from the review round-up and
keeps `session_roundup.orion_turn` read-only.

The turn runs inside `orion-harness-governor` behind the safe sandbox wall (Docker door,
`mesh_edge_hook` privacy guard, `pre_push.py`), with `gh_read_only=False` so Orion can checkout
their PR branch, edit, test, commit, and push fixes. A turn whose Hub vanished mid-reply ends the run
(`fail_when_lost` on the graph): its harness may still be writing, and a retry would be a second writer.

ADDITIVE ``DurableWorkflowV1`` value on ``extra="forbid"`` / ``Literal`` models: deploy
orion-sql-writer, orion-actions and orion-cortex-orch, then orion-durable-runs, then orion-hub LAST.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ORION_PR_FIX_WORKFLOW = "orion_pr_fix.orion_turn"
ORION_PR_FIX_STEP_KEY = "turn"
ORION_PR_FIX_TAG = "orion_pr_fix"
ORION_PR_FIX_PROMPT_MAX_CHARS = 120000
# How the error of a run starts when its turn was lost mid-reply (durable-runs' LOST_IN_FLIGHT). Hub then waits before it
# starts another fix turn: the lost harness may still be writing.
ORION_PR_FIX_LOST_ERROR = "lost_in_flight"

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")


def orion_pr_fix_run_id(pr_number: int, roundup_id: str) -> str:
    """Deterministic durable run id for one review-to-fix chain on PR ``pr_number``."""
    slug = _SAFE_TOKEN_RE.sub("-", str(roundup_id or "round").strip()).strip("-")[:40] or "round"
    return f"orion-pr-fix-pr{int(pr_number)}-{slug}"


def orion_pr_fix_folder(run_id: str) -> str:
    """The git worktree one fix turn works in, beside the shared checkout. The same for every try of one run."""
    return f"/mnt/orion-fcc/wt/{run_id}"


def orion_pr_fix_session_id(run_id: str) -> str:
    """Fresh session id per fix turn so review context never rots into the fix turn."""
    return f"orion_{run_id}"


class OrionPrFixBriefV1(BaseModel):
    """Input brief for ``orion_pr_fix.orion_turn``."""

    model_config = ConfigDict(extra="forbid")

    pr_fix: Literal["orion_pr_fix.orion_turn"]
    run_id: str = Field(min_length=6, max_length=80)
    thread_id: str = Field(min_length=1, max_length=64)
    pr_number: int = Field(ge=1)
    branch: str = Field(min_length=1, max_length=300)
    prompt: str = Field(min_length=1, max_length=ORION_PR_FIX_PROMPT_MAX_CHARS)
    session_id: str = Field(min_length=1, max_length=128)
    retrieval_query: Optional[str] = Field(default=None, max_length=1000)
    timeout_sec: float = Field(ge=60.0, le=7200.0)
    # The pull request's head commit when Hub submitted the run. The run is graded by whether the head moved. None: Hub
    # could not read it, and no fix can be proven.
    head_before: Optional[str] = Field(default=None, max_length=64)
