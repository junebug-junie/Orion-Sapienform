"""session_roundup.orion_turn: Orion's periodic read (every 15 min) of the messages coding sessions sent, as one durable run.

Hub's round-up loop (services/orion-hub/scripts/session_roundup_loop.py) holds every message a coding
session sends for the bucket. Once a bucket (15 min), when at least one thread is held, it submits runs of this
workflow (at most HUB_SESSION_ROUNDUP_MAX_CONCURRENT in flight): each is one harness turn whose prompt holds as many
held threads as fit, and whose reply is Orion's questions per thread. No thread is in two rounds at once. Run id ``session-roundup-<utc bucket start, YYYYmmddTHHMM>`` (``-r<k>`` for the bucket's k-th round when
Hub runs several at once): fixed before submit, so a Hub restart cannot submit twice.

The graph is the single-step harness graph consult.orion_turn uses
(services/orion-durable-runs/app/harness_smoke_graph.py); Hub reads the step's full text back from
``GET /runs/{run_id}``. Its own workflow and act family (``durable.session_roundup``), so it never
spends the consult family's budget.

ADDITIVE ``DurableWorkflowV1`` value on ``extra="forbid"`` / ``Literal`` models: deploy the state
consumers (orion-sql-writer, orion-actions) and orion-cortex-orch, then orion-durable-runs, then
orion-hub LAST. Hub is the only producer and submits only after it is deployed.

Design: docs/superpowers/specs/2026-11-15-session-threads-design.md.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

SESSION_ROUNDUP_WORKFLOW = "session_roundup.orion_turn"
SESSION_ROUNDUP_STEP_KEY = "turn"
# Hub's turn ``source`` for round-up turns.
SESSION_ROUNDUP_TAG = "session_roundup"
# The most text one round-up prompt may hold (chars). Hub's own budget stays under it.
SESSION_ROUNDUP_PROMPT_MAX_CHARS = 120000


_RUN_ID_RE = re.compile(r"^session-roundup-(\d{8}T\d{4})(?:-r([2-9]|[1-9]\d+))?$")


def session_roundup_run_id(bucket_start: datetime, slot: int = 1) -> str:
    """Deterministic: one durable run per round-up bucket and slot. ``bucket_start`` is the UTC start of the
    bucket (15 minutes by default) the round belongs to. Slot 1 is the bucket's first round and keeps the old id
    (``session-roundup-<bucket>``); Hub runs several rounds at once (HUB_SESSION_ROUNDUP_MAX_CONCURRENT), and
    slot k > 1 is ``session-roundup-<bucket>-r<k>``. Hub writes the id on the round's threads before it submits,
    so a restart resubmits the same id and durable-runs keeps the run it has."""
    if int(slot) < 1:
        raise ValueError(f"slot must be >= 1, got {slot}")
    base = "session-roundup-" + bucket_start.astimezone(timezone.utc).strftime("%Y%m%dT%H%M")
    return base if int(slot) == 1 else f"{base}-r{int(slot)}"


def session_roundup_bucket(run_id: str) -> Optional[datetime]:
    """The UTC bucket start a round-up run id belongs to (any slot), or None when it is not a round-up id."""
    m = _RUN_ID_RE.match(str(run_id or ""))
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M").replace(tzinfo=timezone.utc)


def session_roundup_session_id(roundup_id: str) -> str:
    """Orion's own session for one round: none of Juniper's chats, and no carry between rounds."""
    return f"orion_{roundup_id}"


def is_session_roundup_session_id(session_id: Optional[str]) -> bool:
    """True for a round-up turn's session (``session_roundup_session_id``). Services that only see the session id
    (orion-mind) use it to keep round-up work off lanes it must never use (circe gpu3, issue #4131)."""
    return str(session_id or "").startswith("orion_session-roundup-")


class SessionRoundupBriefV1(BaseModel):
    """The turn's whole input. ``roundup`` is a required literal so this brief can never be confused
    with another member of ``DurableRunRequestV1.brief``'s union (they all forbid unknown keys)."""

    model_config = ConfigDict(extra="forbid")

    roundup: Literal["session_roundup.orion_turn"]
    roundup_id: str = Field(min_length=1, max_length=64)
    thread_ids: list[str] = Field(min_length=1, max_length=50)
    prompt: str = Field(min_length=1, max_length=SESSION_ROUNDUP_PROMPT_MAX_CHARS)
    session_id: str = Field(min_length=1, max_length=128)
    # What recall searches for: the threads' titles, not the whole prompt.
    retrieval_query: Optional[str] = Field(default=None, max_length=1000)
    # The step's budget per attempt (the attempt timer and Hub's turn limit derive from it). Up to 2 h: Hub
    # gives Orion up to an hour of tool-loop time per review, plus warm-up and the finalize reserve (4320 s).
    # Raising this cap is consumer-first: deploy orion-durable-runs before Hub sends a brief above 3600.
    timeout_sec: float = Field(ge=60.0, le=7200.0)
