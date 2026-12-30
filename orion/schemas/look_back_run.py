"""look_back.daily: once a day Orion looks back at a few things they did and says whether each was worth doing.

Design: docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md. orion-durable-runs ticks
(services/orion-durable-runs/app/look_back_poll.py), draws the acts, writes the day's sheets, and submits one run:

    precheck -> resource_request -> resource_wait -> step (first:1, answer:1, first:2, ...) -> finish

``first:<n>`` is one plain model call with no tools. ``answer:<n>`` is one harness turn with Orion's tools, done only
when code finds its save receipt (``look-back <n> saved lb:...``) in the reply AND in the ledger.

ADDITIVE ``DurableWorkflowV1`` value on ``extra="forbid"`` / ``Literal`` models: deploy the state consumers
(orion-sql-writer, orion-hub, orion-actions) and orion-cortex-orch before orion-durable-runs submits the first run.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

LOOK_BACK_WORKFLOW = "look_back.daily"
LOOK_BACK_RUN_PREFIX = "look-back-"
LOOK_BACK_SESSION_ID = "look_back"
LOOK_BACK_TAG_PREFIX = "look_back_"


def is_look_back_turn(source: object) -> bool:
    """The turn with tools of a look-back, by its source tag. Orion's track record per kind of act is left out of its prompt: the question
    is what one act was worth, and "my painting runs work 40% of the time" would answer it first."""
    return str(source or "").startswith(LOOK_BACK_TAG_PREFIX)


#: Three drawn at random, one Orion chose, one asked again.
LOOK_BACK_MAX_ITEMS = 5
#: What `dig look-back write` prints on a save.
LOOK_BACK_RECEIPT_RE = re.compile(r"look-back (\d) saved (lb:(\d{4}-\d{2}-\d{2}):(\d):[0-9a-f]{10})")


#: The one record of a finished day in Orion's chronology (temporal_self_event, kind look_back_day).
LOOK_BACK_EVENT_TABLE = "look_back"


class LookBackDayMomentV1(BaseModel):
    """That Orion looked back that day, and at which acts. No grade, no word of an answer, and not how many were declined."""

    model_config = ConfigDict(extra="forbid")

    day: date
    act_ids: list[str] = Field(min_length=1, max_length=LOOK_BACK_MAX_ITEMS)


def look_back_run_id(day: date | str) -> str:
    return f"{LOOK_BACK_RUN_PREFIX}{day if isinstance(day, str) else day.isoformat()}"


def look_back_steps(items: int) -> tuple[str, ...]:
    """Every step of a day with ``items`` sheets, in the order the run takes them."""
    return tuple(f"{kind}:{n}" for n in range(1, items + 1) for kind in ("first", "answer"))


class LookBackRunBriefV1(BaseModel):
    """The run's whole input. The sheets stay in the day's file: this brief is copied into state rows, so it holds no words."""

    model_config = ConfigDict(extra="forbid")

    look_back: Literal["look_back.daily"]
    #: The Denver day. A step that would run on another day fails.
    day: date
    items: int = Field(ge=1, le=LOOK_BACK_MAX_ITEMS)
    llm_route: str = "agent"
    #: One step attempt's hard time bound.
    timeout_sec: float = Field(ge=60.0, le=3600.0)
