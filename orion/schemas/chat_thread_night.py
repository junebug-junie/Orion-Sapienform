"""memory.thread_night: one durable run a Denver night, in which Orion looks back over a day's chat and tells its threads again.

Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md, section 5. The row it writes is ``ThreadNightV1``
(orion/schemas/chat_thread.py). The producer is orion-durable-runs' own clock (app/thread_night_poll.py).
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

THREAD_NIGHT_WORKFLOW = "memory.thread_night"
THREAD_NIGHT_RUN_PREFIX = "thread-night-"


def base_run_id(day: date) -> str:
    return f"{THREAD_NIGHT_RUN_PREFIX}{day.isoformat()}"


class ThreadNightBriefV1(BaseModel):
    """``thread_night`` is a required literal: it keeps this brief from matching another workflow's in the request union."""

    model_config = ConfigDict(extra="forbid")

    thread_night: Literal["memory.thread_night"]
    day: date                                          # the Denver day looked back over. It is over
    start_by: Optional[AwareDatetime] = None           # with no call made by then it waits for the next night. None: started by hand
    llm_route: str = Field(default="memory_distill", min_length=1)
    timeout_sec: float = Field(default=90.0, gt=0)     # of one call
    work_sec: float = Field(default=1800.0, gt=0)      # of the whole night, from its first call


__all__ = ["THREAD_NIGHT_RUN_PREFIX", "THREAD_NIGHT_WORKFLOW", "ThreadNightBriefV1", "base_run_id"]
