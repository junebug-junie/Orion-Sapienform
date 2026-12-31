"""The reply a durable chat message already has (issue #5664).

A run's attempt can save its reply and then lose the answer to durable-runs: Hub restarted, or the RPC did. The next
attempt must hand back that reply, not ask the model for a second one that is then thrown away.

Reads only. Database errors propagate; the caller decides.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

from orion.schemas.chat_turn_run import chat_turn_run_id
from orion.schemas.harness_finalize import HarnessRunV1

logger = logging.getLogger("orion.hub.durable_chat_reply")

ATTEMPT_RECORD_MISSING = "attempt_record_missing"

_SAVED_SQL = """
SELECT response, reply_turn_id, reply_attempt FROM chat_history_log
WHERE id = $1::text AND reply_run_id = $2::text AND coalesce(response, '') <> ''
"""
_RUN_SQL = "SELECT run_artifact FROM harness_turn_trace WHERE correlation_id = $1::text"


@dataclass(frozen=True)
class SavedReply:
    text: str
    turn_id: Optional[str]
    attempt: Optional[int]


async def saved_reply(pool: Any, *, chat_correlation_id: str) -> Optional[SavedReply]:
    """The reply this message's own run saved, or None."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(_SAVED_SQL, chat_correlation_id, chat_turn_run_id(chat_correlation_id))
    if row is None:
        return None
    return SavedReply(text=str(row["response"]), turn_id=row["reply_turn_id"], attempt=row["reply_attempt"])


async def attempt_run(pool: Any, turn_id: Optional[str]) -> Optional[HarnessRunV1]:
    """One attempt's own record, or None when there is none or it can not be read as one."""
    if not turn_id:
        return None
    async with pool.acquire() as conn:
        row = await conn.fetchrow(_RUN_SQL, turn_id)
    raw = row["run_artifact"] if row is not None else None
    try:
        return HarnessRunV1.model_validate(json.loads(raw) if isinstance(raw, str) else raw) if raw else None
    except ValueError:
        logger.warning("durable_chat_attempt_record_unreadable turn=%s", turn_id, exc_info=True)
        return None


def run_with_text(run: Optional[HarnessRunV1], *, turn_id: str, text: str) -> HarnessRunV1:
    """``run`` saying ``text``: what is saved must be what she read. A bare record when the attempt left none."""
    if run is None:
        return HarnessRunV1(correlation_id=turn_id, final_text=text, finalize_ran=False, step_count=0,
                            compliance_verdict="partial", grounding_status=ATTEMPT_RECORD_MISSING)
    return run.model_copy(update={"final_text": text})


__all__ = ["SavedReply", "attempt_run", "run_with_text", "saved_reply"]
