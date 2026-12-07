"""SQL mirror for one review brief. The pending row is Hub's. This module completes it
or marks it failed.

Table: ``body_change_review_event`` (manual_migration_body_change_review_event_v1.sql).
The pool is the service's psycopg pool (autocommit, dict rows).
"""
from __future__ import annotations

import logging
from typing import Any

from psycopg.types.json import Jsonb

logger = logging.getLogger("orion-durable-runs.pr_review_brief_store")

_LOAD = """
SELECT turn_id, brief_id, pr_number, thread_id, roundup_id, round_index, status,
       correlation_id, mapped_head_sha, prompt_body_map, prompt_files, atlas_unavailable,
       fence_json, reason, occurred_at
FROM body_change_review_event
WHERE turn_id = %s
"""

_MARK = """
UPDATE body_change_review_event
SET status = 'written', brief_id = %s, payload_json = %s, written_at = %s,
    reason = COALESCE(NULLIF(%s, ''), reason), updated_at = now()
WHERE turn_id = %s
"""

_FAIL = """
UPDATE body_change_review_event
SET status = 'failed', reason = %s, updated_at = now()
WHERE turn_id = %s AND status = 'pending'
"""


async def load_pending(pool: Any, turn_id: str) -> dict | None:
    async with pool.connection() as conn:
        row = await (await conn.execute(_LOAD, (turn_id,))).fetchone()
    return dict(row) if row else None


async def mark_written(pool: Any, turn_id: str, brief_id: str, payload: dict, written_at: str) -> None:
    """Set the mirror to written. Raises LookupError when the pending row is gone.

    A non-empty ``refusal_reason`` on the payload is stored in ``reason``. An empty one
    leaves a reason Hub already wrote (a fence that did not parse).
    """
    reason = ""
    if isinstance(payload, dict) and payload.get("refusal_reason"):
        reason = str(payload["refusal_reason"])[:500]
    async with pool.connection() as conn:
        cur = await conn.execute(_MARK, (brief_id, Jsonb(payload), written_at, reason, turn_id))
    if getattr(cur, "rowcount", 1) == 0:
        raise LookupError(f"pending row missing at mirror: {turn_id}")


async def mark_failed(pool: Any, turn_id: str, reason: str) -> None:
    """Mark a loaded pending row failed and store ``reason``. A missing or written row stays."""
    text = str(reason or "")[:500]
    logger.info("review_brief_row_failed turn_id=%s reason=%s", turn_id, text[:200])
    async with pool.connection() as conn:
        await conn.execute(_FAIL, (text, turn_id))
