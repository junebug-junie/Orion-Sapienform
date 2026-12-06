"""SQL mirror for one review brief. The pending row is Hub's. This module only completes it.

Table: ``body_change_review_event`` (manual_migration_body_change_review_event_v1.sql).
The pool is the service's psycopg pool (autocommit, dict rows).
"""
from __future__ import annotations

from typing import Any

from psycopg.types.json import Jsonb

_LOAD = """
SELECT turn_id, brief_id, pr_number, thread_id, roundup_id, round_index, status,
       correlation_id, mapped_head_sha, prompt_body_map, fence_json, occurred_at
FROM body_change_review_event
WHERE turn_id = %s
"""

_MARK = """
UPDATE body_change_review_event
SET status = 'written', brief_id = %s, payload_json = %s, written_at = %s, updated_at = now()
WHERE turn_id = %s
"""


async def load_pending(pool: Any, turn_id: str) -> dict | None:
    async with pool.connection() as conn:
        row = await (await conn.execute(_LOAD, (turn_id,))).fetchone()
    return dict(row) if row else None


async def mark_written(pool: Any, turn_id: str, brief_id: str, payload: dict, written_at: str) -> None:
    """Set the mirror to written. Raises LookupError when the pending row is gone."""
    async with pool.connection() as conn:
        cur = await conn.execute(_MARK, (brief_id, Jsonb(payload), written_at, turn_id))
    if getattr(cur, "rowcount", 1) == 0:
        raise LookupError(f"pending row missing at mirror: {turn_id}")
