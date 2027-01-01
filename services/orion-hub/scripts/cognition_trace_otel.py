"""Stored Tempo id for a finished chat turn, after Hub's short cognition-trace cache drops it."""
from __future__ import annotations

import logging
from typing import Any

from orion.observability.otel_ids import valid_trace_id

logger = logging.getLogger("orion-hub.cognition_trace_otel")

_LOOKUP_SQL = """
SELECT otel_trace_id
  FROM orion_scope.cognition_trace_otel
 WHERE correlation_id = $1
"""


def _memory_pg_pool() -> Any:
    """Hub's shared asyncpg pool, or None if it is not up yet."""
    try:
        from . import main as hub_main

        state = getattr(getattr(hub_main, "app", None), "state", None)
        return getattr(state, "memory_pg_pool", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_pg_pool_lookup_failed err=%s", exc)
        return None


async def stored_otel_trace_id(correlation_id: str) -> str | None:
    """Return the 32-hex Tempo id stored for this correlation, or None."""
    pool = _memory_pg_pool()
    if pool is None:
        return None
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(_LOOKUP_SQL, correlation_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("stored_otel_trace_id_lookup_failed corr=%s err=%s", correlation_id, exc)
        return None
    if row is None:
        return None
    raw = row["otel_trace_id"] if not isinstance(row, dict) else row.get("otel_trace_id")
    return valid_trace_id(raw)
