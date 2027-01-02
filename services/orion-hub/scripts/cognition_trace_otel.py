"""Stored Tempo id for a finished chat turn, after Hub's short cognition-trace cache drops it."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from orion.observability.otel_ids import valid_trace_id

logger = logging.getLogger("orion-hub.cognition_trace_otel")

_LOOKUP_SQL = """
SELECT otel_trace_id,
       "timestamp"
  FROM orion_scope.cognition_trace_otel
 WHERE correlation_id = $1
"""


class StoredLookupFailed(Exception):
    """The stored-id lookup could not run. Distinct from a turn that has no Tempo id."""


def _memory_pg_pool() -> Any:
    """Hub's shared asyncpg pool, or None if it is not up yet."""
    try:
        from . import main as hub_main

        state = getattr(getattr(hub_main, "app", None), "state", None)
        return getattr(state, "memory_pg_pool", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_pg_pool_lookup_failed err=%s", exc)
        return None


def _timestamp_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    text = str(value).strip()
    return text or None


async def stored_otel_trace_id(correlation_id: str) -> dict[str, str] | None:
    """Return the stored Tempo id and turn time, or None when this turn has no id.

    Raises StoredLookupFailed when the pool is down or the view cannot be read.
    """
    pool = _memory_pg_pool()
    if pool is None:
        logger.warning("stored_otel_trace_id_lookup_failed corr=%s err=pool_missing", correlation_id)
        raise StoredLookupFailed("pool_missing")
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(_LOOKUP_SQL, correlation_id)
    except StoredLookupFailed:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("stored_otel_trace_id_lookup_failed corr=%s err=%s", correlation_id, exc)
        raise StoredLookupFailed(str(exc)) from exc
    if row is None:
        return None
    raw = row["otel_trace_id"] if not isinstance(row, dict) else row.get("otel_trace_id")
    tid = valid_trace_id(raw)
    if not tid:
        return None
    stamp = row["timestamp"] if not isinstance(row, dict) else row.get("timestamp")
    out = {"otel_trace_id": tid}
    text = _timestamp_text(stamp)
    if text:
        out["timestamp"] = text
    return out
