"""GET /api/external-rooms/messages: the stored messages of an outside platform's rooms, oldest first.

The CallSyne bridge has no database login. After a restart it rebuilds its ledger of threads from these rows
(services/orion-social-room-bridge/app/ledger.py ``restore``). An answer that is not complete must be an error: the bridge
would take a missing row for a message nobody answered, and answer it again.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query, Request

logger = logging.getLogger("orion-hub.external-rooms")
router = APIRouter(tags=["external-rooms"])

MAX_ROWS = 20_000
MESSAGES_SQL = (
    "SELECT platform, room_id, thread_id, transport_message_id, direction, sender_id, sender_name, sender_kind, text, "
    "transport_ts, created_at, reply_to_message_id, delivery_ok, metadata -> 'answers' AS answers "
    "FROM external_room_messages WHERE platform = $1 AND created_at > now() - $2::float8 * interval '1 hour' "
    "ORDER BY created_at, event_id LIMIT $3"
)


def _answers(value: Any) -> list[str]:
    """asyncpg gives jsonb as text."""
    found = json.loads(value) if isinstance(value, str) else value
    return [str(one) for one in found] if isinstance(found, list) else []


@router.get("/api/external-rooms/messages")
async def external_room_messages(
    request: Request, platform: str = Query(min_length=1, max_length=40), hours: float = Query(48.0, gt=0, le=720),
) -> Dict[str, Any]:
    pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="the database is not connected")
    try:
        rows = await pool.fetch(MESSAGES_SQL, platform, hours, MAX_ROWS + 1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("external_room_messages_unread platform=%s err=%s", platform, type(exc).__name__)
        raise HTTPException(status_code=503, detail="the stored messages could not be read") from exc
    if len(rows) > MAX_ROWS:
        raise HTTPException(status_code=503, detail=f"more than {MAX_ROWS} messages: ask for fewer hours")
    return {"messages": [{**dict(row), "answers": _answers(row["answers"])} for row in rows]}
