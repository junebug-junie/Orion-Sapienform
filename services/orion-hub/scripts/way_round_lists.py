"""Hub's reads for The way round, part 6b: what a reading and a chat turn are told about Orion's live beliefs and wants.

The words are pure (orion/way_round/lists.py). Both reads only read, and a read that fails or is late gives "": the prompt is then the
one without the list. Only with WAY_ROUND_SEATS_ENABLED."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Optional

from orion.wants.story import held_wants
from orion.way_round.lists import (
    HELD_WANT_EVENTS_SQL, LIVE_NON_SELF_PRIORS_CYPHER, SESSION_TURNS, chat_block, chat_wants, reading_block, session_refs,
)

logger = logging.getLogger("hub.way_round_lists")

GRAPH_SEC = 3.0
READ_SEC = 5.0
CHAT_SEC = 2.0

SESSION_TURNS_SQL = f"""
SELECT id, correlation_id, reply_turn_id FROM chat_history_log
WHERE session_id = :sid ORDER BY created_at DESC LIMIT {SESSION_TURNS}
"""
# The conversations those turns became. A touch of a want names a conversation, not a turn.
EPISODES_SQL = """
SELECT DISTINCT 'episode:' || m.episode_id AS ref
FROM episode_memory_evidence v JOIN episode_memory m ON m.memory_id = v.memory_id
WHERE v.source_id = ANY(:ids) AND v.source_kind IN ('chat_prompt', 'chat_response') AND m.episode_id IS NOT NULL
"""
# A touch that Orion marked "not about this want" ties nothing.
TOUCHES_SQL = """
SELECT t.want_id, t.record_ref FROM orion_want_touch t
WHERE t.want_id = ANY(:wants) AND COALESCE((
  SELECT m.about_this FROM orion_want_touch_mark m WHERE m.touch_id = t.touch_id ORDER BY m.stored_at DESC, m.mark_id DESC LIMIT 1), true)
"""


def reading_list(pool_of: Callable[[], Any], reader_of: Callable[[], Any]) -> Callable[[], Awaitable[str]]:
    """The block for one reading's prompt. ``pool_of``: Hub's asyncpg pool. ``reader_of``: a WorldviewReader, or None."""
    async def beliefs() -> list[dict]:
        reader = reader_of()
        return [] if reader is None else await asyncio.wait_for(asyncio.to_thread(reader.query, LIVE_NON_SELF_PRIORS_CYPHER), GRAPH_SEC)

    async def wants() -> list:
        pool = pool_of()
        if pool is None:
            return []
        async with pool.acquire(timeout=READ_SEC) as conn:
            return held_wants([dict(r) for r in await conn.fetch(HELD_WANT_EVENTS_SQL, timeout=READ_SEC)])

    async def block() -> str:
        got = await asyncio.gather(beliefs(), wants(), return_exceptions=True)
        for what, value in zip(("beliefs", "wants"), got):
            if isinstance(value, BaseException):
                logger.warning("way_round_reading_list_unread what=%s err=%s: %s", what, type(value).__name__, str(value)[:200])
        return reading_block(*([] if isinstance(v, BaseException) else v for v in got))

    return block


def fetch_chat_block(session_id: str) -> str:
    """Sync. "" when no want is tied to this session."""
    from sqlalchemy import text

    from orion.grammar.promise_view import _engine

    engine = _engine()
    if engine is None:
        return ""
    with engine.connect() as conn:
        events = [dict(r) for r in conn.execute(text(HELD_WANT_EVENTS_SQL)).mappings()]
        held = held_wants(events)
        if not held:
            return ""
        turns = [dict(r) for r in conn.execute(text(SESSION_TURNS_SQL), {"sid": session_id}).mappings()]
        if not turns:
            return ""
        refs = session_refs(turns)
        refs |= {str(r["ref"]) for r in conn.execute(text(EPISODES_SQL), {"ids": [str(t["id"]) for t in turns]}).mappings()}
        touches = [dict(r) for r in conn.execute(text(TOUCHES_SQL), {"wants": [w.want_id for w in held]}).mappings()]
    return chat_block(chat_wants(events, held, touches, refs))


async def chat_wants_block(session_id: Optional[str], *, correlation_id: Optional[str] = None) -> str:
    sid = str(session_id or "").strip()
    if not sid:
        return ""
    try:
        return await asyncio.wait_for(asyncio.to_thread(fetch_chat_block, sid), CHAT_SEC)
    except Exception as exc:  # noqa: BLE001 -- the turn goes on without it
        logger.warning("way_round_chat_wants_unread corr=%s err=%s: %s", correlation_id, type(exc).__name__, str(exc)[:200])
        return ""


__all__ = ["chat_wants_block", "fetch_chat_block", "reading_list"]
