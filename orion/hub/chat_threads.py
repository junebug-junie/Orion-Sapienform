"""The Hub's read of the conversation threads, before each of Juniper's turns (orion/memory/threads/block.py renders it).

It never raises into a turn and never holds one up for more than a second. A read that fails, hangs, or has no database gives a
block that says threads could not be read, so Orion does not take "broken" for "nothing open". ``None`` means there is no block at
all: this is not Juniper's own chat, or the switch is off.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from orion.memory.threads.block import READ_BACK, ThreadsBlock, kept_from_rows, render_block, unread_block
from orion.memory.threads.checks import cut_pairs
from orion.memory.threads.fold import fold
from orion.memory.threads.source import NOT_HERS, OTHER_SESSIONS
from orion.memory.threads.store import columns, from_row
from orion.regulation.juniper_turns import is_browser_surface_turn
from orion.schemas.chat_thread import ChatThreadV1, ThreadMoveV1

logger = logging.getLogger("orion.hub.chat_threads")

READ_TIMEOUT_SEC = 1.0
# A thread that nobody touched for this long can only be resting or settled, and the dig still lists it. The table only grows.
TOUCHED_WITHIN = timedelta(days=90)
UNSAVED_AFTER = timedelta(minutes=30)      # a durable message with no saved row by then lost its reply. Its words are still kept

# Threads touched lately, those joined to them, and every move of all of them: a state is always folded from the whole thread.
_LATELY = """
WITH RECURSIVE pairs AS (SELECT thread_id AS a, other_thread AS b FROM chat_thread_move WHERE thread_id IS NOT NULL AND other_thread IS NOT NULL),
     joined AS (SELECT thread_id FROM chat_thread_move WHERE thread_id IS NOT NULL AND (said_at >= $1 OR created_at >= $1)
                UNION SELECT CASE WHEN p.a = j.thread_id THEN p.b ELSE p.a END FROM joined j JOIN pairs p ON j.thread_id IN (p.a, p.b))
"""
THREADS_SQL = _LATELY + "SELECT t.thread_id, t.title, t.opened_turn, t.created_at FROM chat_thread t JOIN joined USING (thread_id)"
MOVES_SQL = _LATELY + """
SELECT m.move_id, m.seq, m.thread_id, m.kind, m.turn_id, m.side, m.quote, m.owed_by, m.closes, m.responds_to, m.other_move, m.other_turn, m.other_thread,
       m.source_ref, m.because, m.made_by, m.made_in_turn, m.fix_id, m.right_place, m.said_at, m.created_at
FROM chat_thread_move m JOIN joined USING (thread_id) ORDER BY m.seq
"""
# Every fix of Orion's and the two ends of each cut cause, however old. A cause can be cut in a thread nobody touched since, while another
# thread that rests on the same two messages still says it in its title.
FIXES_SQL = f"""
SELECT {', '.join(columns(ThreadMoveV1))}, seq FROM chat_thread_move
WHERE made_by = 'orion' OR move_id IN (SELECT unnest(ARRAY[responds_to, other_move]) FROM chat_thread_move WHERE kind = 'cut_cause') ORDER BY seq
"""
# Counted from the saved chat, never from keep rows alone: a keeper that was never woken leaves none. A message that nothing answered is
# counted whatever its path says: the Hub sets that to "live" when it gives the message up.
HEALTH_SQL = """
SELECT h.correlation_id, h.source, h.session_id, h.turn_origin,
       CASE WHEN jsonb_typeof(h.client_meta) = 'object' THEN h.client_meta - 'outreach_provenance' END AS client_meta,
       h.created_at AT TIME ZONE 'UTC' AS said_at, coalesce(btrim(h.prompt), '') <> '' AS has_prompt,
       coalesce(btrim(h.response), '') <> '' AS has_reply, false AS durable_only, k.outcome, k.attempts, k.asked_at
FROM chat_history_log h
LEFT JOIN LATERAL (SELECT outcome, attempts, asked_at FROM chat_thread_keep WHERE turn_id = h.correlation_id ORDER BY read_no DESC LIMIT 1) k ON true
WHERE h.created_at >= $1::timestamptz AT TIME ZONE 'UTC' AND h.correlation_id IS NOT NULL
UNION ALL
SELECT p.chat_correlation_id, NULL, p.session_id, NULL, NULL, p.claimed_at, true, false, true, k.outcome, k.attempts, k.asked_at
FROM chat_turn_path p
LEFT JOIN LATERAL (SELECT outcome, attempts, asked_at FROM chat_thread_keep WHERE turn_id = p.chat_correlation_id ORDER BY read_no DESC LIMIT 1) k ON true
WHERE coalesce(btrim(p.message), '') <> '' AND p.claimed_at >= $1 AND p.claimed_at < $2
  AND NOT EXISTS (SELECT 1 FROM chat_history_log h WHERE h.id = p.chat_correlation_id OR h.correlation_id = p.chat_correlation_id)
"""

_pool: Callable[[], Any] = lambda: None


def use_pool(provider: Callable[[], Any]) -> None:
    """The Hub calls this at start, with a function that gives its one asyncpg pool."""
    global _pool
    _pool = provider


def wants_threads(payload: Mapping[str, Any] | None, *, utterance_origin: str | None, turn_origin: str | None = None,
                  session_id: str | None = None) -> bool:
    """``is_juniper_chat`` for a turn that has no saved row yet. When it cannot tell, the answer is no.

    The ingress says who spoke (``utterance_origin``), and only a page of the Hub sends a surface. A guest at the game page has a
    history source of their own. At the car somebody else may be speaking."""
    payload = payload or {}
    return (utterance_origin == "juniper" and is_browser_surface_turn(payload)
            and not (turn_origin or payload.get("turn_origin") or payload.get("audio_origin") == "car")
            and not any(payload.get(k) for k in NOT_HERS) and not str(session_id or "").startswith(OTHER_SESSIONS))


async def _read(pool: Any, now: datetime) -> ThreadsBlock:
    async with pool.acquire() as conn:
        threads = await conn.fetch(THREADS_SQL, now - TOUCHED_WITHIN)
        moves = await conn.fetch(MOVES_SQL, now - TOUCHED_WITHIN)
        fixes = await conn.fetch(FIXES_SQL)
        saved = await conn.fetch(HEALTH_SQL, now - READ_BACK, now - UNSAVED_AFTER)

    def build() -> ThreadsBlock:
        states = fold([from_row(ThreadMoveV1, r) for r in moves], now, [from_row(ChatThreadV1, r) for r in threads])
        return render_block(states.values(), cut_pairs(from_row(ThreadMoveV1, r) for r in fixes), kept_from_rows([dict(r) for r in saved], now), now)

    return await asyncio.to_thread(build)


_late: set[asyncio.Task] = set()      # reads nobody waits for any more. Kept here so that they are not dropped half way


def _forget(task: asyncio.Task) -> None:
    _late.discard(task)
    if not task.cancelled():
        task.exception()      # looked at, so that asyncio does not log it with its words


async def _within(read: Any, timeout_sec: float) -> ThreadsBlock:
    """``asyncio.wait_for`` waits for a cancelled read to clean up, and that needs an answer from the database. One that is frozen would
    hold the turn for as long. So a read that is late is cancelled and left."""
    task = asyncio.ensure_future(read)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout_sec)
        if not done:
            raise TimeoutError
        return task.result()
    finally:
        if not task.done():
            _late.add(task)
            task.add_done_callback(_forget)
            task.cancel()


async def load_block(correlation_id: str, now: datetime | None = None, *, pool: Any = None, timeout_sec: float = READ_TIMEOUT_SEC) -> ThreadsBlock:
    """The block for one of Juniper's turns. One log line on every call, with counts and ids only."""
    now = now or datetime.now(timezone.utc)
    try:
        pool = pool if pool is not None else _pool()
        if pool is None:
            raise RuntimeError("the Hub has no database pool")
        block = await _within(_read(pool, now), timeout_sec)
    except Exception as exc:  # noqa: BLE001 -- incl. the timeout. Only the kind of error: a message can hold a value from a row
        logger.error("chat_threads_unread corr=%s reason=%s", correlation_id, type(exc).__name__)
        return unread_block()
    logger.info("chat_threads corr=%s health=%s shown=%d chars=%d", correlation_id, block.health, len(block.thread_ids), len(block.text))
    return block


async def threads_for_turn(payload: Mapping[str, Any] | None, *, settings: Any, correlation_id: str, utterance_origin: str | None,
                           turn_origin: str | None = None, session_id: str | None = None) -> Optional[ThreadsBlock]:
    if not bool(getattr(settings, "CHAT_THREADS_BLOCK_ENABLED", True)):
        return None
    if not wants_threads(payload, utterance_origin=utterance_origin, turn_origin=turn_origin, session_id=session_id):
        return None
    return await load_block(correlation_id)


__all__ = ["load_block", "threads_for_turn", "use_pool", "wants_threads"]
