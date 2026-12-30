"""The Hub's read of the conversation threads, before each of Juniper's turns (orion/memory/threads/block.py renders it).

It never raises into a turn and never holds one up for more than a second. A read that fails, hangs, or has no database gives a
block that says threads could not be read, so Orion does not take "broken" for "nothing open". ``None`` means there is no block at
all: this is not Juniper's own chat, or the switch is off.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from orion.memory.threads.block import READ_BACK, ThreadsBlock, kept_from_rows, render_block, unread_block
from orion.memory.threads.checks import cut_pairs
from orion.memory.threads.fold import TELLING_REF, fold
from orion.memory.threads.source import NOT_HERS, OTHER_SESSIONS
from orion.memory.threads.store import columns, from_row
from orion.regulation.juniper_turns import is_browser_surface_turn
from orion.schemas.chat_thread import ChatThreadV1, ThreadMoveV1

logger = logging.getLogger("orion.hub.chat_threads")

READ_TIMEOUT_SEC = 1.0
# A thread that nobody touched for this long can only be resting or settled, and the dig still lists it. The table only grows.
TOUCHED_WITHIN = timedelta(days=90)
# Of those, the newest. Beside them, whatever their age: doubts that nothing has answered, and questions about a telling that nothing has
# answered. The others are counted on the block's last line.
NEWEST, DOUBTED, TELLINGS = 120, 30, 10
# All moves of what was picked and joined. More than this is one tangle of joins: the block then says it could not be read, and is not worked
# out from half a thread. Measured with a year of invented moves (tests/test_reads_pg.py): some 700 are read.
MOST_MOVES = 6000
UNSAVED_AFTER = timedelta(minutes=30)      # a durable message with no saved row by then lost its reply. Its words are still kept

# Which threads are read: those, then every thread joined to one of them, to the end. A state is always folded from whole threads. A row is
# saved after it was said, so created_at finds all that was said lately, and said_at says which was last. Whether something was answered is told
# here on the side of reading one too many, because only the fold knows: words that Orion placed answer no doubt, and neither does a fix that
# they took back (``undone``), also when they did so from the other thread it touched. ``not_read`` leaves out what Orion let go, and one of every two threads that were joined.
PICK_SQL = f"""
WITH RECURSIVE undone AS MATERIALIZED (
         SELECT DISTINCT t.fix_id FROM chat_thread_move c JOIN chat_thread_move t ON t.move_id = c.responds_to WHERE c.kind = 'cut' AND t.fix_id IS NOT NULL),
     picked AS (
         (SELECT thread_id FROM chat_thread_move WHERE created_at >= $1 AND thread_id IS NOT NULL
          GROUP BY thread_id ORDER BY max(said_at) DESC, thread_id LIMIT {NEWEST})
         UNION (SELECT d.thread_id FROM chat_thread_move d WHERE d.kind = 'doubts' AND d.thread_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM chat_thread_move a WHERE a.thread_id = d.thread_id AND a.seq > d.seq AND a.made_by = 'orion'
                    AND a.fix_id NOT IN (SELECT fix_id FROM undone)
                    AND (a.kind IN ('cut', 'cut_cause', 'join', 'split', 'settle', 'reopen', 'let_go')
                         OR (a.kind = 'stands' AND (a.responds_to IS NULL OR a.responds_to IS NOT DISTINCT FROM d.responds_to))))
                GROUP BY d.thread_id ORDER BY max(d.said_at) DESC LIMIT {DOUBTED})
         UNION (SELECT q.thread_id FROM chat_thread_move q WHERE q.source_ref LIKE '{TELLING_REF}%' AND q.kind = 'asks' AND q.thread_id IS NOT NULL
                AND NOT EXISTS (SELECT 1 FROM chat_thread_move a WHERE a.thread_id = q.thread_id AND a.seq > q.seq
                                AND a.kind IN ('changed', 'settle', 'let_go') AND a.fix_id NOT IN (SELECT fix_id FROM undone))
                GROUP BY q.thread_id ORDER BY max(q.said_at) DESC LIMIT {TELLINGS})),
     joined AS (SELECT thread_id FROM picked
                UNION SELECT x.thread_id FROM joined j CROSS JOIN LATERAL (
                    SELECT other_thread AS thread_id FROM chat_thread_move WHERE thread_id = j.thread_id AND other_thread IS NOT NULL
                    UNION ALL SELECT thread_id FROM chat_thread_move WHERE other_thread = j.thread_id AND thread_id IS NOT NULL) x),
     gone AS (SELECT CASE WHEN o.created_at > t.created_at THEN o.thread_id ELSE t.thread_id END AS thread_id
              FROM chat_thread_move m JOIN chat_thread t ON t.thread_id = m.thread_id JOIN chat_thread o ON o.thread_id = m.other_thread
              WHERE m.kind = 'join' AND (m.fix_id IS NULL OR m.fix_id NOT IN (SELECT fix_id FROM undone))
              AND m.move_id NOT IN (SELECT responds_to FROM chat_thread_move WHERE kind = 'cut' AND responds_to IS NOT NULL)
              UNION SELECT thread_id FROM chat_thread_move WHERE kind IN ('let_go', 'reopen') AND thread_id IS NOT NULL AND fix_id NOT IN (SELECT fix_id FROM undone)
                    GROUP BY thread_id HAVING max(seq) FILTER (WHERE kind = 'let_go') > coalesce(max(seq) FILTER (WHERE kind = 'reopen'), 0))
SELECT array_agg(j.thread_id) AS ids,
       (SELECT count(*) FROM chat_thread) - (SELECT count(*) FROM (SELECT thread_id FROM joined UNION SELECT thread_id FROM gone) x) AS not_read
FROM joined j
"""
# Lost for good: the keeper gave a row to a message, or to a reply that was saved late, that nobody read in 72 hours. HEALTH_SQL does not go back
# that far. The newest read of a message says it.
MISSED_SQL = """
SELECT count(*) AS n FROM (SELECT turn_id FROM chat_thread_keep GROUP BY turn_id
                           HAVING max(finished_at) FILTER (WHERE outcome = 'missed') >= $1 AND (array_agg(outcome ORDER BY read_no DESC))[1] = 'missed') x
"""
THREADS_SQL = "SELECT thread_id, title, opened_turn, created_at FROM chat_thread WHERE thread_id = ANY($1::uuid[])"
MOVES_SQL = f"""
SELECT move_id, seq, thread_id, kind, turn_id, side, quote, owed_by, closes, responds_to, other_move, other_turn, other_thread,
       source_ref, because, made_by, made_in_turn, fix_id, right_place, said_at, created_at
FROM chat_thread_move WHERE thread_id = ANY($1::uuid[]) LIMIT {MOST_MOVES + 1}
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


class TooManyMoves(RuntimeError):
    """What was picked and joined holds more moves than a turn may wait for."""


async def _read(pool: Any, now: datetime) -> ThreadsBlock:
    async with pool.acquire() as conn:
        # Compiling this query took 0.8 s once a year of moves was in, and running it takes 0.05. The pool resets this when it takes the connection back.
        await conn.fetch("SELECT set_config('jit', 'off', false)")
        picked = (await conn.fetch(PICK_SQL, now - TOUCHED_WITHIN))[0]
        ids = picked["ids"] or []
        threads = await conn.fetch(THREADS_SQL, ids)
        moves = await conn.fetch(MOVES_SQL, ids)
        fixes = await conn.fetch(FIXES_SQL)
        saved = await conn.fetch(HEALTH_SQL, now - READ_BACK, now - UNSAVED_AFTER)
        missed = (await conn.fetch(MISSED_SQL, now - READ_BACK))[0]["n"]

    if len(moves) > MOST_MOVES:
        raise TooManyMoves

    def build() -> ThreadsBlock:
        states = fold([from_row(ThreadMoveV1, r) for r in moves], now, [from_row(ChatThreadV1, r) for r in threads])
        return render_block(states.values(), cut_pairs(from_row(ThreadMoveV1, r) for r in fixes), replace(kept_from_rows([dict(r) for r in saved], now), never_read=missed), now,
                            not_read=picked["not_read"])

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


def _is_on(settings: Any) -> bool:
    return bool(getattr(settings, "CHAT_THREADS_BLOCK_ENABLED", False))


def request_fields(block: Optional[ThreadsBlock], *, settings: Any) -> dict[str, Any]:
    """What goes to the governor. ``chat_threads_hub`` says what the Hub did, so that no block is not taken for a lost one."""
    if block is None:
        return {"chat_threads_hub": "not_hers" if _is_on(settings) else "off"}
    return {"chat_threads_hub": "sent", "chat_threads_block": block.text, "chat_thread_ids": list(block.thread_ids), "chat_threads_health": block.health}


async def threads_for_turn(payload: Mapping[str, Any] | None, *, settings: Any, correlation_id: str, utterance_origin: str | None,
                           turn_origin: str | None = None, session_id: str | None = None) -> Optional[ThreadsBlock]:
    if not _is_on(settings):
        return None
    if not wants_threads(payload, utterance_origin=utterance_origin, turn_origin=turn_origin, session_id=session_id):
        return None
    return await load_block(correlation_id)


__all__ = ["load_block", "request_fields", "threads_for_turn", "use_pool", "wants_threads"]
