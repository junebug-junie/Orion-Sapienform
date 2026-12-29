"""Which path answers a chat message: a durable run, or live chat. Never both (issue #5683).

Hub is the only writer of ``chat_turn_path``. Three steps, each one atomic statement:

* ``claim_durable`` before a run is submitted. Refused when a live reply is saved, or live chat took it over.
* ``begin_durable_turn`` when the run's turn reaches Hub. Refused unless the message was claimed for it, and
  refused when a reply this run did not write was saved meanwhile.
* ``take_over_for_live`` when a submit gave no receipt. Granted only while no durable turn has begun.

``mark_shown`` records the one attempt whose reply reached her page, and ``close_message`` ends a message that nothing more
will answer (she stopped it, or Orion declined). Both only ever move a row forward (issues #5656, #5664).

A claimed message can still end with no reply: its run died, or it was never registered (issue #5699). Hub sweeps for
those: ``mark_unanswered`` gives the message to live, so a late turn is refused, and stores why; ``unanswered_to_tell``
and ``mark_told`` are how Juniper hears of it. Before that, ``replies_to_save`` lists the messages whose reply may only be missing
from the table.

``begin_durable_turn`` and ``take_over_for_live`` race on one row, so exactly one wins. Ordinary live chat never
touches this table: a message with no row can not be answered by a durable run at all. So a live reply still being written is invisible here:
the caller picks one path before it starts either. Database errors propagate; the caller decides.
"""

from __future__ import annotations

from typing import Any, Collection, Mapping, Optional

from orion.schemas.chat_turn_run import chat_turn_run_id

# Under the 7 days the "reply already saved" key lives in Redis (chat_turn_idempotency.DEFAULT_TTL_SEC), so a
# run can not rewrite an old reply after that key is gone.
DURABLE_CLAIM_MAX_AGE_SEC = 6 * 24 * 3600

# How long after its run ended (or after the claim, when no run was ever registered) a message counts as unanswered.
# Longer than a submit's own retries (about 65 s) and than orion-sql-writer needs to save a reply Hub published.
UNANSWERED_GRACE_SEC = 600
# How long after its run ended a reply with no row is saved again: longer than orion-sql-writer needs, and long enough
# before UNANSWERED_GRACE_SEC that the row is there by then.
SAVE_AGAIN_AFTER_SEC = 120
SAVE_AGAIN_MAX_AGE_SEC = 24 * 3600
# A run must end by its own deadline. This long after it, one that has not ended is stuck, or nothing is running it.
OVERDUE_SEC = 3600

REFUSED_UNKNOWN = "chat_message_unknown"
REFUSED_LIVE = "chat_message_given_to_live"
REFUSED_SESSION = "chat_message_other_session"
REFUSED_EXPIRED = "chat_message_claim_expired"
# No live chat.orion_turn run stands behind the request: a chat run holds no GPU, so its row is the proof.
REFUSED_NO_RUN = "chat_run_not_running"
# She pressed Stop, or Orion chose not to answer (``close_message``): no attempt runs after that.
REFUSED_CLOSED = "chat_message_closed"
CLOSED_STOPPED = "stopped"
CLOSED_DECLINED = "declined"
# The table could not be read, so nobody knows who holds the message: the durable turn does not run.
CHAT_PATH_UNREADABLE = "chat_message_path_unreadable"

# What a GPU pool refusal says, in the stance's reason and in the harness's error (services/orion-llm-gateway
# app/pool_placement.py), and the refusals that waiting can not change.
_NO_GPU_MARKS = ("gpu_pool_unavailable", "gpu_pool_recalled", "GPU pool could not place route", "GPU pool took the lease")
_POOL_UNREACHABLE_MARKS = ("pool_unreachable", "pool_bus_unavailable", "gpu pool unreachable")
_NEVER_FITS_MARKS = ("min_ctx_exceeds_class", "replay_payload_too_large", "unknown_class", "operator_only_class")


def refused_for_no_gpu(error: Any, *, model_answered: Any = False) -> bool:
    """An attempt ended because the GPU pool gave a model call no card (busy, away, or shedding heat). The same attempt can
    work later, so durable-runs waits instead of spending one, and her page says so.

    ``model_answered``: a model already answered a call of the attempt's harness turn. Running it again repeats that work, so
    it is a spent attempt. Not a step count: a turn refused at its first call has about 17 (start-up, the CLI's 10 retries)."""
    text = str(error or "")
    return not model_answered and any(mark in text for mark in _NO_GPU_MARKS) and not any(mark in text for mark in _NEVER_FITS_MARKS)


def refused_for_pool_unreachable(error: Any) -> bool:
    """The GPU pool service or its bus could not be reached, as distinct from a busy or shed GPU."""
    text = str(error or "").lower()
    return any(mark in text for mark in _POOL_UNREACHABLE_MARKS)


_CLAIM_SQL = """
INSERT INTO chat_turn_path (chat_correlation_id, path, session_id, message)
SELECT $1::text, 'durable', $2::text, $3::text
WHERE NOT EXISTS (
    SELECT 1 FROM chat_history_log WHERE id = $1::text AND coalesce(response, '') <> ''
)
ON CONFLICT (chat_correlation_id) DO NOTHING
"""
_RUNNING = "r.terminal IS NULL AND r.control IS DISTINCT FROM 'cancelled'"
_READ_SQL = f"""
SELECT path, session_id, closed_at IS NOT NULL AS closed,
       claimed_at > now() - make_interval(secs => $2::double precision) AS fresh,
       EXISTS (SELECT 1 FROM chat_history_log h WHERE h.id = $1::text AND coalesce(h.response, '') <> ''
               AND h.reply_run_id IS DISTINCT FROM $3::text) AS answered_by_another,
       EXISTS (SELECT 1 FROM durable_admission_runs r WHERE r.run_id = $3::text AND {_RUNNING}) AS running
FROM chat_turn_path WHERE chat_correlation_id = $1::text
"""
_BEGIN_SQL = f"""
UPDATE chat_turn_path SET first_turn_at = coalesce(first_turn_at, now())
WHERE chat_correlation_id = $1::text AND path = 'durable' AND session_id = $2::text AND closed_at IS NULL
  AND claimed_at > now() - make_interval(secs => $3::double precision)
  AND NOT EXISTS (SELECT 1 FROM chat_history_log h WHERE h.id = $1::text AND coalesce(h.response, '') <> ''
                  AND h.reply_run_id IS DISTINCT FROM $4::text)
  AND EXISTS (SELECT 1 FROM durable_admission_runs r WHERE r.run_id = $4::text AND {_RUNNING})
RETURNING 1
"""
_TAKE_OVER_SQL = """
UPDATE chat_turn_path SET path = 'live', taken_live_at = now()
WHERE chat_correlation_id = $1::text AND path = 'durable' AND first_turn_at IS NULL AND closed_at IS NULL
RETURNING 1
"""
# The first attempt she is shown stays the one. Not after Stop, and not once live chat holds the message.
_SHOWN_SQL = """
UPDATE chat_turn_path SET shown_turn_id = $2::text, shown_attempt = $3::integer, shown_text = $4::text,
       shown_at = coalesce(shown_at, now())
WHERE chat_correlation_id = $1::text AND path = 'durable' AND closed_at IS NULL
  AND (shown_turn_id IS NULL OR shown_turn_id = $2::text)
RETURNING 1
"""
_NOT_SHOWN_SQL = """
UPDATE chat_turn_path SET shown_turn_id = NULL, shown_attempt = NULL, shown_text = NULL, shown_at = NULL
WHERE chat_correlation_id = $1::text AND shown_turn_id = $2::text
"""
_READ_SHOWN_SQL = """
SELECT shown_turn_id, shown_attempt, shown_text FROM chat_turn_path
WHERE chat_correlation_id = $1::text AND shown_turn_id IS NOT NULL
"""
_RUN_ID = f"'{chat_turn_run_id('?').removesuffix('?')}' || "    # the run id's one definition, as SQL
# Messages a page that connects should have again: those it names, and those that no page was told the end of. A named one is
# also given when it was recorded as shown: a socket that is dead but not yet closed takes the frame.
_TO_RESUME_SQL = f"""
SELECT p.chat_correlation_id, r.request -> 'brief' AS brief
FROM chat_turn_path p JOIN durable_admission_runs r ON r.run_id = {_RUN_ID}p.chat_correlation_id
WHERE p.session_id = $1::text AND p.path = 'durable' AND p.closed_at IS NULL
  AND p.claimed_at > now() - make_interval(secs => $3::double precision)
  AND (p.chat_correlation_id = ANY($2::text[])
       OR (p.shown_turn_id IS NULL AND p.told_at IS NULL AND p.unanswered_at IS NULL))
ORDER BY p.claimed_at LIMIT 20
"""
_CLOSE_SQL = """
UPDATE chat_turn_path SET closed_at = now(), closed_reason = $2::text
WHERE chat_correlation_id = $1::text AND closed_at IS NULL
RETURNING 1
"""
# A message that was closed, or whose reply she already read, is not a message nobody answered.
_STILL_WAITS = "p.closed_at IS NULL AND p.shown_turn_id IS NULL"
# No reply in either chat table: AI Town rows live in their own.
_NO_REPLY = """NOT EXISTS (SELECT 1 FROM chat_history_log h WHERE h.id = p.chat_correlation_id AND coalesce(h.response, '') <> '')
  AND NOT EXISTS (SELECT 1 FROM aitown_chat_history_log a
                  WHERE a.id = p.chat_correlation_id AND coalesce(a.response, '') <> '')"""
# Ended runs whose reply may exist outside the chat tables: she was shown it, or durable-runs holds it. Also when she was told
# that none was saved (unanswered_at; that made the path live).
_TO_SAVE_SQL = f"""
SELECT p.chat_correlation_id, r.request -> 'brief' AS brief, p.shown_turn_id, p.shown_attempt, p.shown_text,
       p.unanswered_at
FROM chat_turn_path p JOIN durable_admission_runs r ON r.run_id = {_RUN_ID}p.chat_correlation_id
WHERE (p.path = 'durable' OR p.unanswered_at IS NOT NULL) AND p.closed_at IS NULL AND r.terminal IS NOT NULL
  AND r.updated_at < now() - make_interval(secs => $1::double precision)
  AND r.updated_at > now() - make_interval(secs => $2::double precision)
  AND (p.shown_turn_id IS NOT NULL OR r.terminal = 'completed') AND {_NO_REPLY}
ORDER BY p.claimed_at
"""
# A run that has not ended is alive until an hour past its own deadline: it may still answer.
# When a turn begins at the same moment, the row lock puts one first: the turn finds the message given to live, or this
# finds first_turn_at just set and leaves it.
_NOT_JUST_BEGUN = "(p.first_turn_at IS NULL OR p.first_turn_at < now() - make_interval(secs => $1::double precision))"
_MARK_UNANSWERED_SQL = f"""
UPDATE chat_turn_path p
SET path = 'live', taken_live_at = now(), unanswered_at = now(),
    unanswered_reason = CASE WHEN found.terminal IS NULL AND p.first_turn_at IS NULL THEN 'never_started'
                             WHEN found.terminal IS NULL THEN 'run_not_registered'
                             ELSE left('run_' || found.terminal || found.error, 400) END
FROM (
    SELECT c.chat_correlation_id,
           CASE WHEN r.run_id IS NOT NULL THEN coalesce(r.terminal, 'overdue') END AS terminal,
           -- "failed" alone would look the same whether the run gave no error or its last event was lost.
           CASE WHEN e.payload -> 'detail' ->> 'error' <> '' THEN ': ' || (e.payload -> 'detail' ->> 'error')
                WHEN r.terminal IS NOT NULL AND e.entry_id IS NULL THEN ': its last event is missing'
                WHEN r.terminal = 'failed' THEN ': no error recorded'
                WHEN r.terminal = 'completed' THEN ': it finished, but no reply was saved'
                ELSE '' END AS error
    FROM chat_turn_path c
    LEFT JOIN durable_admission_runs r ON r.run_id = {_RUN_ID}c.chat_correlation_id
    LEFT JOIN durable_resource_events e ON e.entry_id = r.run_id || ':terminal:' || r.terminal
    WHERE c.path = 'durable'
      AND CASE WHEN r.run_id IS NULL THEN c.claimed_at < now() - make_interval(secs => $1::double precision)
               WHEN r.terminal IS NULL THEN (r.request -> 'admission' ->> 'deadline_at')::timestamptz
                       < now() - make_interval(secs => {OVERDUE_SEC})
               ELSE r.updated_at < now() - make_interval(secs => $1::double precision) END
) found
WHERE p.chat_correlation_id = found.chat_correlation_id AND p.path = 'durable' AND {_STILL_WAITS} AND {_NOT_JUST_BEGUN} AND {_NO_REPLY}
  AND p.chat_correlation_id <> ALL($2::text[])
RETURNING p.chat_correlation_id, p.unanswered_reason
"""
_TO_TELL_SQL = f"""
SELECT p.chat_correlation_id, p.session_id, p.claimed_at, p.unanswered_reason,
       coalesce(r.request -> 'brief' ->> 'message', p.message) AS message
FROM chat_turn_path p LEFT JOIN durable_admission_runs r ON r.run_id = {_RUN_ID}p.chat_correlation_id
WHERE p.unanswered_at IS NOT NULL AND p.told_at IS NULL AND {_STILL_WAITS} AND {_NO_REPLY}
ORDER BY p.claimed_at LIMIT 20
"""
_TOLD_SQL = "UPDATE chat_turn_path SET told_at = now() WHERE chat_correlation_id = $1::text AND told_at IS NULL"


def _why_refused(row: Mapping[str, Any], session_id: str) -> Optional[str]:
    if row["path"] != "durable" or row["answered_by_another"]:
        return REFUSED_LIVE
    if row.get("closed"):
        return REFUSED_CLOSED
    if row["session_id"] != session_id:
        return REFUSED_SESSION
    return None if row["fresh"] else REFUSED_EXPIRED


async def claim_durable(pool: Any, *, chat_correlation_id: str, session_id: str, message: str) -> Optional[str]:
    """None when a durable run may be submitted for this message (also when it is submitted again), else why not."""
    async with pool.acquire() as conn:
        await conn.execute(_CLAIM_SQL, chat_correlation_id, session_id, message)
        row = await conn.fetchrow(_READ_SQL, chat_correlation_id, float(DURABLE_CLAIM_MAX_AGE_SEC),
                                  chat_turn_run_id(chat_correlation_id))
    # No row after the insert: a reply was already saved.
    return REFUSED_LIVE if row is None else _why_refused(row, session_id)


async def begin_durable_turn(pool: Any, *, chat_correlation_id: str, session_id: str) -> Optional[str]:
    """None when the durable turn may run (each retry asks again), else why it is refused."""
    max_age, run_id = float(DURABLE_CLAIM_MAX_AGE_SEC), chat_turn_run_id(chat_correlation_id)
    async with pool.acquire() as conn:
        if await conn.fetchval(_BEGIN_SQL, chat_correlation_id, session_id, max_age, run_id):
            return None
        row = await conn.fetchrow(_READ_SQL, chat_correlation_id, max_age, run_id)
    if row is None:
        return REFUSED_UNKNOWN
    return _why_refused(row, session_id) or (REFUSED_EXPIRED if row["running"] else REFUSED_NO_RUN)


async def take_over_for_live(pool: Any, *, chat_correlation_id: str) -> bool:
    """True for the one caller that may now answer in live chat; the durable run is refused from here on."""
    async with pool.acquire() as conn:
        return bool(await conn.fetchval(_TAKE_OVER_SQL, chat_correlation_id))


async def replies_to_save(pool: Any) -> list[dict[str, Any]]:
    """Messages whose run ended and whose reply, if there is one, is in neither chat table: ``chat_correlation_id``,
    ``brief``, the reply she was shown (``shown_*``, empty when she was shown none), and ``unanswered_at``."""
    async with pool.acquire() as conn:
        return [dict(row) for row in await conn.fetch(
            _TO_SAVE_SQL, float(SAVE_AGAIN_AFTER_SEC), float(SAVE_AGAIN_MAX_AGE_SEC))]


async def mark_unanswered(pool: Any, *, grace_sec: float = UNANSWERED_GRACE_SEC,
                          saving: Collection[str] = ()) -> list[dict[str, Any]]:
    """Give every message nothing will answer to live, with the reason. Returns the messages marked by this call.
    ``saving``: messages whose reply is on its way to the table; they are left alone."""
    async with pool.acquire() as conn:
        return [dict(row) for row in await conn.fetch(_MARK_UNANSWERED_SQL, float(grace_sec), list(saving))]


async def unanswered_to_tell(pool: Any) -> list[dict[str, Any]]:
    """Unanswered messages Juniper was not told about yet. One that got a reply after all is left out."""
    async with pool.acquire() as conn:
        return [dict(row) for row in await conn.fetch(_TO_TELL_SQL)]


async def mark_told(pool: Any, *, chat_correlation_id: str) -> None:
    async with pool.acquire() as conn:
        await conn.execute(_TOLD_SQL, chat_correlation_id)


async def mark_shown(pool: Any, *, chat_correlation_id: str, turn_id: str, attempt: Optional[int], text: str) -> bool:
    """True when this attempt's reply may be put on her page: it is the first one, or the same one again."""
    async with pool.acquire() as conn:
        return bool(await conn.fetchval(_SHOWN_SQL, chat_correlation_id, turn_id, attempt, text))


async def unmark_shown(pool: Any, *, chat_correlation_id: str, turn_id: str) -> None:
    """The page was gone before the reply reached it, so she did not see it."""
    async with pool.acquire() as conn:
        await conn.execute(_NOT_SHOWN_SQL, chat_correlation_id, turn_id)


async def shown_reply(pool: Any, *, chat_correlation_id: str) -> Optional[dict[str, Any]]:
    """The reply she was shown (``shown_turn_id``, ``shown_attempt``, ``shown_text``), or None."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(_READ_SHOWN_SQL, chat_correlation_id)
    return dict(row) if row is not None else None


async def messages_to_resume(pool: Any, *, session_id: str, named: list[str], max_age_sec: float) -> list[dict[str, Any]]:
    """This session's messages (``chat_correlation_id``, ``brief``) that a page connecting now should have, oldest first."""
    async with pool.acquire() as conn:
        return [dict(row) for row in await conn.fetch(_TO_RESUME_SQL, session_id, named, float(max_age_sec))]


async def close_message(pool: Any, *, chat_correlation_id: str, reason: str) -> bool:
    """No attempt runs after this. True for the call that closed it."""
    async with pool.acquire() as conn:
        return bool(await conn.fetchval(_CLOSE_SQL, chat_correlation_id, reason))
