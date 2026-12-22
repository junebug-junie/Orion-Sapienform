"""Which path answers a chat message: a durable run, or live chat. Never both (issue #5683).

Hub is the only writer of ``chat_turn_path``. Three steps, each one atomic statement:

* ``claim_durable`` before a run is submitted. Refused when live chat already answered or holds the message.
* ``begin_durable_turn`` when the run's turn reaches Hub. Refused unless the message was claimed for it.
* ``take_over_for_live`` when a submit gave no receipt. Granted only while no durable turn has begun.

The last two race on one row, so exactly one wins. Ordinary live chat never touches this table: a message
with no row can not be answered by a durable run at all. Database errors propagate; the caller decides.
"""

from __future__ import annotations

from typing import Any, Optional

# Under the 7 days the "reply already saved" key lives in Redis (chat_turn_idempotency.DEFAULT_TTL_SEC), so a
# run can not rewrite an old reply after that key is gone.
DURABLE_CLAIM_MAX_AGE_SEC = 6 * 24 * 3600

REFUSED_UNKNOWN = "chat_message_unknown"
REFUSED_LIVE = "chat_message_given_to_live"
REFUSED_SESSION = "chat_message_other_session"
REFUSED_EXPIRED = "chat_message_claim_expired"
# The table could not be read, so nobody knows who holds the message: the durable turn does not run.
CHAT_PATH_UNREADABLE = "chat_message_path_unreadable"

_CLAIM_SQL = """
INSERT INTO chat_turn_path (chat_correlation_id, path, session_id)
SELECT $1::text, 'durable', $2::text
WHERE NOT EXISTS (
    SELECT 1 FROM chat_history_log WHERE id = $1::text AND coalesce(response, '') <> ''
)
ON CONFLICT (chat_correlation_id) DO NOTHING
"""
_READ_SQL = """
SELECT path, session_id,
       claimed_at > now() - make_interval(secs => $2::double precision) AS fresh
FROM chat_turn_path WHERE chat_correlation_id = $1::text
"""
_BEGIN_SQL = """
UPDATE chat_turn_path SET first_turn_at = coalesce(first_turn_at, now())
WHERE chat_correlation_id = $1::text AND path = 'durable' AND session_id = $2::text
  AND claimed_at > now() - make_interval(secs => $3::double precision)
RETURNING 1
"""
_TAKE_OVER_SQL = """
UPDATE chat_turn_path SET path = 'live', taken_live_at = now()
WHERE chat_correlation_id = $1::text AND path = 'durable' AND first_turn_at IS NULL
RETURNING 1
"""


async def claim_durable(pool: Any, *, chat_correlation_id: str, session_id: str) -> bool:
    """True when a durable run may be submitted for this message. A re-submit of the same message is True."""
    async with pool.acquire() as conn:
        await conn.execute(_CLAIM_SQL, chat_correlation_id, session_id)
        row = await conn.fetchrow(_READ_SQL, chat_correlation_id, float(DURABLE_CLAIM_MAX_AGE_SEC))
    return row is not None and row["path"] == "durable" and row["session_id"] == session_id


async def begin_durable_turn(pool: Any, *, chat_correlation_id: str, session_id: str) -> Optional[str]:
    """None when the durable turn may run (each retry asks again), else why it is refused."""
    max_age = float(DURABLE_CLAIM_MAX_AGE_SEC)
    async with pool.acquire() as conn:
        if await conn.fetchval(_BEGIN_SQL, chat_correlation_id, session_id, max_age):
            return None
        row = await conn.fetchrow(_READ_SQL, chat_correlation_id, max_age)
    if row is None:
        return REFUSED_UNKNOWN
    if row["path"] != "durable":
        return REFUSED_LIVE
    return REFUSED_SESSION if row["session_id"] != session_id else REFUSED_EXPIRED


async def take_over_for_live(pool: Any, *, chat_correlation_id: str) -> bool:
    """True for the one caller that may now answer in live chat; the durable run is refused from here on."""
    async with pool.acquire() as conn:
        return bool(await conn.fetchval(_TAKE_OVER_SQL, chat_correlation_id))
