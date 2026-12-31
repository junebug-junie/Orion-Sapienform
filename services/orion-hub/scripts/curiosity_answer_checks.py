"""Answer checks, Hub side: store the checks a run left on its lived answer, and read them back for the next prompt.

Rules and words: orion/curiosity/answer_check.py. Runner: services/orion-prediction/app/answer_checks.py.
Hub writes Postgres directly here, like the finding bets beside it: storing a check and retiring the older answer's
checks must be one transaction. Never raises into the turn.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from orion.curiosity.answer_check import AnswerCheck, Reading, StoredCheck, check_id, read_checks, takes_checks
from orion.curiosity.finding_bet import Expected

logger = logging.getLogger("orion.hub.curiosity_answer_checks")

# A redelivered finish event changes nothing.
INSERT_CHECK_SQL = """
INSERT INTO self_answer_check (check_id, run_id, question_id, slot, written_at, claim, query,
                               expected_op, expected_a, expected_b, refused)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
ON CONFLICT (check_id) DO NOTHING
"""
RETIRE_OLDER_SQL = """
UPDATE self_answer_check SET retired_at = $4
WHERE question_id = $1 AND (written_at, run_id) < ($3, $2) AND retired_at IS NULL
"""
LIVE_CHECKS_SQL = """
SELECT check_id, run_id, written_at, claim, query, expected_op, expected_a, expected_b, refused
FROM self_answer_check WHERE question_id = $1 AND retired_at IS NULL ORDER BY written_at DESC, slot
"""
READINGS_SQL = """
SELECT check_id, read_at, value, holds, unread_reason
FROM self_answer_check_reading WHERE check_id = ANY($1::text[]) ORDER BY read_at
"""


def answered_at(written_at_ms: Any, now: datetime) -> datetime:
    """The node's own write time, or now when it is missing or cannot be right (seconds or microseconds instead of
    milliseconds): a date in 1970 would never retire an older answer's checks."""
    try:
        at = datetime.fromtimestamp(int(written_at_ms) / 1000, tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return now
    return at if now - timedelta(days=7) <= at <= now + timedelta(minutes=5) else now


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


def check_row(run_id: str, question_id: str, written_at: datetime, c: AnswerCheck) -> tuple:
    e = c.expected
    return (check_id(run_id, question_id, c.slot), run_id, question_id, c.slot, written_at, c.claim, c.query,
            e.op if e else None, e.a if e else None, e.b if e else None, c.refused)


async def store_answer_checks(pool: Any, reader: Any, *, run_id: str, question_id: str,
                              written_at_ms: Optional[int], now: Optional[datetime] = None) -> Optional[int]:
    """Store what the run left, and retire the checks of the answer it replaces. Returns how many checks it left,
    or None when they could not be read or stored. An answer with no checks still retires the older one's."""
    if pool is None or not takes_checks(question_id):
        return None
    now = now or datetime.now(timezone.utc)
    written_at = answered_at(written_at_ms, now)
    checks = await asyncio.to_thread(read_checks, reader, run_id, question_id)
    if checks is None:
        logger.warning("curiosity_answer_checks_unread run=%s question_id=%s", run_id, question_id)
        return None
    try:
        async with pool.acquire() as conn, conn.transaction():
            for c in checks:
                await conn.execute(INSERT_CHECK_SQL, *check_row(run_id, question_id, written_at, c))
            retired = await conn.execute(RETIRE_OLDER_SQL, question_id, run_id, written_at, now)
    except Exception as exc:  # noqa: BLE001 -- the answer itself stands
        logger.warning("curiosity_answer_checks_failed run=%s question_id=%s err=%s", run_id, question_id, _err(exc))
        return None
    logger.info("curiosity_answer_checks run=%s question_id=%s stored=%s refused=%s retired=%s", run_id, question_id,
                len(checks), [c.refused for c in checks if c.refused], str(retired).rsplit(" ", 1)[-1])
    return len(checks)


async def read_answer_checks(pool: Any, question_id: str) -> tuple[StoredCheck, ...]:
    """The live checks on the standing answer, with their readings. () on any failure, with a warning."""
    if pool is None or not takes_checks(question_id):
        return ()
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(LIVE_CHECKS_SQL, question_id)
            readings = await conn.fetch(READINGS_SQL, [r["check_id"] for r in rows]) if rows else []
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_answer_checks_unreadable question_id=%s err=%s", question_id, _err(exc))
        return ()
    by_check: dict[str, list[Reading]] = {}
    for r in readings:
        by_check.setdefault(r["check_id"], []).append(Reading(r["read_at"], r["value"], r["holds"], r["unread_reason"]))
    return tuple(
        StoredCheck(claim=r["claim"], query=r["query"],
                    holds_text=Expected(r["expected_op"], r["expected_a"], r["expected_b"]).text() if r["expected_op"] else "",
                    refused=r["refused"], readings=tuple(by_check.get(r["check_id"], ())), run_id=r["run_id"],
                    written_at=r["written_at"])
        for r in rows)


__all__ = ["INSERT_CHECK_SQL", "LIVE_CHECKS_SQL", "READINGS_SQL", "RETIRE_OLDER_SQL",
           "read_answer_checks", "store_answer_checks"]
