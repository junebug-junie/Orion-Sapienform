"""The one writer of ``orion_day_letter`` (services/orion-sql-db/manual_migration_orion_day_letter_v1.sql).

Runs on AdmissionRuntime's psycopg pool (autocommit, dict rows). One letter per day: the first
run to insert wins, a replay or a later run is a no-op, and the caller learns whose row it is.

Also the reader of ``orion_letter_input`` (orion-hub writes it): the replies Orion made to concerns they took on. The
letter that wins its day marks exactly the inputs it was shown, in the same transaction as its own row.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Sequence

from orion.orion_day.letter_turn import LETTER_INPUTS_MAX

INSERT_LETTER_SQL = """
INSERT INTO orion_day_letter (
    letter_date, run_id, window_start, window_end, note_md, carry_forward_md,
    material, sources, journal_entry_id, created_at, carry_forward_expires_at
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (letter_date) DO NOTHING
RETURNING run_id, note_md, created_at
"""
SELECT_STORED_SQL = "SELECT run_id, note_md, created_at FROM orion_day_letter WHERE letter_date = %s"

# An input no letter used in this long stays unused: ``used_by_letter_date`` NULL shows it.
LETTER_INPUT_LOOKBACK = timedelta(days=3)
# The letter is about the closed day, so an input stored after that day's end belongs to the next letter.
LETTER_INPUTS_SQL = """
SELECT correlation_id, source, ref, tool_calls, reply_text, stored_at FROM orion_letter_input
WHERE used_by_letter_date IS NULL AND stored_at >= %s AND stored_at < %s
ORDER BY stored_at, correlation_id LIMIT %s
"""
MARK_INPUTS_SQL = """
UPDATE orion_letter_input SET used_by_letter_date = %s
WHERE correlation_id = ANY(%s) AND used_by_letter_date IS NULL
"""


async def read_letter_inputs(pool: Any, window_end: datetime) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        rows = await (await conn.execute(
            LETTER_INPUTS_SQL, (window_end - LETTER_INPUT_LOOKBACK, window_end, LETTER_INPUTS_MAX))).fetchall()
    return [dict(r) for r in rows]


async def _mark_inputs(conn: Any, letter_date: Any, input_ids: Sequence[str], swallow: type) -> str | None:
    """Mark the inputs a stored letter was shown. Returns None, or why the mark was not made.

    Its own transaction block: a savepoint when the caller is inside a transaction, so a refused mark is undone alone.
    Only an error of the type "swallow" is turned into a reason. Any other error is raised."""
    try:
        async with conn.transaction():
            await conn.execute(MARK_INPUTS_SQL, (letter_date, list(input_ids)))
    except swallow as exc:
        return f"{type(exc).__name__}: {exc}".strip()[:300]
    return None


async def persist_letter(pool: Any, row: dict[str, Any], input_ids: Sequence[str] = ()) -> dict[str, Any]:
    """Insert the day's letter unless one exists. Returns the STORED row's
    {"run_id", "note_md", "created_at"} -- this run's, or the earlier run's that won.
    "input_ids": the letter inputs this letter was shown, marked only when the stored row is this run's.
    The result then also holds "inputs_mark_error": None, or why the mark was not made."""
    import psycopg
    from psycopg.types.json import Jsonb

    params = (
        row["letter_date"], row["run_id"], row["window_start"], row["window_end"], row["note_md"],
        row["carry_forward_md"], Jsonb(row["material"]), Jsonb(row["sources"]), row["journal_entry_id"],
        row["created_at"], row["carry_forward_expires_at"],
    )
    mark_error: str | None = None
    async with pool.connection() as conn:
        # The pool is autocommit: without this block the letter could land and its inputs stay unmarked.
        async with conn.transaction():
            inserted = await (await conn.execute(INSERT_LETTER_SQL, params)).fetchone()
            if inserted is not None and input_ids:
                # Only a refusal is kept as a reason (ProgrammingError: a lost grant, a missing column). It would fail
                # the same way on every retry, and the day must not lose its letter to it. Anything else is raised
                # and takes the insert back with it, so the caller retries both: a dropped connection (psycopg leaves
                # this block without a COMMIT and without an error of its own), a deadlock, a cancelled statement.
                mark_error = await _mark_inputs(conn, row["letter_date"], input_ids, psycopg.ProgrammingError)
        if inserted is not None:
            return {**dict(inserted), "inputs_mark_error": mark_error}
        existing = await (await conn.execute(SELECT_STORED_SQL, (row["letter_date"],))).fetchone()
        if existing is not None and input_ids and str(existing["run_id"]) == str(row["run_id"]):
            # This run's own row, met again (a crash after the commit, a journal retry). The mark changes only rows
            # still unused, so it is safe to make again, and it repairs a mark that was refused the first time. The
            # letter is committed, so no error here may cost it: every database error becomes the reason.
            return {**dict(existing),
                    "inputs_mark_error": await _mark_inputs(conn, row["letter_date"], input_ids, psycopg.Error)}
    if existing is None:
        raise RuntimeError("orion_day_letter insert conflicted but no row is readable")
    return dict(existing)
