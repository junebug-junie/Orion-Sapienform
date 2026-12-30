"""The six thread tables, for every service that reads or writes them. The records are in orion/schemas/chat_thread.py, and each
field is a column of the same name.

The rule that matters: **take ``lock_moves`` before the first insert of a move, in the same transaction.** The number (``seq``) is
given out before the row is committed. Without the lock a reader could see move 102 and not 101, and write down that it had seen
everything up to 102. ``save_moves`` takes the lock itself. A writer that does not use asyncpg runs ``LOCK_SQL`` first, and
then ``insert_sql(..., named=True)`` with ``params(..., text=True)``.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Optional, Sequence
from uuid import UUID

from pydantic import BaseModel

from orion.schemas.chat_thread import ChatThreadV1, ThreadKeepV1, ThreadMoveV1, ThreadNightV1, ThreadOutageV1, ThreadTellingV1

MOVES_LOCK_KEY = 7_416_220_261_229      # any fixed number. The same one for every writer
LOCK_SQL = f"SELECT pg_advisory_xact_lock({MOVES_LOCK_KEY})"

TABLES: Mapping[type[BaseModel], str] = {
    ChatThreadV1: "chat_thread", ThreadMoveV1: "chat_thread_move", ThreadTellingV1: "chat_thread_telling", ThreadKeepV1: "chat_thread_keep",
    ThreadNightV1: "chat_thread_night", ThreadOutageV1: "chat_thread_outage"}
_GIVEN_BY_THE_TABLE = {ThreadMoveV1: {"seq"}}
_JSONB = {"story", "shown", "dropped", "left_out", "read_turns", "checked", "detail"}
_TYPES = {"uuid": {"thread_id", "move_id", "responds_to", "other_move", "other_thread", "fix_id", "prompted_by", "outage_id"},
          "timestamptz": {"created_at", "said_at", "asked_at", "finished_at", "started_at", "notified_at", "closed_at", "recovery_notified_at"}, "date": {"day"}, "boolean": {"closes"}}

SELECT_THREADS_SQL = "SELECT thread_id, title, opened_turn, created_at FROM chat_thread ORDER BY created_at, thread_id"
SELECT_MOVES_SQL = """
SELECT move_id, seq, thread_id, kind, turn_id, side, quote, owed_by, closes, responds_to, other_move, other_turn, other_thread, source_ref, because,
       made_by, by_model, made_in_turn, fix_id, right_place, prompted_by, read_turns, said_at, created_at
FROM chat_thread_move ORDER BY seq
"""
SELECT_TELLINGS_SQL = """
SELECT thread_id, version, title, gist, story, why_now, model, prompt_version, run_id, created_at
FROM chat_thread_telling ORDER BY thread_id, version
"""
NEWEST_TELLINGS_SQL = """
SELECT DISTINCT ON (thread_id) thread_id, version, title, gist, story, why_now, model, prompt_version, run_id, created_at
FROM chat_thread_telling ORDER BY thread_id, version DESC
"""


def columns(record: type[BaseModel]) -> tuple[str, ...]:
    return tuple(f for f in record.model_fields if f not in _GIVEN_BY_THE_TABLE.get(record, ()))


def _type(record: type[BaseModel], column: str) -> Optional[str]:
    if column in _JSONB or (column == "refused" and record is ThreadNightV1):      # on a keep row "refused" is a count
        return "jsonb"
    return next((t for t, names in _TYPES.items() if column in names), None)


def _clean(value: Any) -> Any:
    """Postgres text holds no NUL and no half of an emoji. A model can write both."""
    if isinstance(value, str):
        return value.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    return [_clean(v) for v in value] if isinstance(value, list) else value


def params(record: BaseModel, *, text: bool = False) -> dict[str, Any]:
    """The row. ``text``: every id and time as text, for a driver that does not know them."""
    native, plain = record.model_dump(mode="python"), record.model_dump(mode="json")
    out: dict[str, Any] = {}
    for c in columns(type(record)):
        if _type(type(record), c) == "jsonb":
            out[c] = None if plain[c] is None else json.dumps(_clean(plain[c]), ensure_ascii=False)
        else:
            out[c] = _clean(plain[c] if text else native[c])
    return out


def insert_sql(record: type[BaseModel], *, named: bool = False, end: str = "ON CONFLICT DO NOTHING") -> str:
    """``named`` False: $1, $2 for asyncpg. True: :column for SQLAlchemy text()."""
    def slot(n: int, c: str) -> str:
        t, name = _type(record, c), f":{c}" if named else f"${n}"
        return f"CAST({name} AS {t})" if t else name

    names = columns(record)
    return f"INSERT INTO {TABLES[record]} ({', '.join(names)}) VALUES ({', '.join(slot(n, c) for n, c in enumerate(names, start=1))}) {end}"


async def _insert(conn: Any, record: BaseModel, end: str = "ON CONFLICT DO NOTHING RETURNING 1") -> bool:
    return await conn.fetchval(insert_sql(type(record), end=end), *params(record).values()) is not None


async def lock_moves(conn: Any) -> None:
    if not conn.is_in_transaction():
        raise RuntimeError("the lock on moves is held to the commit, so it needs a transaction")
    await conn.execute(LOCK_SQL)


async def save_moves(conn: Any, threads: Iterable[ChatThreadV1], moves: Iterable[ThreadMoveV1]) -> int:
    """Threads first, then moves, in a transaction the caller has open. Gives how many moves are new: the same move twice adds nothing."""
    await lock_moves(conn)
    for thread in threads:
        await _insert(conn, thread)
    return sum([await _insert(conn, move) for move in moves])


async def save_telling(conn: Any, telling: ThreadTellingV1) -> bool:
    """False when that thread already has a telling with that number."""
    return await _insert(conn, telling)


async def save_night(conn: Any, night: ThreadNightV1) -> bool:
    """One row a day. A night that ran is kept. One that failed or did not run is replaced by a later one that did."""
    names = columns(ThreadNightV1)
    sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in names if c != "day")
    return await _insert(conn, night, f"ON CONFLICT (day) DO UPDATE SET {sets} WHERE chat_thread_night.outcome IN ('failed', 'not_run') RETURNING 1")


async def save_keep(conn: Any, keep: ThreadKeepV1) -> bool:
    """False when another keeper has finished this turn. Then its moves must not be saved either: raise, and let the transaction go."""
    names = columns(ThreadKeepV1)
    sets = ", ".join(f"{c} = EXCLUDED.{c}" for c in names if c not in ("turn_id", "read_no"))
    return await _insert(conn, keep, f"ON CONFLICT (turn_id, read_no) DO UPDATE SET {sets} WHERE chat_thread_keep.outcome IN ('waiting', 'failed') RETURNING 1")


def from_row(record: type[BaseModel], row: Mapping[str, Any]) -> Any:
    """asyncpg hands jsonb back as text."""
    data = {k: json.loads(v) if _type(record, k) == "jsonb" and isinstance(v, str) else v for k, v in dict(row).items()}
    return record.model_validate(data)


async def load_threads(conn: Any) -> list[ChatThreadV1]:
    return [from_row(ChatThreadV1, r) for r in await conn.fetch(SELECT_THREADS_SQL)]


async def load_moves(conn: Any) -> list[ThreadMoveV1]:
    return [from_row(ThreadMoveV1, r) for r in await conn.fetch(SELECT_MOVES_SQL)]


async def load_newest_tellings(conn: Any) -> dict[UUID, ThreadTellingV1]:
    return {t.thread_id: t for t in (from_row(ThreadTellingV1, r) for r in await conn.fetch(NEWEST_TELLINGS_SQL))}


def newest_seq(moves: Sequence[ThreadMoveV1]) -> int:
    return max((m.seq or 0 for m in moves), default=0)
