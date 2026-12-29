"""What memory.thread_night reads, and its one write. psycopg over orion/memory/threads/store.py, which holds the tables' own rules."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional, Sequence
from uuid import UUID

from app.thread_night_graph import NOT_TOLD, World
from orion.memory.threads.block import READ_BACK
from orion.memory.threads.checks import Person, Turn
from orion.memory.threads.fold import fold
from orion.memory.threads.retell import family, threads_of
from orion.memory.threads.source import _META, PEOPLE_SQL, day_bounds, is_juniper_chat, local_day, people_from_rows, turn_from_row
from orion.memory.threads.store import LOCK_SQL, SELECT_MOVES_SQL, SELECT_THREADS_SQL, columns, from_row, insert_sql, params
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_WORKFLOW
from orion.schemas.chat_thread import ChatThreadV1, DroppedV1, ThreadMoveV1, ThreadNightV1, ThreadTellingV1

NIGHT_DONE = ("done", "partly_read")
_TEXT = f"SELECT {_META}, coalesce(prompt, '') AS prompt, coalesce(response, '') AS response FROM chat_history_log"
DAY_SQL = _TEXT + " WHERE created_at >= %s AND created_at < %s ORDER BY created_at, correlation_id"
TURNS_SQL = _TEXT + " WHERE correlation_id = ANY(%s) ORDER BY created_at, correlation_id"
TELLINGS_SQL = f"SELECT {', '.join(columns(ThreadTellingV1))} FROM chat_thread_telling ORDER BY thread_id, version"
REFUSED_BEFORE_SQL = "SELECT refused FROM chat_thread_night WHERE day <> %s AND outcome IN ('done', 'partly_read') ORDER BY finished_at DESC LIMIT 1"
BEGAN_SQL = "SELECT min(coalesce(asked_at, finished_at)) AS at FROM chat_thread_keep"
# missed: 72 hours went by and nobody read it, so nobody will. The second look reads it.
KEEP_TRIES = 3      # TRIES in orion-memory-consolidation's app/chat_threads.py: a failed read is tried again until then
KEPT_SQL = f"""SELECT turn_id FROM (SELECT DISTINCT ON (turn_id) turn_id, outcome, attempts FROM chat_thread_keep WHERE turn_id = ANY(%s) ORDER BY turn_id, read_no DESC) k
WHERE outcome IN ('kept', 'nothing', 'missed') OR (outcome = 'failed' AND attempts >= {KEEP_TRIES})"""
# The same turns as DAY_SQL, with no word of them.
DAY_IDS_SQL = f"""SELECT {_META}, coalesce(btrim(prompt), '') <> '' AS has_prompt, coalesce(btrim(response), '') <> '' AS has_reply
FROM chat_history_log WHERE created_at >= %s AND created_at < %s"""
# A chat turn of Juniper's that is open as a durable run, or that a run gave to live chat and has no saved reply yet, or whose reply reached her a
# moment ago: the turn's own judge can come after it. Older than ``since`` is stuck, and must not stop the night for ever. A turn that was live
# from the start is not seen (none since 2026-12-25). Any interactive lease of the pool would show it (TURN_ACTIVE_SQL in understanding_grade.py), but
# from 01:00 to 05:00 other work holds one in 30 to 90 of 100 minutes, so the night would hardly run.
CHAT_LIVE_SQL = """
SELECT 1 AS yes FROM durable_admission_runs WHERE terminal IS NULL AND request->>'workflow' = %(workflow)s AND created_at > %(since)s
UNION ALL
SELECT 1 FROM chat_turn_path p WHERE claimed_at > %(since)s AND (shown_at > %(quiet)s OR shown_at IS NULL AND closed_at IS NULL AND unanswered_at IS NULL
  AND NOT EXISTS (SELECT 1 FROM chat_history_log h WHERE h.correlation_id = p.chat_correlation_id AND coalesce(btrim(h.response), '') <> ''
                  AND h.created_at < %(quiet)s AT TIME ZONE 'UTC'))
LIMIT 1
"""
STUCK_AFTER, QUIET = timedelta(hours=2), timedelta(minutes=2)
_NIGHT_SETS = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns(ThreadNightV1) if c != "day")
_NIGHT_END = f"ON CONFLICT (day) DO UPDATE SET {_NIGHT_SETS} WHERE chat_thread_night.outcome IN ('failed', 'not_run') RETURNING 1 AS new"


def _insert(record: type, end: str = "ON CONFLICT DO NOTHING RETURNING 1 AS new") -> str:
    return re.sub(r":(\w+)", r"%(\1)s", insert_sql(record, named=True, end=end))


SAVE_SQL = {r: _insert(r) for r in (ChatThreadV1, ThreadMoveV1, ThreadTellingV1)} | {ThreadNightV1: _insert(ThreadNightV1, _NIGHT_END)}


async def _all(conn: Any, sql: str, args: Any = None) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, args)).fetchall()]


async def _save(conn: Any, record: Any) -> bool:
    return await (await conn.execute(SAVE_SQL[type(record)], params(record, text=True))).fetchone() is not None


def _bounds(day: date) -> tuple[datetime, datetime]:
    start, end = day_bounds(day)
    return start.replace(tzinfo=None), end.replace(tzinfo=None)      # chat_history_log.created_at is UTC with no zone


def _turns(rows: Sequence[dict[str, Any]]) -> list[Turn]:
    turns = [turn_from_row(r) for r in rows if is_juniper_chat(r)]
    return sorted((t for t in turns if (t.juniper + t.orion).strip()), key=lambda t: (t.said_at, t.turn_id))


async def day_turns(pool: Any, day: date) -> list[Turn]:
    async with pool.connection() as conn:
        return _turns(await _all(conn, DAY_SQL, _bounds(day)))


async def turns_by_id(pool: Any, ids: Sequence[str]) -> list[Turn]:
    async with pool.connection() as conn:
        return _turns(await _all(conn, TURNS_SQL, (list(ids),)))


async def world(pool: Any, through_seq: Optional[int] = None) -> World:
    async with pool.connection() as conn:
        moves = [from_row(ThreadMoveV1, r) for r in await _all(conn, SELECT_MOVES_SQL)]      # first: a thread that is newer than the moves has nothing in it
        threads = [from_row(ChatThreadV1, r) for r in await _all(conn, SELECT_THREADS_SQL)]
        tellings: dict[UUID, list[ThreadTellingV1]] = {}
        for r in await _all(conn, TELLINGS_SQL):
            tellings.setdefault(r["thread_id"], []).append(from_row(ThreadTellingV1, r))
    return World(threads, [m for m in moves if through_seq is None or (m.seq or 0) <= through_seq], tellings)


async def people(pool: Any) -> list[Person]:
    async with pool.connection() as conn:
        return people_from_rows(await _all(conn, PEOPLE_SQL))


async def refused_before(pool: Any, day: date) -> list[UUID]:
    """The threads the last night asked for and did not tell. They go after the others, so one that never works does not take a place each night."""
    async with pool.connection() as conn:
        rows = await _all(conn, REFUSED_BEFORE_SQL, (day,))
    return [UUID(d["offered"]["thread_id"]) for r in rows for d in r["refused"] if str(d.get("reason") or "").startswith(NOT_TOLD + ":")]


async def began(pool: Any) -> Optional[datetime]:
    """When the keeper read its first turn. There are no threads to look back over before it."""
    async with pool.connection() as conn:
        return (await _all(conn, BEGAN_SQL))[0]["at"]


async def not_kept_yet(pool: Any, day: date, since: datetime, now: datetime) -> int:
    """How many of the day's turns the keeper may still read. One that failed for the last time is finished here, and so is one that is older
    than the keeper looks back: it will never be read, and a day must not wait for it for ever. The second look reads both anyway."""
    start, end = _bounds(day)
    first = max(since, now - READ_BACK).astimezone(timezone.utc).replace(tzinfo=None)
    async with pool.connection() as conn:
        rows = await _all(conn, DAY_IDS_SQL, (max(start, first), end))
        ids = {r["correlation_id"] for r in rows if (r["has_prompt"] or r["has_reply"]) and is_juniper_chat(r)}
        return len(ids - {r["turn_id"] for r in await _all(conn, KEPT_SQL, (sorted(ids),))})


async def chat_live(pool: Any, now: datetime) -> bool:
    async with pool.connection() as conn:
        return bool(await _all(conn, CHAT_LIVE_SQL, {"workflow": CHAT_ORION_TURN_WORKFLOW, "since": now - STUCK_AFTER, "quiet": now - QUIET}))


async def nights(pool: Any, since: date) -> dict[date, str]:
    async with pool.connection() as conn:
        return {r["day"]: r["outcome"] for r in await _all(conn, "SELECT day, outcome FROM chat_thread_night WHERE day >= %s", (since,))}


async def save(pool: Any, *, night: ThreadNightV1, threads: Sequence[ChatThreadV1] = (), moves: Sequence[ThreadMoveV1] = (), tellings: Sequence[ThreadTellingV1] = (),
               owed: Sequence[ThreadMoveV1] = (), seen_through_seq: int = 0) -> dict[str, Any]:
    """The whole night, or nothing of it. A telling whose thread got a new move while the night ran was made from an old memory: it is
    left out, and the thread waits for the next night. The night's own moves are all kept. They are dated from before that new move,
    so whatever Orion fixed in the meantime still holds over them."""
    async with pool.connection() as conn, conn.transaction():
        await conn.execute(LOCK_SQL)
        there = await _all(conn, "SELECT outcome FROM chat_thread_night WHERE day = %s", (night.day,))
        if there and there[0]["outcome"] in NIGHT_DONE:
            return {"saved": False, "outcome": there[0]["outcome"]}
        for thread in threads:
            await _save(conn, thread)
        for move in moves:
            await _save(conn, move)
        now_moves = [from_row(ThreadMoveV1, r) for r in await _all(conn, SELECT_MOVES_SQL)]
        by_id, mine = {m.move_id: m for m in now_moves}, {m.move_id for m in moves}
        touched = {t for m in now_moves if (m.seq or 0) > seen_through_seq and m.move_id not in mine for t in threads_of(m, by_id)}
        states = fold(now_moves, night.finished_at)
        families = {t: family(s) for s in states.values() for t in family(s)}
        notes, late = {m.thread_id: m for m in owed}, []
        for telling in tellings:
            if families.get(telling.thread_id, frozenset((telling.thread_id,))) & touched or not await _save(conn, telling):
                late.append(telling.thread_id)
            elif telling.thread_id in notes:
                await _save(conn, notes[telling.thread_id])
        if late:
            night = night.model_copy(update={
                "told": night.told - len(late), "waiting": night.waiting + len(late),
                "refused": [*night.refused, *(DroppedV1(reason="changed_while_told", offered={"thread_id": str(t)}) for t in late)]})
        await _save(conn, night)
    return {"saved": True, **night.model_dump(include={"outcome", "turns_read", "turns_skipped", "moves_added", "joins", "joins_doubted", "told", "waiting", "untold"})}


__all__ = ["NIGHT_DONE", "began", "chat_live", "day_turns", "local_day", "nights", "not_kept_yet", "people", "refused_before", "save", "turns_by_id", "world"]
