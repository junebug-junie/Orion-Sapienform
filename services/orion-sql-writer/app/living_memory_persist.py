"""Stores what a chat reply used from memory, what Orion holds, and which marks Orion says are false (living memory, build 1).

A reading is checked here against the stored rows, not taken on the sender's word: every memory it calls offered must be in
the recall lists of that same turn, no decoy may be, and every quote must be in the stored reply. One that fails is refused
whole and dead-lettered: a mark that cannot be traced is worse than none.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import text

from app.db import get_session, remove_session
from orion.harness.promise_gate import quote_in_text
from orion.living_memory.sql import flat
from orion.schemas.living_memory import (
    MEMORY_HOLD_KIND, MEMORY_MARK_VOID_KIND, MEMORY_USE_KIND, MemoryHoldV1, MemoryMarkVoidV1, MemoryUseReadingV1,
)

logger = logging.getLogger("sql-writer.living_memory")

KINDS = frozenset({MEMORY_USE_KIND, MEMORY_HOLD_KIND, MEMORY_MARK_VOID_KIND})

LISTS = text("""
SELECT id::text AS id, lived_trace->'injected_ids' AS injected, lived_trace->'weak_ids' AS weak FROM recall_telemetry
WHERE corr_id = :corr
""")
REPLY = text("SELECT response FROM chat_history_log WHERE id = :id AND correlation_id = :corr AND source = 'hub_orion'")
INSERT_READING = text("""
INSERT INTO memory_use_reading (reading_id, organ, correlation_id, output_ref, list_refs, output_at, read_at, status, offered,
    without_text, decoys, decoys_claimed, marks, quote_not_in_reply, unknown_label, list_degraded, model_id, prompt_version)
VALUES (:reading_id, :organ, :correlation_id, :output_ref, CAST(:list_refs AS jsonb), :output_at, :read_at, :status,
    CAST(:offered AS jsonb), CAST(:without_text AS jsonb), CAST(:decoys AS jsonb), CAST(:decoys_claimed AS jsonb), :marks,
    :quote_not_in_reply, :unknown_label, :list_degraded, :model_id, :prompt_version)
ON CONFLICT DO NOTHING
""")
INSERT_MARK = text("""
INSERT INTO memory_mark (reading_id, memory_ref, organ, output_ref, output_at, quote)
VALUES (:reading_id, :memory_ref, :organ, :output_ref, :output_at, :quote) ON CONFLICT DO NOTHING
""")
INSERT_HOLD = text("""
INSERT INTO memory_hold_event (event_id, memory_ref, action, because, at, turn_corr)
VALUES (:event_id, :memory_ref, :action, :because, :at, :turn_corr) ON CONFLICT DO NOTHING
""")

MARK = text("SELECT 1 FROM memory_mark WHERE output_ref = :output_ref AND memory_ref = :memory_ref LIMIT 1")
INSERT_VOID = text("""
INSERT INTO memory_mark_void (event_id, output_ref, memory_ref, action, because, at, turn_corr)
VALUES (:event_id, :output_ref, :memory_ref, :action, :because, :at, :turn_corr) ON CONFLICT DO NOTHING
""")


class RefusedReading(ValueError):
    pass


class RefusedVoid(ValueError):
    pass


def check_reading(r: MemoryUseReadingV1, lists: dict[str, Any], reply: str | None, weak: list[Any] = ()) -> None:
    """``lists``: recall_telemetry id -> injected ids, for this turn. ``weak``: what ``dig know`` printed as weak hits in it.
    Raises ``RefusedReading``."""
    if reply is None:
        raise RefusedReading(f"no stored reply {r.output_ref} for turn {r.correlation_id}")
    named = {x.split(":", 1)[1] for x in r.list_refs}
    if named - set(lists):
        raise RefusedReading("a recall list that is not this turn's")
    shown = set(flat(list(lists.values())))
    if (set(r.offered) | set(r.without_text)) - shown:
        raise RefusedReading("a memory called offered that recall did not show in this turn")
    if set(r.decoys) & (shown | set(flat(weak))):
        raise RefusedReading("a decoy that was shown")
    for m in r.marks:
        if not quote_in_text(m.quote, reply):
            raise RefusedReading("a quote that is not in the stored reply")


def write_reading(payload: dict) -> bool:
    """True when stored, False for one that is already there."""
    r = MemoryUseReadingV1.model_validate(payload)
    sess = get_session()
    try:
        recalls = list(sess.execute(LISTS, {"corr": r.correlation_id}))
        lists = {row.id: row.injected for row in recalls}
        found = sess.execute(REPLY, {"id": r.output_ref.split(":", 1)[1], "corr": r.correlation_id}).first()
        check_reading(r, lists, found.response if found else None, [row.weak for row in recalls])
        row = r.model_dump(exclude={"schema_version", "marks"})
        for key in ("list_refs", "offered", "without_text", "decoys", "decoys_claimed"):
            row[key] = json.dumps(row[key])
        new = sess.execute(INSERT_READING, {**row, "marks": len(r.marks)}).rowcount == 1
        if new:  # a second reading of the same reply adds no marks to the first
            for m in r.marks:
                sess.execute(INSERT_MARK, {"reading_id": r.reading_id, "organ": r.organ, "output_ref": r.output_ref,
                                           "output_at": r.output_at, "memory_ref": m.memory_ref, "quote": m.quote})
        sess.commit()
        return new
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()


def write_hold(payload: dict) -> bool:
    h = MemoryHoldV1.model_validate(payload)
    sess = get_session()
    try:
        new = sess.execute(INSERT_HOLD, h.model_dump(exclude={"schema_version"})).rowcount == 1
        sess.commit()
        return new
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()


def write_void(payload: dict) -> bool:
    """The mark itself stays: a void is a second fact beside it, so what the reader said can still be counted.

    A mark of any reading will do, the newest or an older one: a void is about the reply and the memory, and a newer reading may land
    between Orion's look and this row. ``turn_corr`` is stored as sent. Nothing on the bus enforces who sends (channels.yaml only
    declares it), and refusing here could lose Orion's words, so ``dig marks`` and the report flag a void whose turn is not on record."""
    v = MemoryMarkVoidV1.model_validate(payload)
    sess = get_session()
    try:
        if sess.execute(MARK, {"output_ref": v.output_ref, "memory_ref": v.memory_ref}).first() is None:
            raise RefusedVoid(f"no mark of {v.memory_ref} by {v.output_ref}")
        new = sess.execute(INSERT_VOID, v.model_dump(exclude={"schema_version"})).rowcount == 1
        sess.commit()
        return new
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()


WRITERS = {MEMORY_USE_KIND: write_reading, MEMORY_HOLD_KIND: write_hold, MEMORY_MARK_VOID_KIND: write_void}


def write(kind: str, payload: dict) -> bool:
    return WRITERS[kind](payload)
