"""public.look_back_open: the acts Orion is being asked about today. While an act is in it, the views Orion reads and
GET /acts/<id> cover the marks code gave that act (scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql).

Fails open: with no table, no row or a row past ``cover_until``, nothing is covered. The covering keeps an old mark from
steering an answer; it protects no blind test, so an uncovered mark is a worse question, never a leak."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Sequence

from psycopg.errors import UndefinedTable

from orion.look_back.core import NOTE_COVERED, OWN_WORDS_FOLLOW
from orion.prime.found import own_words

logger = logging.getLogger("orion-durable-runs.look_back_marks")

#: A curiosity run has a second copy of its score, found by the run's id: the row keeps that id too. An act that is not on the ledger is
#: covered all the same.
#: A concern's work is two acts of their own, Prime's take-on and the run it started, and code marked them too: they are covered with it.
ITS_RUN_SQL = """
SELECT r.act_id FROM public.grammar_acts c JOIN public.grammar_acts r
    ON r.verb = 'make' AND r.opened_at >= c.opened_at
   AND r.object_ref IN ('intention:' || split_part(c.object_ref, ':', 2), 'durable_run:intention-' || split_part(c.object_ref, ':', 2))
 WHERE c.act_id = ANY(%(ids)s::text[]) AND c.actor = 'prime' AND c.verb = 'predict'"""
OPEN_SQL = f"""
INSERT INTO public.look_back_open (act_id, run_id, cover_until)
SELECT i.act_id, CASE WHEN a.actor = 'durable.curiosity_investigate' THEN nullif(split_part(a.object_ref, ':', 2), '') END, %(until)s
  FROM (SELECT unnest(%(ids)s::text[]) UNION {ITS_RUN_SQL}) AS i(act_id) LEFT JOIN public.grammar_acts a ON a.act_id = i.act_id
ON CONFLICT (act_id) DO UPDATE SET cover_until = EXCLUDED.cover_until, run_id = EXCLUDED.run_id
"""
# Rows past their time go too, so the table never grows.
CLOSE_SQL = f"DELETE FROM public.look_back_open WHERE act_id = ANY(%(ids)s) OR act_id IN ({ITS_RUN_SQL}) OR cover_until <= now()"
CLOSE_ALL_SQL = "DELETE FROM public.look_back_open"
IS_OPEN_SQL = "SELECT 1 AS open FROM public.look_back_open WHERE act_id = %(id)s AND cover_until > now()"

#: What the lookup empties on such an act: the result numbers. The same five the view empties.
COVERED = ("outcome_value", "predicted", "error", "surprise_nats", "surprise_kind")
#: outcome_source of every covered act, here and in the view, so an empty number is never taken for "it produced nothing".
SOURCE_COVERED = "covered_while_looking_back"
# The close note, whoever closed the act: "completed", "settled: ...", "faded: ..." and "used: ..." are all code's word on how it went. Only the
# part of one of Prime's notes that Orion wrote stays (orion/prime/found.py own_words). The view does the same, in the same words.


async def cover(pool: Any, act_ids: Sequence[str], until: datetime) -> bool:
    """True when the marks of these acts are now covered."""
    try:
        async with pool.connection() as conn:
            await conn.execute(OPEN_SQL, {"ids": list(act_ids), "until": until})
        return True
    except Exception as exc:  # noqa: BLE001 -- the question is still worth asking; /health and the log say it
        logger.warning("look_back_marks_not_covered acts=%d err=%s: %s", len(act_ids), type(exc).__name__, str(exc)[:200])
        return False


async def uncover(pool: Any, act_ids: Sequence[str]) -> None:
    try:
        async with pool.connection() as conn:
            await conn.execute(CLOSE_SQL, {"ids": list(act_ids)})
    except Exception as exc:  # noqa: BLE001 -- cover_until ends it without this
        logger.warning("look_back_marks_not_uncovered acts=%d err=%s: %s", len(act_ids), type(exc).__name__, str(exc)[:200])


async def uncover_all(pool: Any) -> bool:
    """Every mark is back at once. For the switch turned off and for the stop rule. True when nothing is covered any more."""
    try:
        async with pool.connection() as conn:
            await conn.execute(CLOSE_ALL_SQL)
        return True
    except UndefinedTable:               # never made, or taken away by the undo of its SQL file
        return True
    except Exception as exc:  # noqa: BLE001 -- cover_until ends it without this
        logger.warning("look_back_marks_not_uncovered acts=all err=%s: %s", type(exc).__name__, str(exc)[:200])
        return False


async def is_covered(pool: Any, act_id: str) -> bool:
    try:
        async with pool.connection() as conn:
            return await (await conn.execute(IS_OPEN_SQL, {"id": act_id})).fetchone() is not None
    except Exception as exc:  # noqa: BLE001 -- fail open
        logger.warning("look_back_marks_unread act=%s err=%s", act_id, type(exc).__name__)
        return False


def covered_row(row: dict[str, Any]) -> dict[str, Any]:
    out = {**row, **dict.fromkeys(COVERED), "outcome_source": SOURCE_COVERED}
    if row.get("outcome_note") is not None:
        own = own_words(row["outcome_note"]) if row.get("actor") == "prime" else None
        out["outcome_note"] = NOTE_COVERED + (f"{OWN_WORDS_FOLLOW}{own}" if own else "")
    return out
