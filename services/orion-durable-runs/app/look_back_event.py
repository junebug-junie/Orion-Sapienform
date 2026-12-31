"""Puts a day of looking back into Orion's chronology: one ``temporal_self_event`` row, kind ``look_back_day``.

Without it the longest questions Orion is asked about their own life would be the one thing their day leaves out (Orion's first review
of PR #6062). The row says that they looked back and at which acts. No grade, no word of an answer, and not how many they declined, so
nothing that reads the chronology gets the answers. Made by the adapter that reads it back (orion/temporal_self/sources.py). The first
write wins: an answer put right later the same day changes nothing here. No row when no answer was saved.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import date
from typing import Any, Optional

from orion.schemas.look_back_run import LookBackDayMomentV1
from orion.temporal_self.sources import look_back_day

logger = logging.getLogger("orion-durable-runs.look_back_event")

INSERT_SQL = """
INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref, related_refs, label, payload_json)
VALUES (%(event_id)s, %(day_id)s, %(occurred_at)s, %(source_kind)s, %(source_table)s, %(source_ref)s, %(related_refs)s, %(label)s, %(payload)s::jsonb)
ON CONFLICT (event_id) DO NOTHING
"""


def row_of(day: date, act_ids: list[str], at: str, tz_name: str) -> dict[str, Any]:
    event = look_back_day({"event_id": f"look_back_day:{day}", "occurred_at": at,
                           "payload_json": LookBackDayMomentV1(day=day, act_ids=act_ids).model_dump(mode="json")}, tz_name)
    row = event.model_dump(include={"event_id", "day_id", "occurred_at", "source_kind", "source_table", "source_ref", "related_refs", "label"})
    return {**row, "payload": json.dumps(event.payload)}


async def store_day(pool: Any, store: Any, day: date, tz_name: str) -> Optional[bool]:
    """True: this call wrote it. False: it was there, or there is nothing to write. None: it failed, and the next tick tries again. It never
    raises: the answers are saved, and a missing moment is no reason to fail the run."""
    try:
        looked = await asyncio.to_thread(store.looked_back_at, day)
        if looked is None:
            return False
        async with pool.connection() as conn:
            cur = await conn.execute(INSERT_SQL, row_of(day, *looked, tz_name))
            return cur.rowcount == 1
    except Exception as exc:  # noqa: BLE001
        logger.warning("look_back_day_not_stored day=%s err=%s: %s", day, type(exc).__name__, exc)
        return None
