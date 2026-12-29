"""Stores what a camera answered when Prime asked it a question, as one experience of the camera organ.

Design: docs/superpowers/specs/2026-12-25-prime-looks-design.md. orion-mind posts one ``CameraAnswerV1`` when an answer came (POST
/prime/look-answer). One ``temporal_self_event`` row, no table of its own. The row is made by the same adapter that reads it back
(orion/temporal_self/sources.py), so the chronicle can not say something else about it later. The first write wins.
"""
from __future__ import annotations

import json
from typing import Any

from orion.prime.look import EVENT_PREFIX
from orion.schemas.prime_look import CameraAnswerV1
from orion.temporal_self.sources import camera_answer

INSERT_SQL = """
INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref, subject_ref, verdict, label, payload_json)
VALUES (%(event_id)s, %(day_id)s, %(occurred_at)s, %(source_kind)s, %(source_table)s, %(source_ref)s, %(subject_ref)s, %(verdict)s, %(label)s,
        %(payload)s::jsonb)
ON CONFLICT (event_id) DO NOTHING
"""


def row_of(answer: CameraAnswerV1, tz_name: str) -> dict[str, Any]:
    event = camera_answer({"event_id": EVENT_PREFIX + answer.look_id, "occurred_at": answer.answered_at,
                           "payload_json": answer.model_dump(mode="json")}, tz_name)
    row = event.model_dump(include={"event_id", "day_id", "occurred_at", "source_kind", "source_table", "source_ref", "subject_ref", "verdict", "label"})
    return {**row, "payload": json.dumps(event.payload)}


async def store_answer(pool: Any, answer: CameraAnswerV1, tz_name: str) -> dict[str, Any]:
    """``stored``: this call wrote it. False: it was there already."""
    row = row_of(answer, tz_name)
    async with pool.connection() as conn:
        cur = await conn.execute(INSERT_SQL, row)
        return {"stored": cur.rowcount == 1, "event_id": row["event_id"]}
