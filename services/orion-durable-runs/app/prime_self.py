"""Orion's own words for Prime, with a blind holdback arm (Join 5, step 9d).

Design: docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md ("Join 5: Self at the center", step 9d).

* Prime, at each thought (``PRIME_READS_SELF_ENABLED``): ``POST /self/prime-read``. On a share of thoughts the words
  are held back. The arm is drawn at random here and stored in ``prime_self_arm``, which ``orion_readonly`` cannot
  see. So no log line and no error in this file may name an arm. A thought whose arm could not be stored gets no
  words: it would be in neither group.
* Reads ``self:definition`` via the shared ``SELF_DEFINITION_SQL`` (whole, never cut, skipping withdrawn answers)
  and gates it on ``STORY_SQL`` so pre-story audits are never shown as who Orion is. Also reads ``self:showing:prime``
  when present. Never writes to ``self_concept_history``.
* NO READER GETS IT WHILE AN ATTENTION WINNER TEST IS OPEN, whatever the switches say.
"""
from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from fastapi import APIRouter, HTTPException

from app.understanding_picture import attention_test_open
from app.understanding_store import _all
from orion.schemas.prime_self import (
    PRIME_SELF_PATH,
    PrimeSelfAbsent,
    PrimeSelfAskV1,
    PrimeSelfReadV1,
    format_prime_self_text,
)
from orion.self_state.reader import SELF_DEFINITION_SQL
from orion.understanding.self_context import STORY_SQL

logger = logging.getLogger("orion-durable-runs.prime_self")

MIGRATION = "services/orion-sql-db/manual_migration_prime_reads_self_v1.sql"

PRIME_SHOWING_SQL = """
SELECT entry_id, content, version, evidence_refs, created_at, current_user AS read_role
FROM self_concept_history
WHERE concept_id = 'self:showing:prime'
  AND produced_by = 'curiosity_self_inquiry'
  AND withdrawn_at IS NULL
  AND created_at >= (
      SELECT min(started_at) FROM self_now_sitting
      WHERE to_jsonb(self_now_sitting)->>'story_refs' IS NOT NULL
  )
ORDER BY created_at DESC
LIMIT 1
"""

# One answer per thought. Prime's thought ids are in the block chat turns read, and a turn's tools can reach this
# service: a second answer would tell which group the thought was in. Prime asks once per id, and every try of a
# thought has a new id.
DRAW_SQL = """
INSERT INTO prime_self_arm (thought_id, drawn_at, entry_id, showing_entry_id, arm, self_age_days, showing_age_days)
VALUES (%(thought_id)s, %(at)s, %(entry_id)s, %(showing_entry_id)s, %(arm)s, %(age_days)s, %(showing_age_days)s)
ON CONFLICT (thought_id) DO NOTHING RETURNING arm
"""


def _picture_trial_active(settings: Any) -> bool:
    """True only while the step 1b holdback trial is drawing arms (holdback > 0), not once the picture stays on permanently."""
    return (
        bool(getattr(settings, "understanding_reaches_prime_enabled", False))
        and float(getattr(settings, "understanding_prime_holdback_fraction", 0.3)) > 0.0
    )


def prime_self_active(settings: Any) -> bool:
    """Step 9d is on and may act: its switch, no picture holdback trial active, and no attention test."""
    return (
        bool(getattr(settings, "prime_reads_self_enabled", False))
        and not _picture_trial_active(settings)
        and not attention_test_open()
    )


class PrimeSelfDesk:
    def __init__(
        self,
        pool: Any,
        settings: Any,
        *,
        test_open: Callable[[], bool] = attention_test_open,
        draw: Callable[[], float] = random.SystemRandom().random,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.pool, self.test_open, self.draw, self.now = pool, test_open, draw, now
        self.to_prime = bool(getattr(settings, "prime_reads_self_enabled", False))
        self.picture_on = _picture_trial_active(settings)
        self.holdback = float(getattr(settings, "prime_self_holdback_fraction", 0.3))

    async def _read(self) -> tuple[Optional[str], Optional[str], Optional[str], Optional[float], Optional[float], Optional[PrimeSelfAbsent]]:
        """(formatted_text, entry_id, showing_entry_id, age_days, showing_age_days, absent_reason)."""
        if self.test_open():
            return None, None, None, None, None, "attention_test_open"
        now = self.now()
        try:
            async with self.pool.connection() as conn:
                defs = await _all(conn, SELF_DEFINITION_SQL)
                if not defs:
                    return None, None, None, None, None, "no_definition"
                definition: Mapping[str, Any] = defs[0]
                entry_id = str(definition.get("entry_id") or "").strip()
                if not entry_id or not await _all(conn, STORY_SQL, {"entry_id": entry_id}):
                    return None, None, None, None, None, "not_a_story"
                showings = await _all(conn, PRIME_SHOWING_SQL)
                showing = showings[0] if showings else None
        except Exception as exc:  # noqa: BLE001 -- the thought goes on without it
            logger.warning("prime_self_unread err=%s: %s", type(exc).__name__, str(exc)[:200])
            return None, None, None, None, None, "read_failed"
        text, age_days, showing_age_days = format_prime_self_text(definition, showing, now=now)
        if not text:
            return None, None, None, None, None, "no_definition"
        showing_used = showing if showing and str(showing.get("content") or "").strip() else None
        showing_entry_id = str(showing_used.get("entry_id") or "").strip() or None if showing_used else None
        return text, entry_id, showing_entry_id, age_days, showing_age_days, None

    async def for_prime(self, thought_id: str) -> PrimeSelfReadV1:
        if not self.to_prime:
            return PrimeSelfReadV1(offered=False, reason="switch_off")
        if self.picture_on:
            return PrimeSelfReadV1(offered=False, reason="picture_trial_active")
        text, entry_id, showing_entry_id, age_days, showing_age_days, absent = await self._read()
        if absent is not None or not text or not entry_id:
            return PrimeSelfReadV1(offered=False, reason=absent or "no_definition")
        try:
            async with self.pool.connection() as conn:
                drawn = await _all(conn, DRAW_SQL, {
                    "thought_id": thought_id,
                    "at": self.now(),
                    "entry_id": entry_id,
                    "showing_entry_id": showing_entry_id,
                    "arm": "held_back" if self.draw() < self.holdback else "shown",
                    "age_days": age_days,
                    "showing_age_days": showing_age_days,
                })
        except Exception as exc:  # noqa: BLE001 -- the error's type only: its text can hold the row, and so the arm
            logger.warning("prime_self_not_offered err=%s: is %s applied, and its rights", type(exc).__name__, MIGRATION)
            return PrimeSelfReadV1(offered=False, reason="group_not_stored")
        if not drawn:
            return PrimeSelfReadV1(offered=False, reason="already_asked")
        return PrimeSelfReadV1(offered=True, text=text if drawn[0]["arm"] == "shown" else None)


def build_prime_self_router(desk_of: Callable[[], Optional[PrimeSelfDesk]]) -> APIRouter:
    router = APIRouter()

    def on() -> PrimeSelfDesk:
        desk = desk_of()
        if desk is None:
            raise HTTPException(503, "durable runs admission is not running")
        return desk

    @router.post(PRIME_SELF_PATH)
    async def prime_self_read(body: PrimeSelfAskV1) -> dict[str, Any]:
        return (await on().for_prime(body.thought_id)).model_dump(mode="json")

    return router
