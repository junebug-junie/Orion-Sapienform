"""What use and holding do to a memory's place in recall (living memory, build 1).

Design: docs/superpowers/specs/2026-12-24-living-memory-design.md. Recall lowers a memory by age alone. With marks, the
clock starts at the last reply that used it (``orion/living_memory/fold.py``). This module reads the marks and holds, and
writes down, for every memory the reranker scored, why it ranked where it did: today's order and the order with marks,
side by side. The prompt gets today's order until RECALL_LIVED_MEMORY_MARKS_STEER is on, and
that switch does nothing until A_MARK_CAN_BE_VOIDED.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Dict, List, Sequence

from orion.living_memory.fold import Hold, Mark, Touched, nearness, touched_by

logger = logging.getLogger("orion-recall.lived_marks")

# Marks may not steer while one known-false mark cannot be taken out (design, "Before steering may be switched on"). Orion asked
# for this to be code and not only prose. The change that builds the void sets this to True, with its test.
A_MARK_CAN_BE_VOIDED = False

# All of it, each refresh: a mark is one row per memory a chat reply used, some tens a month. The bound is a safety stop.
MARKS_SQL = """
SELECT m.memory_ref, m.output_ref, m.organ, m.output_at AS at FROM memory_mark m
WHERE m.reading_id = (SELECT u.reading_id FROM memory_use_reading u WHERE u.output_ref = m.output_ref AND u.status = 'read' ORDER BY u.read_at DESC LIMIT 1)
ORDER BY m.output_at DESC LIMIT 20000
"""
HOLDS_SQL = "SELECT memory_ref, action, at FROM memory_hold_event ORDER BY at DESC LIMIT 20000"


async def load_touched(pool: Any) -> Dict[str, Touched]:
    """asyncpg pool -> memory ref -> what touched it. Raises when it cannot be read; the caller keeps today's order."""
    marks = [Mark(r["memory_ref"], r["output_ref"], r["organ"], r["at"]) for r in await pool.fetch(MARKS_SQL)]
    holds = [Hold(r["memory_ref"], r["action"], r["at"]) for r in await pool.fetch(HOLDS_SQL)]
    return touched_by(marks, holds)


def near_with(touched: Dict[str, Touched], now: datetime) -> Callable[[Any], float]:
    return lambda rec: nearness(rec.occurred_at, touched.get(rec.doc_id), now)


def why_ranked(reranked: Sequence[tuple[Any, float]], *, min_fit: float, now: datetime, touched: Dict[str, Touched] | None,
               fit_of: Callable[[float], float], recency_of: Callable[[Any, datetime], float],
               weights: Dict[str, float], in_window: Callable[[Any], bool] | None,
               today: Sequence[str], with_marks: Sequence[str] | None) -> Dict[str, Any]:
    """The stored reason, best fit first. A memory under the bar keeps only its fit: nothing else was looked at.

    ``touched`` None: the marks could not be read, so there is no second order (never shown as "no change")."""
    rows: List[Dict[str, Any]] = []
    for rec, logit in sorted(reranked, key=lambda x: -x[1]):
        fit = fit_of(float(logit))
        row: Dict[str, Any] = {"id": rec.doc_id, "logit": round(float(logit), 3)}
        if fit >= min_fit:
            age = recency_of(rec.occurred_at, now)
            row.update(age=round(weights["recency"] * age, 4), importance=round(weights["importance"] * rec.importance, 4),
                       correction=weights["correction"] if rec.is_correction else 0.0,
                       window=weights["window"] if in_window is not None and in_window(rec) else 0.0)
            if touched is not None:
                row["near"] = round(weights["recency"] * nearness(rec.occurred_at, touched.get(rec.doc_id), now), 4)
        rows.append(row)
    return {"rows": rows, "today": list(today), "with_marks": None if with_marks is None else list(with_marks),
            "marks_read": touched is not None}


__all__ = ["A_MARK_CAN_BE_VOIDED", "HOLDS_SQL", "MARKS_SQL", "load_touched", "near_with", "why_ranked"]
