"""GET /expecting/findings: Orion's guesses that keep going wrong with no known cause, for Prime's agenda.

orion-mind asks once a minute and puts them on the agenda beside what the explorers found (services/orion-mind/app/prime_agenda.py).
The rules are orion/expecting/unexplained.py. This only reads: the guesses and results belong to orion-prediction."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException

from orion.expecting.unexplained import findings

logger = logging.getLogger("orion-durable-runs.expecting")

# Over all time: which three misses belong together must not change when an old one leaves a window.
MISSES_SQL = """
SELECT e.expectation_id, e.family, e.item_text, e.word, e.usual_n, e.opened_at, e.deadline, e.act_id, e.orion_can_cause, e.claim_ids,
       r.result, r.weight, r.settled_at
FROM mind_expectation e JOIN mind_expectation_result r USING (expectation_id)
WHERE e.with_picture AND r.weight < 0 AND cardinality(e.claim_ids) > 0
"""
EFFECTS_SQL = """
SELECT claim_kind, action, series_id, ci_lo, ci_hi FROM prediction_effect_estimate
WHERE claim_kind = 'experimental_effect' ORDER BY created_at DESC
"""
LEADS_SQL = "SELECT edges FROM causal_geometry_snapshots ORDER BY generated_at DESC LIMIT 1"


async def read_findings(pool: Any, since: datetime) -> dict[str, Any]:
    async with pool.connection() as conn:
        async def rows(sql: str) -> list[dict[str, Any]]:
            return [dict(r) for r in await (await conn.execute(sql)).fetchall()]

        misses, effects = await rows(MISSES_SQL), await rows(EFFECTS_SQL)
    edges: Optional[list[Any]] = None
    try:  # a connection of its own: a lead that cannot be read costs its words, never the thread
        async with pool.connection() as conn:
            row = await (await conn.execute(LEADS_SQL)).fetchone()
        edges = list(row["edges"] or []) if row else []
    except Exception as exc:  # noqa: BLE001
        logger.warning("expecting_leads_unread err=%s: %s", type(exc).__name__, str(exc)[:160])
    return {"findings": [f.model_dump(mode="json") for f in findings(misses, effects=effects, edges=edges, since=since)]}


def build_expecting_router(pool: Callable[[], Any], is_on: Callable[[], bool]) -> APIRouter:
    router = APIRouter(prefix="/expecting", tags=["expecting"])

    @router.get("/findings")
    async def expecting_findings(since: datetime) -> dict[str, Any]:
        if not is_on():
            return {"findings": []}
        if since.tzinfo is None:
            raise HTTPException(422, "since needs a time zone")
        if pool() is None:
            raise HTTPException(503, "no database")
        try:
            return await read_findings(pool(), since)
        except Exception as exc:  # noqa: BLE001 -- an empty list would say that nothing went wrong
            logger.warning("expecting_findings_unread err=%s: %s", type(exc).__name__, str(exc)[:200])
            raise HTTPException(503, f"the guesses could not be read ({type(exc).__name__})") from exc

    return router
