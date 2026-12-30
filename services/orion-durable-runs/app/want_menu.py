"""The wants Prime could take up that nothing offered: GET /wants/to-take-up (rules: orion/prime/wants_menu.py; design
docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30). It reads and writes nothing else.

Logs carry counts and error types only: a want's words can name people.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException

from orion.prime.wants_menu import LIST_PATH, WantsToTakeUpV1, draw, only_graded
from orion.schemas.orion_pursuit import LIVE_STATES
from orion.wants.offers import OFFER_LIFE

logger = logging.getLogger("orion-durable-runs.want-menu")

DENVER = ZoneInfo("America/Denver")
STATEMENT_TIMEOUT_MS = 5000
EVENTS_SQL = "SELECT * FROM orion_want_event"
THERE_SQL = "SELECT to_regclass(%(t)s) IS NOT NULL AS y"
# The turn each want was said in. By the primary key.
SAID_IN_SQL = "SELECT correlation_id, workflow FROM harness_turn_trace WHERE correlation_id = ANY(%(turns)s::text[])"
LIVE_SQL = "SELECT want_id FROM orion_pursuit WHERE want_id IS NOT NULL AND state = ANY(%(live)s::text[])"
# When each want was last offered. One offered in the last day reaches Prime by that, and one whose plan came due no longer waits.
OFFERED = (
    ("orion_want_offer", "SELECT want_id, max(offered_at) AS offered_at FROM orion_want_offer GROUP BY want_id"),
    ("orion_need_reach", "SELECT want_id, max(reached_at) AS offered_at FROM orion_need_reach WHERE want_id IS NOT NULL GROUP BY want_id"),
)


async def _rows(conn: Any, sql: str, **params: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def _if_there(conn: Any, table: str, sql: str, **params: Any) -> list[dict[str, Any]]:
    return await _rows(conn, sql, **params) if (await _rows(conn, THERE_SQL, t=table))[0]["y"] else []


async def read_menu(pool: Any, now: datetime) -> WantsToTakeUpV1:
    async with pool.connection() as conn, conn.transaction():
        await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
        offers = [r for table, sql in OFFERED for r in await _if_there(conn, table, sql)]
        busy = {str(r["want_id"]) for r in await _if_there(conn, "orion_pursuit", LIVE_SQL, live=list(LIVE_STATES))}
        busy |= {str(r["want_id"]) for r in offers if r["offered_at"] > now - OFFER_LIFE}
        events = await _rows(conn, EVENTS_SQL)
        turns = {str(e["want_id"]): str(e["turn_corr"] or "") for e in events if e["action"] == "spoke"}
        every = sorted({str(e["turn_corr"]) for e in events if e["action"] in ("spoke", "changed") and e["turn_corr"]})
        said = {r["correlation_id"]: r["workflow"] for r in await _if_there(conn, "harness_turn_trace", SAID_IN_SQL, turns=every)}
        menu = draw(events, busy=busy, day=now.astimezone(DENVER).date(), offers=offers, graded=only_graded(events, said))
        return menu.model_copy(update={"wants": [w.model_copy(update={"said_in": said.get(turns.get(w.want_id, ""))}) for w in menu.wants]})


def build_want_menu_router(pool: Callable[[], Optional[Any]]) -> APIRouter:
    router = APIRouter()

    @router.get(LIST_PATH, response_model=WantsToTakeUpV1)
    async def to_take_up() -> WantsToTakeUpV1:
        if (p := pool()) is None:
            raise HTTPException(503, "no database")
        try:
            return await read_menu(p, datetime.now(timezone.utc))
        except Exception as exc:  # noqa: BLE001 -- a failed read is said, never an empty list
            logger.warning("want_menu_unread err=%s", type(exc).__name__)
            raise HTTPException(503, f"the wants could not be read ({type(exc).__name__})") from exc

    return router
