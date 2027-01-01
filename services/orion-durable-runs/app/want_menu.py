"""The wants Prime could take up that nothing offered: GET /wants/to-take-up (rules: orion/prime/wants_menu.py; design
docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30; the places and the names: 2026-12-24-life-of-a-want-design.md,
amendment of 2026-12-31). It writes one thing: the first read of each block keeps its draw in ``orion_want_draw``, and the rest of the block shows that one.
When that row can not be written or read, the list is answered all the same and the log says ``want_menu_draw_unkept``: a record must never cost Prime the wants
Orion holds (Orion's review, 2026-12-31). When the hashed list of private names (config/privacy/personal_terms.sha256) is missing or empty, the page answers 503,
so Prime's frame says that the list could not be read.

Logs carry counts and error types only: a want's words can name people.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException
from psycopg import Error as PgError

from orion.memory.mesh_edge import PERSON_NAMES_SQL, TOLD_NAMES_MAY_SQL, TOLD_NAMES_SQL
from orion.prime.wants_menu import LIST_PATH, WantsToTakeUpV1, block_of, draw, names_somebody, only_graded
from orion.privacy.public_text import PUBLIC_NAMES, load_hashes, name_hashes
from orion.schemas.orion_pursuit import LIVE_STATES
from orion.wants.offers import OFFER_LIFE

logger = logging.getLogger("orion-durable-runs.want-menu")

STATEMENT_TIMEOUT_MS = 5000
PEOPLE_TIMEOUT_MS = 1000  # orion-mind waits 4 s for the page. A stuck table of people must cost the drawn places only, not the held wants
DRAW_TIMEOUT_MS = 500     # each of three statements. A stuck ``orion_want_draw`` must cost the record only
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

KEPT_SQL = "SELECT want_ids FROM orion_want_draw WHERE block_start = %(block)s AND names_read"
# Two first reads at once: the second waits here for the first, writes nothing, and then reads the first one's draw.
KEEP_SQL = """
INSERT INTO orion_want_draw (block_start, names_read, drawn_at, want_ids, open_wants, named_ids, people_unnamed)
VALUES (%(block)s, %(read)s, %(at)s, %(ids)s, %(open)s, %(named)s, %(unnamed)s)
ON CONFLICT (block_start, names_read) DO NOTHING
"""


async def _rows(conn: Any, sql: str, **params: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def _if_there(conn: Any, table: str, sql: str, **params: Any) -> list[dict[str, Any]]:
    return await _rows(conn, sql, **params) if (await _rows(conn, THERE_SQL, t=table))[0]["y"] else []


async def _people(conn: Any) -> tuple[Optional[frozenset[str]], int]:
    """The names of the people Orion knows, hashed, and how many of them have a label that gives no name ("Mail carrier", or a name in small
    letters): a want about one of those is not seen. Juniper and Orion are not counted: the filter lets their names through on purpose. They do not make the list unread, or one such label would empty it for good. None: they could not be read, or there were none, which a house with people in it never
    has (orion/memory/mesh_edge.py refuses the same). In a savepoint, so the rest of the page still can be read."""
    try:
        async with conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = {PEOPLE_TIMEOUT_MS}")
            labels = [str(r["text"] or "") for r in await _rows(conn, PERSON_NAMES_SQL)]
            told = (await _rows(conn, TOLD_NAMES_MAY_SQL))[0]   # a name somebody told Orion and later replaced or took back is still theirs
            if told["there"] and told["may"]:
                labels += [str(r["text"]) for r in await _rows(conn, TOLD_NAMES_SQL)]
            await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
    except PgError as exc:
        logger.warning("want_menu_people_unread err=%s", type(exc).__name__)
        return None, 0
    people = name_hashes(labels)
    unnamed = sum(not name_hashes([label]) for label in labels if label.strip().lower() not in PUBLIC_NAMES)
    if not people:
        logger.warning("want_menu_people_unread err=no_names")
    return people or None, unnamed


async def _kept(conn: Any, row: dict[str, Any]) -> Optional[list[str]]:
    """The draw this block shows: the one already kept, or else the one in ``row``, kept now. None: a row that is no draw, or nothing could be
    kept or read. In a transaction of its own, after the reads, so that a failed commit does not cost the list either."""
    async def stored() -> list[dict[str, Any]]:
        return await _rows(conn, KEPT_SQL, block=row["block"]) if row["read"] else []
    try:
        async with conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = {DRAW_TIMEOUT_MS}")
            if not (kept := await stored()):
                await conn.execute(KEEP_SQL, row)
                kept = await stored()
    except PgError as exc:
        logger.warning("want_menu_draw_unkept err=%s", type(exc).__name__)
        return None
    return kept[0]["want_ids"] if kept else None


async def read_menu(pool: Any, now: datetime) -> WantsToTakeUpV1:
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            offers = [r for table, sql in OFFERED for r in await _if_there(conn, table, sql)]
            busy = {str(r["want_id"]) for r in await _if_there(conn, "orion_pursuit", LIVE_SQL, live=list(LIVE_STATES))}
            busy |= {str(r["want_id"]) for r in offers if r["offered_at"] > now - OFFER_LIFE}
            events = await _rows(conn, EVENTS_SQL)
            turns = {str(e["want_id"]): str(e["turn_corr"] or "") for e in events if e["action"] == "spoke"}
            every = sorted({str(e["turn_corr"]) for e in events if e["action"] in ("spoke", "changed") and e["turn_corr"]})
            said = {r["correlation_id"]: r["workflow"] for r in await _if_there(conn, "harness_turn_trace", SAID_IN_SQL, turns=every)}
            (people, unnamed), block = await _people(conn), block_of(now)
            how = dict(busy=busy, block=block, offers=offers, graded=only_graded(events, said), named=names_somebody(events, load_hashes(), people or ()))
            if people is None:
                menu = draw(events, **how, kept=()).model_copy(update={"names_read": False})
            else:
                menu = draw(events, **how)
        kept = await _kept(conn, {"block": block, "read": menu.names_read, "at": now, "ids": [w.want_id for w in menu.wants if not w.held],
                                  "open": menu.open_wants, "named": menu.named_ids, "unnamed": unnamed if menu.names_read else None})
        if kept is not None:
            menu = draw(events, **how, kept=kept)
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
