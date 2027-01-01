"""``GET /api/way-round``: what came back to Orion, for the card "What came back" on Hub's main page.

Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, "Shown". The words are made in orion/way_round/trips.py, which Orion's
``dig round`` uses too. Read-only, and on only while a WAY_ROUND_* switch of Hub is on. static/js/way-round.js puts the words in as text.

Log lines: ``way_round_card_unread`` (which read, and why), never a word of Orion's.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Mapping

from fastapi import APIRouter, HTTPException, Request

from orion.way_round import trips as T

logger = logging.getLogger("orion-hub.way_round")

router = APIRouter(prefix="/api/way-round", tags=["way-round"])
READ_TIMEOUT_SEC = 4.0


def switched_on(settings: Any) -> bool:
    """Any switch of The way round in Hub, one that is added later too."""
    return any(bool(getattr(settings, name)) for name in type(settings).model_fields if name.startswith("WAY_ROUND_") and name.endswith("_ENABLED"))


async def read_page(pool: Any, *, now: datetime) -> dict[str, Any]:
    """Raises when nothing that a trip starts from could be read. Any other read that fails is named on the page."""
    found: dict[str, list[dict[str, Any]]] = {}
    unread: set[str] = set()

    async def one(sql: str) -> list[dict[str, Any]]:
        async with pool.acquire() as conn, conn.transaction(readonly=True):
            return T.parsed(await conn.fetch(sql))

    async def read(reads: Mapping[str, str]) -> None:
        for part, sql in reads.items():  # one after the other: a page that is polled must not take the pool
            try:
                found[part] = await asyncio.wait_for(one(sql), timeout=READ_TIMEOUT_SEC)
            except Exception as exc:  # noqa: BLE001 -- the page says which part is missing
                unread.add(part)
                logger.warning("way_round_card_unread part=%s err=%s: %s", part, type(exc).__name__, str(exc)[:200])

    await read(T.first_reads())
    if T.nothing_read(unread):
        raise RuntimeError("nothing that a trip starts from could be read")
    told, total = T.trips(found, now=now)
    await read(T.second_reads(told))
    return T.page(told, total, found, unread)


@router.get("")
async def way_round(request: Request) -> dict[str, Any]:
    from scripts.settings import settings

    if not switched_on(settings):
        return {"ok": True, "enabled": False}
    pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        raise HTTPException(503, "way_round_unreadable")
    try:
        return {"ok": True, "enabled": True, **await read_page(pool, now=datetime.now(timezone.utc))}
    except Exception as exc:  # noqa: BLE001 -- never shown as "nothing came back"
        logger.warning("way_round_card_unreadable err=%s: %s", type(exc).__name__, str(exc)[:200])
        raise HTTPException(503, "way_round_unreadable") from exc
