"""orion-explorer: bounded explorers that keep looking round the mesh between Prime's thoughts (issue #5157, tasks C6 to C12).

Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, sections 3 to 7. In shadow: what it finds stays in its own
tables until issue #5158. HTTP: health, what is under way, and one chain from its start to its findings.
"""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from orion.core.bus.bus_service_chassis import ChassisConfig, Hunter
from orion.exploration.rules import public_work
from orion.integration.organs import load_organs
from orion.postgres.dsn import require_nonempty, require_role
from orion.rhythm.registry import load_clock_registry
from orion.schemas.exploration import HIDDEN_WORK_FIELDS
from orion.schemas.presence import PRIME_PRESENCE_CHANNEL, PRIME_PRESENCE_KEY, parse_presence, presence_now

from app.coordinator import Coordinator
from app.now_read import NowReader
from app.proposer import Proposer
from app.readers import Readers
from app.settings import Settings, get_settings
from app.store import Store

ROLE = "orion_explorer"
_settings = get_settings()
logging.basicConfig(level=getattr(logging, _settings.log_level.upper(), logging.INFO))
logger = logging.getLogger("orion-explorer.main")

coordinator: Optional[Coordinator] = None


class Presence:
    """Prime's presence, read before every look and every step. It cannot be read: OFF."""

    def __init__(self, redis: Any) -> None:
        self.redis = redis

    async def __call__(self) -> tuple[str, str, str]:
        try:
            raw = await asyncio.wait_for(self.redis.get(PRIME_PRESENCE_KEY), timeout=2.0)
        except Exception as exc:  # noqa: BLE001
            return "off", "low_activity", f"unread: {type(exc).__name__}"
        return presence_now(parse_presence(raw), datetime.now(timezone.utc))


def graph_client(s: Settings) -> Any:
    """None without the read-only user: a login that could write is never used in its place."""
    if not s.falkordb_user:
        return None
    from orion.graph.falkor_client import RedisGraphQueryClient

    return RedisGraphQueryClient(uri=s.falkordb_uri, graph_name=s.falkordb_graph, read_only=True, socket_timeout=10.0,
                                 socket_connect_timeout=3.0, username=s.falkordb_user, password=s.falkordb_password)


def build(s: Settings, pool: Any, presence: Any) -> Coordinator:
    graph, graph_error = None, "no read-only graph user"
    try:
        graph, graph_error = graph_client(s), None if s.falkordb_user else graph_error
    except Exception as exc:  # noqa: BLE001 -- it costs the graph looks, which say so, and nothing else
        graph_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        logger.error("graph_client_not_built %s", graph_error)
    store, readers = Store(pool), Readers(pool, graph=graph)
    readers.graph_error = graph_error
    clocks = {c.id: c.source.temporal_source_kind for c in load_clock_registry().clocks.values() if c.source.temporal_source_kind}
    return Coordinator(s, store, readers, presence, now_reader=NowReader(s.now_url), clock_kinds=clocks, organ_of=load_organs().organ_of,
                       proposer=Proposer(store, readers, s.chroma_url) if s.candidates_enabled else None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global coordinator
    s, stop = _settings, asyncio.Event()
    cfg = ChassisConfig(service_name=s.service_name, service_version=s.service_version, node_name=s.node_name, bus_url=s.orion_bus_url,
                        bus_enabled=s.orion_bus_enabled, heartbeat_interval_sec=s.heartbeat_interval_sec)
    pool = AsyncConnectionPool(conninfo=require_nonempty(s.postgres_uri, "EXPLORER_PG_DSN", ROLE), min_size=1, max_size=s.workers + 3, open=False,
                               kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                                       "application_name": "orion-explorer"})
    redis = aioredis.from_url(s.orion_bus_url, decode_responses=True, socket_timeout=3.0, socket_connect_timeout=3.0)
    tasks: list[asyncio.Task] = []
    hunter: Any = None
    await pool.open()
    async with pool.connection() as conn:
        require_role((await (await conn.execute("SELECT current_user AS u")).fetchone())["u"], ROLE)
    coordinator = build(s, pool, Presence(redis))
    tasks.append(asyncio.create_task(coordinator.run_forever(stop), name="explorer-coordinator"))
    if s.orion_bus_enabled:
        # It also sends this service's heartbeat. The message only says "look now": the stored value is read on every pass.
        async def told(_env: Any) -> None:
            coordinator.nudge()
        hunter = Hunter(cfg, handler=told, patterns=[PRIME_PRESENCE_CHANNEL])
        await hunter.start_background()
    logger.info("orion_explorer_started workers=%d db_seconds_per_day=%.0f graph=%s", s.workers, s.db_seconds_per_day,
                coordinator.readers.graph_error or "read-only user")
    try:
        yield
    finally:
        stop.set()
        for t in tasks:
            try:
                await asyncio.wait_for(t, timeout=10.0)
            except Exception:  # noqa: BLE001
                t.cancel()
        if hunter is not None:
            await hunter.stop()
        await redis.aclose()
        await pool.close()


app = FastAPI(title="orion-explorer", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    if coordinator is None:
        return {"ok": False, "service": _settings.service_name, "error": "not started"}
    state = coordinator.health()
    return {"ok": state["last_error"] is None, "service": _settings.service_name, "version": _settings.service_version, **state}


def _ready() -> Coordinator:
    if coordinator is None:
        raise HTTPException(503, "not started")
    return coordinator


@app.get("/exploration/now")
async def exploration_now() -> dict[str, Any]:
    """What is under way, what closed in the last day and why not, and what a look costs. The mode of a look is left out while the
    comparison of modes runs."""
    c = _ready()
    return await c.report(hide=await c.store.hiding())


@app.get("/exploration/chain/{chain_id}")
async def exploration_chain(chain_id: str) -> dict[str, Any]:
    """One chain: its looks with every step, and what they found."""
    if not re.fullmatch(r"[0-9a-f]{32}", chain_id):
        raise HTTPException(422, "a chain id is 32 hex characters")
    c = _ready()
    got = await c.store.chain(chain_id)
    if got is None:
        raise HTTPException(404, "no such chain")
    hide = await c.store.hiding()
    chain, work, found = got
    return {"chain": chain.model_dump(mode="json"), "work": [public_work(w.model_dump(mode="json"), HIDDEN_WORK_FIELDS, hide=hide) for w in work],
            "findings": [f.model_dump(mode="json") for f in found], "fields_hidden": list(HIDDEN_WORK_FIELDS) if hide else []}
