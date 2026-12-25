"""orion-explorer: bounded explorers that keep looking round the mesh between Prime's thoughts (issue #5157, tasks C6 to C12).

Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, sections 3 to 9. HTTP: health, what is under way, one chain from
its start to its findings, and the findings as Prime's agenda reads them (issue #5158).
"""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Optional

import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Query
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import AwareDatetime

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, Hunter
from orion.exploration.rules import pick_refusal, public_work
from orion.integration.organs import load_organs
from orion.postgres.dsn import require_nonempty, require_role
from orion.rhythm.registry import load_clock_registry
from orion.schemas.agenda import (EXPLORATION_FINDING_CHANNEL, EXPLORATION_FINDING_KIND, FINDINGS_PAGE_MAX, PRIME_AGENDA_CHANNEL,
                                  PRIME_AGENDA_KEY, AgendaFindingsPageV1, ExplorationFindingStoredV1)
from orion.schemas.exploration import HIDDEN_WORK_FIELDS, ExplorationFindingV1, ExplorationPickAnswerV1, ExplorationPickRequestV1
from orion.schemas.exploration_commission import (EvidencePageV1, FINDINGS_MAX, InvestigationEndV1, InvestigationOpenV1, InvestigationPageV1,
                                                  InvestigationStepV1)
from orion.schemas.presence import PRIME_PRESENCE_CHANNEL, PRIME_PRESENCE_KEY, parse_presence, presence_now

from app.agenda_page import findings_page
from app.coordinator import PICK_WALL_SEC, Coordinator
from app.investigations import Investigations, NotThere, Refused
from app.proposer import Proposer
from app.readers import Readers
from app.settings import Settings, get_settings
from app.store import Store

ROLE = "orion_explorer"
_settings = get_settings()
logging.basicConfig(level=getattr(logging, _settings.log_level.upper(), logging.INFO))
logger = logging.getLogger("orion-explorer.main")

coordinator: Optional[Coordinator] = None
investigations: Optional[Investigations] = None


class Presence:
    """Prime's presence, read before every look and every step. It cannot be read: OFF."""

    def __init__(self, redis: Any) -> None:
        self.redis = redis

    async def __call__(self) -> tuple[str, str, str, Optional[str]]:
        try:
            raw = await asyncio.wait_for(self.redis.get(PRIME_PRESENCE_KEY), timeout=2.0)
        except Exception as exc:  # noqa: BLE001
            return "off", "low_activity", f"unread: {type(exc).__name__}", "prime: unread"
        state, now = parse_presence(raw), datetime.now(timezone.utc)
        return *presence_now(state, now), pick_refusal(state, now)


class Agenda:
    """Prime's saved agenda, read before every step. A read that fails says why: it is never "no answer"."""

    def __init__(self, redis: Any) -> None:
        self.redis = redis

    async def __call__(self) -> tuple[Optional[str], Optional[str]]:
        try:
            return await asyncio.wait_for(self.redis.get(PRIME_AGENDA_KEY), timeout=2.0), None
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {str(exc)[:200]}"


def teller(s: Settings, bus: Any) -> Any:
    """Says that a finding was stored. Ids only: orion-mind reads the rows from GET /exploration/findings."""
    async def tell(row: ExplorationFindingV1) -> None:
        stored = ExplorationFindingStoredV1(finding_ids=[row.finding_id], stored_at=datetime.now(timezone.utc))
        await bus.publish(EXPLORATION_FINDING_CHANNEL, BaseEnvelope(
            kind=EXPLORATION_FINDING_KIND, source=ServiceRef(name=s.service_name, version=s.service_version, node=s.node_name),
            payload=stored.model_dump(mode="json")))
    return tell


def picker(s: Settings) -> Any:
    """Asks orion-durable-runs, which counts and bids for the call. When it does not answer, the step is code's."""
    import requests

    def ask(want: ExplorationPickRequestV1) -> ExplorationPickAnswerV1:
        got = requests.post(f"{s.pick_url.rstrip('/')}/exploration/pick", json=want.model_dump(mode="json"), timeout=(3.0, PICK_WALL_SEC - 10))
        got.raise_for_status()
        return ExplorationPickAnswerV1.model_validate(got.json())

    async def pick(want: ExplorationPickRequestV1) -> ExplorationPickAnswerV1:
        return await asyncio.to_thread(ask, want)
    return pick


def graph_client(s: Settings) -> Any:
    """None without the read-only user: a login that could write is never used in its place."""
    if not s.falkordb_user:
        return None
    from orion.graph.falkor_client import RedisGraphQueryClient

    return RedisGraphQueryClient(uri=s.falkordb_uri, graph_name=s.falkordb_graph, read_only=True, socket_timeout=10.0,
                                 socket_connect_timeout=3.0, username=s.falkordb_user, password=s.falkordb_password)


def build(s: Settings, pool: Any, presence: Any, agenda: Any) -> Coordinator:
    graph, graph_error = None, "no read-only graph user"
    try:
        graph, graph_error = graph_client(s), None if s.falkordb_user else graph_error
    except Exception as exc:  # noqa: BLE001 -- it costs the graph looks, which say so, and nothing else
        graph_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        logger.error("graph_client_not_built %s", graph_error)
    store, readers = Store(pool), Readers(pool, graph=graph)
    readers.graph_error = graph_error
    clocks = {c.id: c.source.temporal_source_kind for c in load_clock_registry().clocks.values() if c.source.temporal_source_kind}
    return Coordinator(s, store, readers, presence, agenda, clock_kinds=clocks, organ_of=load_organs().organ_of, pick=picker(s),
                       proposer=Proposer(store, readers, s.chroma_url) if s.candidates_enabled else None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global coordinator, investigations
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
    coordinator = build(s, pool, Presence(redis), Agenda(redis))
    investigations = Investigations(Store(pool), coordinator.readers) if s.investigations_enabled else None
    if s.orion_bus_enabled:
        # It also sends this service's heartbeat. The message only says "look now": the stored value is read on every pass.
        async def told(_env: Any) -> None:
            coordinator.nudge()
        hunter = Hunter(cfg, handler=told, patterns=[PRIME_PRESENCE_CHANNEL, PRIME_AGENDA_CHANNEL])
        await hunter.start_background()
        coordinator.tell = teller(s, hunter.bus)
    tasks.append(asyncio.create_task(coordinator.run_forever(stop), name="explorer-coordinator"))
    logger.info("orion_explorer_started workers=%d db_seconds_per_day=%.0f scouts_shadow=%s graph=%s", s.workers, s.db_seconds_per_day,
                s.scouts_shadow, coordinator.readers.graph_error or "read-only user")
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


@app.get("/exploration/findings", response_model=AgendaFindingsPageV1)
async def exploration_findings(since: AwareDatetime, limit: int = Query(200, ge=1, le=FINDINGS_PAGE_MAX)) -> AgendaFindingsPageV1:
    """What was found after ``since``, oldest first, with what the agenda's rules need to group it. Anything a finding needs that can not be
    read fails the whole answer (503): a list is never left empty for that."""
    c = _ready()
    try:
        # Its own clock: this is not the price of choosing the next look.
        return await findings_page(c.readers.fresh(), since, limit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("findings_unread err=%s", f"{type(exc).__name__}: {str(exc)[:300]}")
        raise HTTPException(503, f"the findings could not be read: {type(exc).__name__}") from exc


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
    out = {"chain": chain.model_dump(mode="json"), "work": [public_work(w.model_dump(mode="json"), HIDDEN_WORK_FIELDS, hide=hide) for w in work],
           "findings": [f.model_dump(mode="json") for f in found], "fields_hidden": list(HIDDEN_WORK_FIELDS) if hide else []}
    if c.s.words_enabled:       # finding_id -> its sentence or why it has none, and each thing with its ref beside its words
        out["finding_words"] = {i: asdict(w) for i, w in (await c.readers.fresh().finding_words(found)).items()}
    return out


# --- investigations Prime asked for (app/investigations.py). Only orion-durable-runs calls these ------------------------------------------


async def _investigation(call: Any) -> Any:
    """``call`` gets the object. 503: switched off or a read failed, so it may be asked again. 404 and 409 are final."""
    if investigations is None:
        raise HTTPException(503, "investigations are switched off (EXPLORER_INVESTIGATIONS_ENABLED)")
    try:
        return await call(investigations)
    except NotThere as exc:
        raise HTTPException(404, str(exc)) from exc
    except Refused as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.warning("investigation_failed err=%s", f"{type(exc).__name__}: {str(exc)[:300]}")
        raise HTTPException(503, f"it could not be read or stored: {type(exc).__name__}") from exc


@app.get("/exploration/evidence", response_model=EvidencePageV1)
async def exploration_evidence(finding_id: list[str] = Query(min_length=1, max_length=FINDINGS_MAX)) -> EvidencePageV1:
    """What these findings say and rest on, in words. No record is opened by this."""
    return await _investigation(lambda i: i.evidence(finding_id))


@app.post("/exploration/investigations", response_model=InvestigationPageV1)
async def investigation_open(ask: InvestigationOpenV1) -> InvestigationPageV1:
    return await _investigation(lambda i: i.open(ask))


@app.get("/exploration/investigations/{work_id}", response_model=InvestigationPageV1)
async def investigation_page(work_id: str) -> InvestigationPageV1:
    return await _investigation(lambda i: i.page(work_id))


@app.post("/exploration/investigations/{work_id}/steps", response_model=InvestigationPageV1)
async def investigation_step(work_id: str, step: InvestigationStepV1) -> InvestigationPageV1:
    return await _investigation(lambda i: i.step(work_id, step))


@app.post("/exploration/investigations/{work_id}/end", response_model=InvestigationPageV1)
async def investigation_end(work_id: str, end: InvestigationEndV1) -> InvestigationPageV1:
    return await _investigation(lambda i: i.end(work_id, end))
