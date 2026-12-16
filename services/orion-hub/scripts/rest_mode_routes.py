"""Rest mode switch (Operator Tools, docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md).

- ``GET /api/rest-mode/state``: each host's status, the last changes, and the message Orion is owed (``note``).
- ``POST /api/rest-mode/mark``: mark a host as resting, or as waking. The Hub does not write the record: it asks cortex
  for ``skills.mesh.rest.v1``, so the act has a trace.
- ``POST /api/rest-mode/note``: claim that message. The page that gets it sends it through unified chat, then reports
  ``sent``. One claim per note, so two open tabs cannot both send it. A claim with no report lapses after 2 minutes.

It powers nothing off or on, and the reply says so (``power_control: false``).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.rest_mode.act import SKILL
from orion.rest_mode.notes import SOURCE, RestNote, notes_due, pool_text
from orion.rest_mode.state import RESTABLE_HOSTS, resting_hosts
from orion.rest_mode.store import RestReader, parse
from orion.schemas.cortex.contracts import CortexChatRequest
from orion.schemas.rest_mode import REST_MODE_REDIS_KEY, RestableHost, RestModeStateV1

from .body_move_routes import skill_result_from
from .docker_caller_guard import is_docker_network_caller

logger = logging.getLogger("orion-hub.rest_mode")

router = APIRouter(prefix="/api/rest-mode", tags=["rest-mode"])

CSRF_HEADER_VALUE = "orion-hub"  # same guard as /api/gpu-pool/control: only Hub's own page can send it
RPC_TIMEOUT_SEC = 25.0  # the verb's own limit is 15 s
NOTE_KEY = "orion:hub:rest_note:"
NOTE_CLAIM_SEC = 120  # a claim whose page never reports back lapses, and the note is offered again
NOTE_SENT_SEC = 30 * 86400
SENT = "sent"
POOL_SQL = """
SELECT event, work_class, count(DISTINCT lease_id) AS n FROM gpu_pool_events
WHERE (event = 'granted' OR (event = 'unavailable' AND reason = 'shed:host_resting'))
  AND generated_at BETWEEN :began AND :ended
GROUP BY event, work_class
"""

_rest = RestReader()


async def hosts_at_rest() -> frozenset[str]:
    """Hosts whose silence is planned, for Hub's other panels. Empty when the record cannot be read."""
    return await _rest.refresh(_redis)


class MarkBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: RestableHost
    action: Literal["rest", "wake"]


def _redis() -> Any:
    from . import main

    bus = getattr(main, "rpc_bus", None) or getattr(main, "bus", None)
    if bus is None or not getattr(bus, "enabled", False):
        raise HTTPException(503, "bus_unavailable")
    return bus.redis


def _cortex_client() -> Any:
    from . import main

    return getattr(main, "cortex_client", None)


def _view(state: RestModeStateV1) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    excused = resting_hosts(state, now)
    hosts = []
    for name in RESTABLE_HOSTS:
        entry = state.hosts.get(name)
        hosts.append({
            "host": name, "status": entry.status if entry else "awake", "alarms_held": name in excused,
            "since": entry.since.isoformat() if entry else None, "by": entry.by if entry else None,
            "reason": entry.reason if entry else "", "heartbeats_stopped": bool(entry and entry.quiet_at),
        })
    changes = [t.model_dump(mode="json") for t in reversed(state.transitions[-10:])]
    return {"hosts": hosts, "changes": changes, "power_control": False}


@router.get("/state")
async def rest_mode_state() -> dict[str, Any]:
    try:
        redis = _redis()
        state = parse(await redis.get(REST_MODE_REDIS_KEY))
        note = await _note_owed(state, redis)
        return {**_view(state), "note": {"id": note.id, "host": note.host} if note else None}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"rest_mode_unreadable:{type(exc).__name__}") from exc


def _only_her_page(request: Request, x_requested_with: str | None) -> None:
    # Orion's turn sandbox can reach this Hub and can set any header. What these routes do is done as Juniper.
    if is_docker_network_caller(getattr(request.client, "host", None)):
        raise HTTPException(403, "rest_mode_answers_only_the_hub_page")
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "rest_mode_requires_hub_page")


def build_mark_request(body: MarkBody, *, corr: str) -> CortexChatRequest:
    return CortexChatRequest(
        prompt=f"{body.action} {body.host}", mode="brain", route_intent="none", verb=SKILL,
        recall={"enabled": False, "required": False}, trace_id=corr,
        metadata={"skill_args": {"host": body.host, "action": body.action}, "utterance_origin": "juniper"},
    )


@router.post("/mark")
async def rest_mode_mark(body: MarkBody, request: Request,
                         x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    _only_her_page(request, x_requested_with)
    client = _cortex_client()
    if client is None:
        raise HTTPException(503, "Nothing changed: the Hub cannot reach cortex.")
    corr = str(uuid.uuid4())  # the bus types correlation_id as a UUID
    try:
        resp = await client.chat(build_mark_request(body, corr=corr), correlation_id=corr, rpc_timeout_sec=RPC_TIMEOUT_SEC)
        skill, _ = skill_result_from(getattr(resp, "cortex_result", None), SKILL)
    except Exception as exc:  # noqa: BLE001 - whether the record was written is unknown, so say that and not "failed"
        logger.warning("rest_mode_mark_unknown corr=%s host=%s action=%s error=%s", corr, body.host, body.action,
                       type(exc).__name__)
        raise HTTPException(504, f"No answer from cortex ({type(exc).__name__}). Check the list: {body.host} may or "
                                 f"may not have changed.") from exc
    logger.info("rest_mode_mark corr=%s host=%s action=%s status=%s", corr, body.host, body.action,
                (skill or {}).get("status"))
    if skill is None:
        raise HTTPException(504, f"Cortex answered without a result. Check the list: {body.host} may or may not have "
                                 f"changed.")
    if skill.get("status") == "failed":
        raise HTTPException(504, f"Check the list. {skill.get('summary')}")
    if skill.get("status") not in ("marked", "unchanged"):
        raise HTTPException(409, f"Nothing changed: {skill.get('summary') or skill.get('reason')}")
    return await rest_mode_state()


async def _note_owed(state: RestModeStateV1, redis: Any) -> RestNote | None:
    for note in notes_due(state, datetime.now(timezone.utc)):
        if await redis.exists(NOTE_KEY + note.id):
            continue
        if note.after and _text(await redis.get(NOTE_KEY + note.after)) != SENT:
            continue
        return note
    return None


def _text(raw: Any) -> str:
    return raw.decode() if isinstance(raw, bytes) else str(raw or "")


def _read_pool(began: datetime, ended: datetime) -> dict[str, dict[str, int]]:
    from sqlalchemy import text

    from .pg_engine import get_engine

    with get_engine().connect() as conn:
        conn.execute(text("SET LOCAL statement_timeout = '5s'"))
        out: dict[str, dict[str, int]] = {}
        for r in conn.execute(text(POOL_SQL), {"began": began, "ended": ended}):
            out.setdefault(str(r.event), {})[str(r.work_class)] = int(r.n)
        return out


async def _pool_work(began: datetime, ended: datetime) -> dict[str, dict[str, int]] | None:
    """Model requests that ran and that were refused while a host was off, by kind. None when the pool's events cannot be read."""
    try:
        return await asyncio.to_thread(_read_pool, began, ended)
    except Exception:  # noqa: BLE001 - the note goes out and says the count is missing
        logger.warning("rest_mode_pool_work_unreadable", exc_info=True)
        return None


class NoteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=120)
    sent: bool = False  # false: claim it. true: the page sent it


@router.post("/note")
async def rest_mode_claim_note(body: NoteBody, request: Request,
                               x_requested_with: str | None = Header(default=None)) -> dict[str, Any]:
    _only_her_page(request, x_requested_with)
    try:
        redis = _redis()
        if body.sent:
            # xx: only a claimed note can be reported, so nothing else can write under this prefix.
            kept = bool(await redis.set(NOTE_KEY + body.id, SENT, xx=True, ex=NOTE_SENT_SEC))
            logger.info("rest_mode_note_sent id=%s kept=%s", body.id, kept)
            return {"id": body.id, "sent": kept}
        note = await _note_owed(parse(await redis.get(REST_MODE_REDIS_KEY)), redis)
        if note is None or note.id != body.id or not await redis.set(NOTE_KEY + note.id, "claimed", nx=True, ex=NOTE_CLAIM_SEC):
            raise HTTPException(409, "rest_note_not_owed")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"rest_note_unreadable:{type(exc).__name__}") from exc
    logger.info("rest_mode_note_claimed id=%s", note.id)
    text = note.text if note.rested is None else f"{note.text} {pool_text(await _pool_work(*note.rested))}"
    return {"id": note.id, "text": text, "source": SOURCE}
