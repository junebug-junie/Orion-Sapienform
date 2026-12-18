"""Consult API: Juniper's answer to a brief, and the conversation behind it.

``GET  /api/consults``                  briefs waiting for her answer (``?all=1`` for every consult;
                                        ``?recent_hours=48`` for every consult touched in 48 h plus
                                        every brief still waiting: Hub chat's page-load view)
``GET  /api/consults/{id}``             one consult with every turn (the "Show the conversation" view)
``POST /api/consults/{id}/decision``    {"decision": "yes"|"no"|"no_because", "reason": "..."}
``POST /api/consults/{id}/discussion``  {"note": "..."}: she wants to discuss it first; the brief stays open
``POST /api/consults/{id}/ticket``      try again to file a ticket that failed
``GET  /api/debug/consult``             the loop's last tick and the meter it reads
``GET  /api/debug/consult/ticket-preview``  what each brief's ticket would leave out, counts only, nothing posted

Design: docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md.
"""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from orion.schemas.consult import ConsultDecision

from scripts import consult_loop as store
from scripts import consult_tickets as tickets

router = APIRouter()


class DecisionBody(BaseModel):
    decision: ConsultDecision
    reason: Optional[str] = None


class DiscussionBody(BaseModel):
    note: Optional[str] = None


def _file_soon(pool: Any, consult_id: str) -> bool:
    """Start filing the ticket the saved answer asks for. The reply does not wait for GitHub: the page
    asks for the consult again until ``ticket_state`` is settled. False when Hub has no filer yet (it is
    still starting): the row stays ``waiting`` and is filed when the loop starts."""
    from scripts import main as hub_main

    loop = getattr(hub_main, "consult_loop", None)
    if loop is None:
        return False
    loop.file_ticket_soon(pool, consult_id)
    return True


def _pool(request: Request) -> Any:
    pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="postgres_pool_unavailable")
    return pool


def _public(row: dict) -> dict:
    out = {k: v for k, v in row.items() if k not in ("brief_json",)}
    for key, value in list(out.items()):
        if hasattr(value, "isoformat"):
            out[key] = value.isoformat()
    return out


@router.get("/api/consults")
async def list_consults(request: Request, all: int = 0, limit: int = 20, recent_hours: float = 0) -> dict:
    rows = await store.recent(_pool(request), undecided_only=not all, limit=max(1, min(limit, 100)),
                              recent_hours=max(0.0, min(recent_hours, 24 * 30)) or None)
    return {"consults": [_public(r) for r in rows]}


@router.get("/api/consults/{consult_id}")
async def get_consult(request: Request, consult_id: str) -> dict:
    pool = _pool(request)
    row = await store.get(pool, consult_id)
    if row is None:
        raise HTTPException(status_code=404, detail="consult_not_found")
    turns = [_public(t) for t in await store.turns(pool, consult_id)]
    return {"consult": _public(row), "turns": turns}


@router.post("/api/consults/{consult_id}/decision")
async def decide_consult(request: Request, consult_id: str, body: DecisionBody) -> dict:
    reason = (body.reason or "").strip() or None
    if body.decision == "no_because" and not reason:
        raise HTTPException(status_code=422, detail="no_because_needs_a_reason")
    pool = _pool(request)
    row = await store.decide(pool, consult_id, decision=body.decision, reason=reason)
    if row is None:
        raise HTTPException(status_code=409, detail="no_undecided_brief")
    _file_soon(pool, consult_id)
    return {"consult": _public(row)}


@router.post("/api/consults/{consult_id}/discussion")
async def discuss_consult(request: Request, consult_id: str, body: DiscussionBody) -> dict:
    pool = _pool(request)
    row = await store.discuss(pool, consult_id, note=(body.note or "").strip()[:4000] or None)
    if row is None:
        raise HTTPException(status_code=409, detail="no_undecided_brief_or_already_asked")
    _file_soon(pool, consult_id)
    return {"consult": _public(row)}


@router.post("/api/consults/{consult_id}/ticket")
async def retry_ticket(request: Request, consult_id: str) -> dict:
    pool = _pool(request)
    row = await tickets.ask_again(pool, consult_id)
    if row is None:
        raise HTTPException(status_code=409, detail="no_ticket_asked_for")
    if row.get("ticket_state") == "failed":
        raise HTTPException(status_code=409, detail="tried_less_than_10_minutes_ago")
    if not _file_soon(pool, consult_id):
        raise HTTPException(status_code=503, detail="ticket_filer_not_started")
    return {"consult": _public(row)}


@router.get("/api/debug/consult/ticket-preview")
async def consult_ticket_preview(request: Request) -> dict:
    """The tickets the briefs on record would give, with the live privacy checks: counts only, nothing
    posted (``consult_tickets.ConsultTicketFiler.preview``)."""
    from scripts import main as hub_main

    filer = getattr(getattr(hub_main, "consult_loop", None), "ticket_filer", None)
    if filer is None:
        raise HTTPException(status_code=503, detail="no_ticket_filer")
    try:
        return await filer.preview(_pool(request))
    except tickets.TicketError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/api/debug/consult")
async def consult_debug() -> dict:
    from scripts import main as hub_main

    loop = getattr(hub_main, "consult_loop", None)
    return loop.status() if loop is not None else {"enabled": False, "reason": "not_started"}
