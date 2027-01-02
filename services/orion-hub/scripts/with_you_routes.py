"""With-you ask API: the red pin Juniper answers.

GET  /api/with-you?waiting=1
GET  /api/with-you/for-want/{want_id}
GET  /api/with-you/{ask_id}
POST /api/with-you                         open (live turn)
POST /api/with-you/{ask_id}/reply
POST /api/with-you/{ask_id}/decision
POST /api/with-you/{ask_id}/withdraw       live turn
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from orion.hub import live_turns
from orion.schemas.orion_with_you import WithYouDecision, WithYouSourceKind
from orion.with_you.store import StoreError
from scripts import with_you_loop as loop
from scripts.settings import settings

router = APIRouter()


class OpenBody(BaseModel):
    turn_id: str
    words: str
    why_juniper: str
    source_kind: WithYouSourceKind
    source_ref: str
    want_id: Optional[str] = None


class ReplyBody(BaseModel):
    text: str


class DecisionBody(BaseModel):
    decision: WithYouDecision
    reason: Optional[str] = None


class WithdrawBody(BaseModel):
    turn_id: Optional[str] = None


def _pool(request: Request) -> Any:
    pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="postgres_pool_unavailable")
    return pool


def _enabled() -> bool:
    return bool(getattr(settings, "ORION_WITH_YOU_ENABLED", True))


def _require_live_orion_turn(turn_id: str) -> None:
    if not turn_id:
        raise HTTPException(400, "turn_id required: run from an Orion turn")
    turn = live_turns.lookup(turn_id, max_age_s=live_turns.LONGEST_TURN_S)
    if turn is None:
        why = "this turn was stopped" if live_turns.is_stopped(turn_id) else "this turn is not running on this Hub now"
        raise HTTPException(403, why)


def _store(request: Request):
    from scripts.with_you_store import PostgresStore

    return PostgresStore(_pool(request))


def _err(exc: StoreError) -> HTTPException:
    msg = str(exc)
    if msg == "no_because_needs_a_reason":
        return HTTPException(status_code=422, detail=msg)
    if "switched off" in msg:
        return HTTPException(status_code=409, detail=msg)
    return HTTPException(status_code=409, detail=msg)


@router.get("/api/with-you")
async def list_with_you(request: Request, waiting: int = 0) -> dict:
    store = _store(request)
    try:
        asks = await store.waiting_cards()
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"enabled": _enabled(), "asks": asks}


@router.get("/api/with-you/for-want/{want_id}")
async def for_want(request: Request, want_id: str) -> dict:
    store = _store(request)
    try:
        ask = await store.for_want(want_id)
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"ask": ask, "enabled": _enabled()}


@router.get("/api/with-you/{ask_id}")
async def get_with_you(request: Request, ask_id: str) -> dict:
    store = _store(request)
    try:
        ask = await store.get_card(ask_id)
    except StoreError as exc:
        msg = str(exc)
        if msg.startswith("no with-you ask"):
            raise HTTPException(status_code=404, detail=msg) from exc
        raise HTTPException(status_code=503, detail=msg) from exc
    return {"ask": ask, "enabled": _enabled()}


@router.post("/api/with-you")
async def open_with_you(request: Request, body: OpenBody) -> dict:
    if not _enabled():
        raise HTTPException(status_code=409, detail="with-you is switched off (ORION_WITH_YOU_ENABLED=false). No new ask.")
    _require_live_orion_turn(body.turn_id)
    store = _store(request)
    try:
        ask = await store.open(
            words=body.words, why_juniper=body.why_juniper, source_kind=body.source_kind,
            source_ref=body.source_ref, opened_corr=body.turn_id, enabled=True, want_id=body.want_id,
        )
    except StoreError as exc:
        raise _err(exc) from exc
    await loop.push_ask(ask)
    return {"ok": True, "ask": ask}


@router.post("/api/with-you/{ask_id}/reply")
async def reply_with_you(request: Request, ask_id: str, body: ReplyBody) -> dict:
    store = _store(request)
    try:
        ask = await store.reply(ask_id, body.text)
    except StoreError as exc:
        raise _err(exc) from exc
    await loop.push_ask(ask)
    return {"ok": True, "ask": ask}


@router.post("/api/with-you/{ask_id}/decision")
async def decide_with_you(request: Request, ask_id: str, body: DecisionBody) -> dict:
    reason = (body.reason or "").strip() or None
    if body.decision == "no_because" and not reason:
        raise HTTPException(status_code=422, detail="no_because_needs_a_reason")
    store = _store(request)
    try:
        ask = await store.decide(ask_id, decision=body.decision, reason=reason, enabled=_enabled())
    except StoreError as exc:
        raise _err(exc) from exc
    await loop.push_ask(ask)
    waiting = await store.waiting_cards()
    pinned = next((a for a in waiting if a.get("pin_held")), None)
    if pinned:
        await loop.push_ask(pinned)
    return {"ok": True, "ask": ask}


@router.post("/api/with-you/{ask_id}/withdraw")
async def withdraw_with_you(request: Request, ask_id: str, body: WithdrawBody) -> dict:
    turn_id = str(body.turn_id or request.headers.get("X-Orion-Correlation-Id") or "").strip()
    _require_live_orion_turn(turn_id)
    store = _store(request)
    try:
        ask = await store.withdraw(ask_id, opened_corr=turn_id, enabled=_enabled())
    except StoreError as exc:
        raise _err(exc) from exc
    await loop.push_ask(ask)
    waiting = await store.waiting_cards()
    pinned = next((a for a in waiting if a.get("pin_held")), None)
    if pinned:
        await loop.push_ask(pinned)
    return {"ok": True, "ask": ask}
