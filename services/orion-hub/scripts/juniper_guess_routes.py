"""Questions between us: the closer guess, the page of past questions, and taking one back
(docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md). Page: templates/between_us.html,
static/js/between-us.js. The words and the rules are in scripts/juniper_guess.py.

GET  /questions-between-us
GET  /api/asks/between-us         ?offset=0, newest first, 100 at a time; "more" says there are older ones
POST /api/asks/{ask_id}/closer    {"pick": "left|right|both|neither|skip"}   once
POST /api/asks/{ask_id}/correct   {"words": "..."}
POST /api/asks/{ask_id}/forget    Hub's own page only
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from scripts import ask_routes, juniper_guess

router = APIRouter(tags=["asks"])

CSRF_HEADER_VALUE = "orion-hub"  # same value as rest mode: only Hub's own page sends it
_REFUSALS = {"not_found": (404, "ask_not_found"), "not_answered": (409, "ask_not_answered"), "taken_back": (409, "ask_taken_back")}


class CloserBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pick: Literal["left", "right", "both", "neither", "skip"]


class CorrectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    words: str = Field(max_length=juniper_guess.MAX_CORRECTION_CHARS)


def _only_her_page(request: Request, x_requested_with: Optional[str]) -> None:
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(status_code=403, detail="only_from_the_hub_page")


def _graph() -> Any:
    """Orion's own graph, read-only, for the check of what she could have read. None when Hub has none."""
    from scripts.curiosity_routes import _build_reader

    return _build_reader()


def _answer(outcome: str) -> dict[str, Any]:
    if outcome == "ok_unmarked":
        return {"ok": True, "marks_kept": False}
    if outcome != "ok":
        status, detail = _REFUSALS[outcome]
        raise HTTPException(status_code=status, detail=detail)
    return {"ok": True}


@router.get("/questions-between-us")
async def between_us_page() -> HTMLResponse:
    from .main import TEMPLATES_DIR, build_hub_ui_asset_version

    template = (TEMPLATES_DIR / "between_us.html").read_text(encoding="utf-8")
    return HTMLResponse(template.replace("{{HUB_UI_ASSET_VERSION}}", build_hub_ui_asset_version()),
                        headers={"Cache-Control": "no-store"})


@router.get("/api/asks/between-us")
async def between_us(request: Request, offset: int = Query(default=0, ge=0, le=1_000_000)) -> JSONResponse:
    try:
        page = await juniper_guess.between_us(ask_routes._pool(request), offset=offset)
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    return JSONResponse({"ok": True, **page}, headers={"Cache-Control": "no-store"})  # a forgotten one must not stay in a browser


@router.post("/api/asks/{ask_id}/closer")
async def closer(request: Request, ask_id: str, body: CloserBody) -> dict[str, Any]:
    if not juniper_guess.enabled():
        raise HTTPException(status_code=404, detail="juniper_guess_off")
    try:
        told = await juniper_guess.pick_closer(ask_routes._pool(request), ask_id, body.pick, reader=_graph())
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    if told is None:
        raise HTTPException(status_code=409, detail="nothing_to_tap")
    return {"ok": True, **told}


@router.post("/api/asks/{ask_id}/correct")
async def correct(request: Request, ask_id: str, body: CorrectBody) -> dict[str, Any]:
    words = body.words.replace("\x00", "").strip()
    if not words:
        raise HTTPException(status_code=422, detail="correction_empty")
    try:
        outcome = await juniper_guess.correct(ask_routes._pool(request), ask_id, words)
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    return _answer(outcome)


@router.post("/api/asks/{ask_id}/forget")
async def forget(request: Request, ask_id: str, x_requested_with: Optional[str] = Header(default=None)) -> dict[str, Any]:
    _only_her_page(request, x_requested_with)
    try:
        outcome = await juniper_guess.forget(ask_routes._pool(request), ask_id)
    except HTTPException:
        raise
    except Exception as exc:
        ask_routes._raise_store_http(exc)
    return _answer(outcome)
