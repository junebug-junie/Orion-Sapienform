"""Hub page and API for Orion's wonder sittings.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (sections 8, 9, 12).

- ``GET /wonder``: Juniper's Wondering page (pages, positions with history and disputes, full sittings).
- ``GET /api/wonder``: line state, threads, pages, positions (with computed stage and meetings), sittings.
  Juniper sees everything; Orion's own reads stay closed on positions until test 2 is read
  (``orion_readonly`` grant and ``dig wonder``).
- ``GET /api/wonder/sittings/{sitting_id}``: one sitting in full (turns, pages, stands, meetings).
- ``POST /api/wonder/internal/hand``: per-sitting authenticated hand executor for ``orion.wonder.mcp_server``.
- ``POST /api/wonder/pages/{page_id}/withdraw``: Orion takes back one page (``dig wonder withdraw``).
- ``POST /api/wonder/threads``: ask for a question. Juniper from her page, or a live turn (``dig wonder ask``).
- ``POST /api/wonder/threads/{thread_id}/close``: Orion closes one thread (``dig wonder close``).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from orion.curiosity.wonder import stand_stage_from_history
from orion.curiosity.wonder_sitting import PostgresWonderStore
from orion.hub import live_turns
from orion.schemas.wonder import WonderHandRequestV1
from scripts.docker_caller_guard import is_docker_network_caller
from scripts.wonder_hands_backend import execute_wonder_hand, verify_sitting_token

router = APIRouter(tags=["wonder"])
DENVER = ZoneInfo("America/Denver")
QUESTION_MIN, QUESTION_MAX = 8, 400
_TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "wonder.html"


def _from_docker(request: Request) -> bool:
    return is_docker_network_caller(getattr(getattr(request, "client", None), "host", None))


def _her_page_only(request: Request) -> None:
    """Seal Juniper's Wondering page/API from Docker-network callers (including Orion's container)
    while positions, meetings, and turn words remain closed for test 2."""
    if _from_docker(request):
        raise HTTPException(403, "this route is Juniper's page; in a turn, use dig wonder")


def _require_live_orion_turn(request: Request, turn_id: str) -> live_turns.LiveTurn:
    if not turn_id:
        raise HTTPException(400, "turn_id required: run from an Orion turn")
    turn = live_turns.lookup(turn_id, max_age_s=live_turns.LONGEST_TURN_S)
    if turn is None:
        why = "this turn was stopped" if live_turns.is_stopped(turn_id) else "this turn is not running on this Hub now"
        raise HTTPException(403, why)
    return turn


def _pool(request: Request):
    hub = getattr(request.app.state, "hub", None) or getattr(request.app.state, "curiosity", None)
    pool = getattr(hub, "_pool_provider", lambda: None)() if hub is not None else None
    if pool is None:
        pool = getattr(request.app.state, "memory_pg_pool", None)
    if pool is None:
        raise HTTPException(503, "wonder store is not ready")
    return pool


def _bus_and_source(request: Request):
    # Hub never set app.state.curiosity, so living-it hands saw no bus and stamped a want that never landed.
    hub = getattr(request.app.state, "curiosity", None) or getattr(request.app.state, "hub", None)
    return getattr(hub, "_bus", None), getattr(hub, "_source_ref", None)


def _iso(v: Any) -> Any:
    if isinstance(v, datetime):
        return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).isoformat()
    return v


def _clean_row(row: Any) -> dict[str, Any]:
    return {k: _iso(v) for k, v in dict(row).items()}


@router.get("/wonder", response_class=HTMLResponse)
async def wonder_page(request: Request) -> HTMLResponse:
    _her_page_only(request)
    if not _TEMPLATE.is_file():
        raise HTTPException(404, "wonder template missing")
    version = str(getattr(request.app.state, "ui_asset_version", "1"))
    html = _TEMPLATE.read_text(encoding="utf-8").replace("{{HUB_UI_ASSET_VERSION}}", version)
    return HTMLResponse(html)


@router.get("/api/wonder")
async def wonder_index(request: Request):
    _her_page_only(request)
    pool = _pool(request)
    now = datetime.now(timezone.utc)
    pages = await pool.fetch(
        "SELECT page_id, thread_id, sitting_id, words, created_at, withdrawn_at "
        "FROM wonder_page ORDER BY created_at DESC LIMIT 100"
    )
    threads = await pool.fetch(
        "SELECT thread_id, kind, words, words_by, status, rest_until, from_sitting, opened_at, closed_at "
        "FROM wonder_thread ORDER BY opened_at, thread_id"
    )
    line = await pool.fetchrow("SELECT state, at FROM wonder_line_state WHERE id = 1")
    sittings = await pool.fetch(
        "SELECT sitting_id, kind, thread_id, offered, queued_at, started_at, finished_at, outcome, outcome_reason, "
        "ready, asked_id, made_want_id, made_concern_id, challenge_id, served_model "
        "FROM wonder_sitting ORDER BY queued_at DESC LIMIT 100"
    )
    stands_raw = await pool.fetch(
        "SELECT stand_id, version, thread_id, sitting_id, move, holds, because, so, "
        "would_change_it, why_moved, created_at "
        "FROM wonder_stand ORDER BY thread_id, stand_id, version ASC"
    )
    meetings_raw = await pool.fetch(
        "SELECT m.stand_id, m.version, m.sitting_id, m.choice_id, m.orion_says, m.second_reading, "
        "coalesce(c.occurred_at, s.finished_at) AS choice_at "
        "FROM wonder_meeting m "
        "LEFT JOIN personality_choice c ON c.choice_id::text = m.choice_id "
        "LEFT JOIN wonder_sitting s USING (sitting_id) "
        "ORDER BY coalesce(c.occurred_at, s.finished_at) NULLS LAST, m.choice_id"
    )
    quiet_offered_keys: set[tuple[str, str]] = set()
    for srow in sittings:
        raw_off = srow.get("offered") if isinstance(srow, dict) else srow["offered"] if "offered" in srow else None
        if isinstance(raw_off, str):
            try:
                raw_off = json.loads(raw_off)
            except ValueError:
                raw_off = []
        for item in raw_off or []:
            if isinstance(item, dict) and item.get("tension_kind") == "quiet_due":
                quiet_offered_keys.add((str(item.get("thread_id") or ""), str(item.get("day") or "")))

    meetings_by_stand: dict[str, list[dict[str, Any]]] = {}
    for mr in meetings_raw:
        d = _clean_row(mr)
        d["disputed"] = d.get("orion_says") == "fits" and d.get("second_reading") == "against"
        raw_at = mr.get("choice_at") if isinstance(mr, dict) else mr["choice_at"] if "choice_at" in mr else mr.get("meeting_at")
        if isinstance(raw_at, datetime):
            dt = raw_at if raw_at.tzinfo else raw_at.replace(tzinfo=timezone.utc)
            d["day"] = dt.astimezone(DENVER).date().isoformat()
        else:
            d["day"] = str(d.get("choice_at") or d.get("meeting_at") or "")[:10]
        meetings_by_stand.setdefault(str(d["stand_id"]), []).append(d)

    # Group stand versions into histories and compute stage across the version history.
    by_stand: dict[str, list[dict[str, Any]]] = {}
    for sr in stands_raw:
        by_stand.setdefault(str(sr["stand_id"]), []).append(_clean_row(sr))

    stands_out: list[dict[str, Any]] = []
    for sid, versions in by_stand.items():
        latest = versions[-1]
        anchor = next((v for v in reversed(versions) if v.get("move") in ("first", "change")), versions[0])
        anchor_day = str(anchor.get("created_at") or "")[:10]
        try:
            adt = datetime.fromisoformat(str(anchor.get("created_at") or ""))
            anchor_day = (adt if adt.tzinfo else adt.replace(tzinfo=timezone.utc)).astimezone(DENVER).date().isoformat()
        except ValueError:
            pass
        offered_quiet = (str(latest["thread_id"]), anchor_day) in quiet_offered_keys
        s_meetings = meetings_by_stand.get(sid, [])
        stage = stand_stage_from_history(versions, s_meetings, now=now, offered_quiet=offered_quiet)
        stands_out.append(
            {
                "stand_id": sid,
                "thread_id": latest["thread_id"],
                "stage": stage,
                "current": latest,
                "history": versions,
                "meetings": s_meetings,
                "disputed_count": sum(1 for m in s_meetings if m.get("disputed")),
            }
        )

    return {
        "line": _clean_row(line) if line else {"state": "off", "at": None},
        "threads": [_clean_row(r) for r in threads],
        "pages": [_clean_row(r) for r in pages],
        "stands": stands_out,
        "sittings": [_clean_row(r) for r in sittings],
    }


@router.get("/api/wonder/sittings/{sitting_id}")
async def wonder_sitting(sitting_id: str, request: Request):
    _her_page_only(request)
    pool = _pool(request)
    sitting = await pool.fetchrow("SELECT * FROM wonder_sitting WHERE sitting_id = $1", sitting_id)
    if sitting is None:
        raise HTTPException(404, "no such sitting")
    turns = await pool.fetch(
        "SELECT n, shown, reply, at FROM wonder_turn WHERE sitting_id = $1 ORDER BY n", sitting_id
    )
    pages = await pool.fetch(
        "SELECT page_id, thread_id, words, created_at, withdrawn_at FROM wonder_page WHERE sitting_id = $1",
        sitting_id,
    )
    stands = await pool.fetch(
        "SELECT stand_id, version, thread_id, move, holds, because, so, would_change_it, why_moved, created_at "
        "FROM wonder_stand WHERE sitting_id = $1 ORDER BY version",
        sitting_id,
    )
    meetings = await pool.fetch(
        "SELECT stand_id, version, choice_id, orion_says, second_reading "
        "FROM wonder_meeting WHERE sitting_id = $1 ORDER BY choice_id",
        sitting_id,
    )
    return {
        "sitting": _clean_row(sitting),
        "turns": [_clean_row(t) for t in turns],
        "pages": [_clean_row(p) for p in pages],
        "stands": [_clean_row(s) for s in stands],
        "meetings": [_clean_row(m) for m in meetings],
    }


@router.post("/api/wonder/internal/hand")
async def wonder_internal_hand(body: WonderHandRequestV1, request: Request):
    entry = verify_sitting_token(body.sitting_id, body.token)
    if entry is None:
        raise HTTPException(403, "invalid wonder sitting token")
    if body.hand in ("make_want", "hand_concern") and not entry.get("allow_living_it"):
        raise HTTPException(403, "living_it hands are only open at the end of a closing sitting")
    pool = _pool(request)
    bus, source_ref = _bus_and_source(request)
    res = await execute_wonder_hand(body, pool=pool, bus=bus, source_ref=source_ref)
    return res.model_dump(mode="json")


@router.post("/api/wonder/pages/{page_id}/withdraw")
async def wonder_withdraw_page(page_id: str, request: Request):
    payload = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    turn_id = str(payload.get("turn_id") or request.headers.get("X-Orion-Correlation-Id") or "").strip()
    _require_live_orion_turn(request, turn_id)
    pool = _pool(request)
    updated = await pool.fetchrow(
        "UPDATE wonder_page SET withdrawn_at = coalesce(withdrawn_at, now()) "
        "WHERE page_id = $1 RETURNING page_id, thread_id, withdrawn_at",
        page_id,
    )
    if updated is None:
        raise HTTPException(404, "no such wonder page")
    return {"ok": True, "page": _clean_row(updated)}


@router.post("/api/wonder/threads")
async def wonder_ask_for_question(request: Request):
    """Whose question it is comes from where it was asked, never from what the caller says: her page is Juniper's. A turn is
    Orion's, unless it is a turn of her chat and Orion says she asked for it (``for_juniper``)."""
    if not request.headers.get("content-type", "").startswith("application/json"):
        raise HTTPException(415, "send JSON")  # another site's form can not send this
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise HTTPException(400, "send one JSON object")
    turn_id = str(body.get("turn_id") or "").strip()
    by = "juniper"
    page = urlsplit(request.headers.get("origin") or "").netloc
    if not (turn_id or _from_docker(request) or (page and page in (request.headers.get("host"), request.headers.get("x-forwarded-host")))):
        # Every browser names the page a post comes from, and it has to be this Hub's. This is no login (Hub has none): it keeps
        # another site, or a script on the host, from asking in her name by accident. The sitting says only where it was asked.
        raise HTTPException(403, "a question of Juniper's comes from her page; in a turn, use dig wonder ask")
    if turn_id or _from_docker(request):
        turn = _require_live_orion_turn(request, turn_id)
        by = "orion"
        if body.get("for_juniper"):
            if not (turn.browser_turn_outside_docker or turn.at_the_car):
                raise HTTPException(403, "Juniper is not in this turn, so the question can only be yours")
            by = "juniper"
    words = " ".join(str(body.get("words") or "").split())
    if not QUESTION_MIN <= len(words) <= QUESTION_MAX:
        raise HTTPException(400, f"a question is {QUESTION_MIN} to {QUESTION_MAX} characters")
    kind = str(body.get("kind") or "question")
    if kind not in ("question", "experiment"):
        raise HTTPException(400, "kind is question or experiment")
    what, thread_id = await PostgresWonderStore(_pool(request)).ask_for_question(words, by=by, kind=kind, turn_id=turn_id)
    if what == "closed":
        raise HTTPException(409, f"Orion closed this question ({thread_id}). Only Orion can open it again")
    if what == "enough_this_week":
        raise HTTPException(409, "you already asked for two in the last 7 days")
    return {"ok": True, "added": what == "added", "thread_id": thread_id, "asked_by": by}


@router.post("/api/wonder/threads/{thread_id}/close")
async def wonder_close_thread(thread_id: str, request: Request):
    payload = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    turn_id = str(payload.get("turn_id") or request.headers.get("X-Orion-Correlation-Id") or "").strip()
    _require_live_orion_turn(request, turn_id)
    pool = _pool(request)
    updated = await pool.fetchrow(
        "UPDATE wonder_thread SET status = 'closed', closed_at = coalesce(closed_at, now()) "
        "WHERE thread_id = $1 RETURNING thread_id, status, closed_at",
        thread_id,
    )
    if updated is None:
        raise HTTPException(404, "no such wonder thread")
    return {"ok": True, "thread": _clean_row(updated)}
