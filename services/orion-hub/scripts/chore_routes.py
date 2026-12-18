"""Chores board: open GitHub issues, two saved orders, and the day's progress.

GET /api/chores
    The 100 most recently updated open issues, Juniper's order, Orion's order,
    and the order Prime would see (Orion's ranked issues first). Card columns
    come from the progress string.

PUT /api/chores/order
    {"actor": "juniper", "issue_numbers": [int, ...]}
    Replaces Juniper's list. Any other actor is refused. Orion's list is only read.

POST /api/chores/lived
    {"verb": "offered" | "refused", "issue": int, "day": "YYYY-MM-DD"}
    Prime tells Hub the offer or the refusal happened. Hub writes the temporal
    row first, then the day on the progress string. The page does not call this.

Juniper's list is the Redis string orion:chores:board:juniper. Orion's list is
orion:chores:board:orion. Progress is orion:chores:board:progress. A save writes
only Juniper's string, so it cannot replace Orion's. A down bus still returns
the issues and says the order was not saved. This route does not start a turn.
A save does not read GitHub again.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.chores.board import (
    ISSUE_WINDOW,
    JUNIPER_KEY,
    ORION_KEY,
    PROGRESS_KEY,
    assemble,
    dump_order,
    merge_juniper_save,
    order_from_raw,
    parse_issues,
)
from orion.chores.turn import (
    denver_day,
    dump_progress,
    empty_progress,
    mark_rank_event,
    note_lived,
    paint,
    progress_from_raw,
    unwritten_taken,
)
from scripts.chore_events import write_chore_event

# A later page failed after some issues were already in hand. The first page's
# failure keeps the full-error sentences below.
PARTIAL_LIST = "GitHub stopped answering, so this is only part of the list."

logger = logging.getLogger("orion-hub.chores")

router = APIRouter(prefix="/api/chores", tags=["chores"])


class OrderBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str
    issue_numbers: list[int] = Field(default_factory=list, max_length=200)


class LivedBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verb: Literal["offered", "refused"]
    issue: int = Field(gt=0)
    day: str


def _token() -> str:
    return (os.environ.get("ORION_GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


async def fetch_issue_page(repo: str, token: str, page: int = 1) -> tuple[int, Any]:
    """One page of open issues from the GitHub API. Same token as the pull-request reader.

    GitHub mixes pull requests into this list, so the caller may ask for the next page.
    """
    import httpx

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"https://api.github.com/repos/{repo}/issues", headers=headers,
            params={"state": "open", "per_page": ISSUE_WINDOW, "sort": "updated",
                    "direction": "desc", "page": page},
        )
        return resp.status_code, resp.json()


async def list_open_issues(repo: str) -> tuple[list[dict[str, Any]], Optional[str]]:
    """(cards, error sentence). Pull requests are not chores. The sentence is for Juniper."""
    from scripts.session_pr_backfill import _REPO_RE

    if not _REPO_RE.fullmatch(repo or ""):
        return [], "The GitHub repo is not set, so there are no issues on the board."
    token = _token()
    if not token:
        return [], "GitHub is not signed in, so the issues could not be read."
    cards: list[dict[str, Any]] = []
    stopped = False
    # Five pages: pull requests share this list, and one page of 100 can be mostly those.
    for page in range(1, 6):
        try:
            status, payload = await fetch_issue_page(repo, token, page)
        except Exception as exc:  # noqa: BLE001 — timeout, DNS, reset: a sentence, not a traceback
            logger.warning("chore_issues_unread err=%s", type(exc).__name__)
            if cards:
                stopped = True
                break
            return [], "GitHub could not be reached, so the issues could not be read."
        if status != 200 or not isinstance(payload, list):
            logger.warning("chore_issues_unread http=%s page=%s", status, page)
            if cards:
                stopped = True
                break
            return [], "GitHub did not return the issues."
        for row in payload:
            if not isinstance(row, dict) or "pull_request" in row:
                continue
            cards.append({"number": row.get("number"), "title": row.get("title"), "url": row.get("html_url"),
                          "labels": row.get("labels"), "updatedAt": row.get("updated_at")})
        if len(cards) >= ISSUE_WINDOW or len(payload) < ISSUE_WINDOW:
            break
    note = PARTIAL_LIST if stopped else None
    return parse_issues(cards), note


def _repo() -> str:
    from scripts.settings import settings

    return str(getattr(settings, "HUB_SESSION_ROUNDUP_GITHUB_REPO", "") or "")


def _redis(request: Request) -> Any:
    """The test double on app.state, or the live bus. None when the bus is down."""
    if hasattr(request.app.state, "chore_redis"):
        return request.app.state.chore_redis
    from scripts import main

    bus = getattr(main, "bus", None)
    if bus is None or not getattr(bus, "enabled", False):
        return None
    try:
        return bus.redis
    except Exception as exc:  # noqa: BLE001 — a down bus is an empty order, not a crash
        logger.warning("chore_bus_unread err=%s", type(exc).__name__)
        return None


async def _issues(request: Request) -> tuple[list[dict[str, Any]], Optional[str]]:
    lister = getattr(request.app.state, "chore_lister", None)
    if lister is None:
        return await list_open_issues(_repo())
    result = lister()
    if hasattr(result, "__await__"):
        return await result
    return result


def _now(request: Request) -> datetime:
    clock = getattr(request.app.state, "chore_clock", None)
    if clock is None:
        return datetime.now(timezone.utc)
    return clock()


def _empty_state() -> dict[str, Any]:
    return {"juniper_order": [], "orion_order": [], "progress": empty_progress()}


async def _load(request: Request) -> tuple[dict[str, Any], Optional[str]]:
    redis = _redis(request)
    if redis is None:
        return _empty_state(), "The bus is down, so the saved order could not be read."
    try:
        juniper_raw = await redis.get(JUNIPER_KEY)
        orion_raw = await redis.get(ORION_KEY)
        progress_raw = await redis.get(PROGRESS_KEY)
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_order_unread err=%s", type(exc).__name__)
        return _empty_state(), "The saved order could not be read."
    return {
        "juniper_order": order_from_raw(juniper_raw),
        "orion_order": order_from_raw(orion_raw),
        "progress": progress_from_raw(progress_raw),
    }, None


def _already_lived(progress: dict[str, Any], verb: str, issue: int, day: str) -> bool:
    if verb == "offered":
        return progress.get("offered_day") == day and progress.get("offered_issue") == issue
    return progress.get("refused_day") == day and progress.get("refused_issue") == issue


async def _retry_taken_row(request: Request, progress: dict[str, Any]) -> dict[str, Any]:
    """Write a taken row that the order saved without its event. A miss leaves the board readable."""
    pending = unwritten_taken(progress)
    if pending is None:
        return progress
    redis = _redis(request)
    if redis is None:
        return progress
    writer = getattr(request.app.state, "chore_event_writer", None)
    wrote = write_chore_event(
        issue=pending["issue"], verdict="taken", day=pending["day"], occurred_at=_now(request),
        act_id=pending["act_id"], writer=writer)
    if not wrote:
        return progress
    progress = mark_rank_event(progress, pending["issue"], pending["act_id"])
    try:
        await redis.set(PROGRESS_KEY, dump_progress(progress))
    except Exception as exc:  # noqa: BLE001 — the next read tries the insert again
        logger.warning("chore_taken_event_unwritten err=%s", type(exc).__name__)
    return progress


@router.get("")
async def get_board(request: Request) -> dict[str, Any]:
    issues, issues_error = await _issues(request)
    state, order_error = await _load(request)
    state["progress"] = await _retry_taken_row(request, state["progress"])
    body = assemble(issues, juniper_order=state["juniper_order"], orion_order=state["orion_order"],
                    issues_error=issues_error, order_error=order_error)
    return paint(body, state["progress"], today=denver_day(_now(request)))


@router.post("/lived")
async def post_lived(body: LivedBody, request: Request) -> dict[str, Any]:
    """Prime's offer or refusal. The page does not call this. The event lands before the day does."""
    now = _now(request)
    today = denver_day(now)
    if body.day != today:
        raise HTTPException(status_code=422, detail="the day is not today in Denver")
    redis = _redis(request)
    if redis is None:
        raise HTTPException(status_code=503, detail="the bus is down, so the day was not stored")
    try:
        progress = progress_from_raw(await redis.get(PROGRESS_KEY))
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_progress_unread err=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="the saved day could not be read") from exc
    if _already_lived(progress, body.verb, body.issue, body.day):
        return {"stored": True, "idempotent": True}
    writer = getattr(request.app.state, "chore_event_writer", None)
    wrote = write_chore_event(
        issue=body.issue, verdict=body.verb, day=body.day, occurred_at=now, writer=writer)
    if not wrote:
        return {"stored": False}
    try:
        await redis.set(PROGRESS_KEY, dump_progress(note_lived(progress, body.verb, body.issue, body.day)))
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_progress_unwritten err=%s", type(exc).__name__)
        return {"stored": False}
    return {"stored": True}


@router.put("/order")
async def put_order(body: OrderBody, request: Request) -> dict[str, Any]:
    # Orion's order is read if it is already stored. This route does not write it:
    # a caller here is Juniper's page, and the page must not speak as Orion.
    if body.actor != "juniper":
        raise HTTPException(status_code=422, detail="only juniper can save an order from this route")
    redis = _redis(request)
    if redis is None:
        raise HTTPException(status_code=503, detail="the bus is down, so the order was not saved")
    try:
        existing = order_from_raw(await redis.get(JUNIPER_KEY))
        stored = dump_order(merge_juniper_save(existing, body.issue_numbers))
        await redis.set(JUNIPER_KEY, stored)
        orion_raw = await redis.get(ORION_KEY)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_order_unwritten err=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="the order was not saved") from exc
    return {"saved": True, "juniper_order": order_from_raw(stored), "orion_order": order_from_raw(orion_raw)}
