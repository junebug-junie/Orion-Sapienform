"""Chores board: open GitHub issues, two saved orders.

GET /api/chores
    The 100 most recently updated open issues, Juniper's order, Orion's order,
    and the order Prime would see (Orion's ranked issues first).

PUT /api/chores/order
    {"actor": "juniper", "issue_numbers": [int, ...]}
    Replaces Juniper's list. Any other actor is refused. Orion's list is only read.

Orders live in Redis at orion:chores:board. A down bus still returns the issues
and says the order was not saved. This route does not start a turn.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.chores.board import (
    BOARD_KEY,
    ISSUE_WINDOW,
    assemble,
    dump_state,
    parse_issues,
    state_from_raw,
    with_order,
)

logger = logging.getLogger("orion-hub.chores")

router = APIRouter(prefix="/api/chores", tags=["chores"])


class OrderBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str
    issue_numbers: list[int] = Field(default_factory=list, max_length=200)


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
    # Five pages: pull requests share this list, and one page of 100 can be mostly those.
    for page in range(1, 6):
        try:
            status, payload = await fetch_issue_page(repo, token, page)
        except Exception as exc:  # noqa: BLE001 — timeout, DNS, reset: a sentence, not a traceback
            logger.warning("chore_issues_unread err=%s", type(exc).__name__)
            if cards:
                break
            return [], "GitHub could not be reached, so the issues could not be read."
        if status != 200 or not isinstance(payload, list):
            logger.warning("chore_issues_unread http=%s page=%s", status, page)
            if cards:
                break
            return [], "GitHub did not return the issues."
        for row in payload:
            if not isinstance(row, dict) or "pull_request" in row:
                continue
            cards.append({"number": row.get("number"), "title": row.get("title"), "url": row.get("html_url"),
                          "labels": row.get("labels"), "updatedAt": row.get("updated_at")})
        if len(cards) >= ISSUE_WINDOW or len(payload) < ISSUE_WINDOW:
            break
    return parse_issues(cards), None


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


async def _load(request: Request) -> tuple[dict[str, list[int]], Optional[str]]:
    redis = _redis(request)
    if redis is None:
        return state_from_raw(None), "The bus is down, so the saved order could not be read."
    try:
        raw = await redis.get(BOARD_KEY)
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_order_unread err=%s", type(exc).__name__)
        return state_from_raw(None), "The saved order could not be read."
    return state_from_raw(raw), None


@router.get("")
async def get_board(request: Request) -> dict[str, Any]:
    issues, issues_error = await _issues(request)
    state, order_error = await _load(request)
    return assemble(issues, juniper_order=state["juniper_order"], orion_order=state["orion_order"],
                    issues_error=issues_error, order_error=order_error)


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
        raw = await redis.get(BOARD_KEY)
        state = with_order(state_from_raw(raw), body.actor, body.issue_numbers)
        await redis.set(BOARD_KEY, dump_state(state))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_order_unwritten err=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="the order was not saved") from exc
    issues, issues_error = await _issues(request)
    return assemble(issues, juniper_order=state["juniper_order"], orion_order=state["orion_order"],
                    issues_error=issues_error, order_error=None)
