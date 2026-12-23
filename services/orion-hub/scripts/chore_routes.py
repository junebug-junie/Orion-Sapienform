"""Chores board: open GitHub issues, two saved orders, and the day's progress.

GET /api/chores
    The 100 most recently updated open issues, Juniper's order, Orion's order,
    and the order Prime would see (Orion's ranked issues first). Card columns
    come from the progress string. A review card whose stored pull request
    has merged moves to Done. A closed pull request that did not merge stays
    in review. If that read fails, or it does not answer within SETTLE_BUDGET_SEC,
    the card stays in review. Prime reads this route every 15 minutes while
    intention take-on is on, and waits up to 8 seconds. The open
    modal reads it once a minute. If both are quiet, a merge stays unwritten.

PUT /api/chores/order
    {"actor": "juniper", "issue_numbers": [int, ...]}
    Replaces Juniper's list. Any other actor is refused. Orion's list is only read.

POST /api/chores/lived
    {"verb": "offered" | "refused", "issue": int, "day": "YYYY-MM-DD",
     "concern_id": str, "seated": bool}
    The last two are optional and come with an offer: Prime's concern id, and whether it
    held a slot (false: it was on Prime's waiting list). They go into the row's payload.
    The concern id is also kept with the day, so Prime can see that a chore it still
    holds after midnight was already offered.
    Prime tells Hub the offer or the refusal happened. Hub writes the temporal
    row first, then the day on the progress string. The page does not call this.

GET /api/chores/letter/status, POST /api/chores/letter/lived
    A fix picked from a written daily letter (scripts/letter_chore_desk.py). It is not a card and is not in
    GET /api/chores. Status is the latest written letter of the last 48 hours and what already happened to it.
    Lived takes {"verb": "offered" | "refused" | "never_ran", "day": "YYYY-MM-DD", "concern_id", "seated",
    "let_go"}. never_ran asks how a run that delivered nothing ended; let_go says Prime ended it.
    422: no such written letter. 503: nothing was stored, send it again.

Juniper's list is the Redis string orion:chores:board:juniper. Orion's list is
orion:chores:board:orion. Progress is orion:chores:board:progress. A save writes
only Juniper's string, so it cannot replace Orion's. A down bus still returns
the issues and says the order was not saved. This route does not start a turn.
A save does not read GitHub again.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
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
    denver_day_of_merge,
    done_cards_outside,
    dump_progress,
    empty_progress,
    mark_done_event,
    mark_rank_event,
    merged_at_of,
    merged_when,
    note_lived,
    note_merged,
    overlay_settled,
    paint,
    progress_from_raw,
    pull_coords,
    remember_faces,
    pull_in_repo,
    reviews_to_check,
    unwritten_done,
    unwritten_taken,
)
from scripts.chore_events import write_chore_event
from scripts.letter_chore_desk import LetterChoreInvalid, LetterChoreUnavailable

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
    concern_id: Optional[str] = Field(default=None, max_length=64)
    seated: Optional[bool] = None


class LetterLivedBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The verify_ verbs are about the live check of a merged fix, and name it with ``ref`` (letter_verify:<day>:pr<n>:a<k>).
    verb: Literal["offered", "refused", "never_ran", "verify_offered", "verify_refused", "verify_ended"]
    day: str = Field(min_length=10, max_length=10)
    ref: Optional[str] = Field(default=None, max_length=80)
    concern_id: Optional[str] = Field(default=None, max_length=64)
    seated: Optional[bool] = None
    let_go: bool = False


def _letter_desk(request: Request) -> Any:
    desk = getattr(request.app.state, "letter_chore_desk", None)
    if desk is None:
        raise HTTPException(status_code=503, detail="the letter chore is not wired in this Hub")
    return desk


@router.get("/letter/status")
async def letter_status(request: Request) -> dict[str, Any]:
    return await _letter_desk(request).status()


@router.post("/letter/lived")
async def letter_lived(body: LetterLivedBody, request: Request) -> dict[str, Any]:
    desk = _letter_desk(request)
    try:
        if body.verb.startswith("verify_"):
            return await desk.verify.lived(body.verb, body.ref or "", seated=body.seated, let_go=body.let_go)
        return await desk.lived(body.verb, body.day, concern_id=body.concern_id, seated=body.seated,
                                let_go=body.let_go)
    except LetterChoreInvalid as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LetterChoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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


async def fetch_pull(owner: str, repo: str, number: int, token: str) -> tuple[int, Any]:
    """One pull request. ``merged_at`` is set only after it merges."""
    import httpx

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.get(
            f"https://api.github.com/repos/{owner}/{repo}/pulls/{int(number)}", headers=headers)
        try:
            body = resp.json()
        except Exception:  # noqa: BLE001 — a non-JSON body is an unread pull request
            body = None
        return resp.status_code, body


async def fetch_one_issue(repo: str, number: int, token: str) -> tuple[int, Any]:
    """One issue, open or closed, so a merged chore can keep its title."""
    import httpx

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "orion-hub"}
    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.get(
            f"https://api.github.com/repos/{repo}/issues/{int(number)}", headers=headers)
        try:
            body = resp.json()
        except Exception:  # noqa: BLE001
            body = None
        return resp.status_code, body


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


def _face_pair(result: Any) -> Optional[tuple[str, str]]:
    if not isinstance(result, dict):
        return None
    title = str(result.get("title") or "").strip()[:300]
    url = str(result.get("url") or result.get("html_url") or "").strip()[:500]
    if url and not url.startswith("https://github.com/"):
        url = ""
    if not title and not url:
        return None
    return title, url


async def _ask_merged_at(request: Request, url: str) -> Optional[str]:
    """A timestamp, ``""`` when GitHub says it is not merged, or None when unread.

    None leaves the card in review. An empty string does too. Only a timestamp moves it.
    """
    reader = getattr(request.app.state, "chore_pull_reader", None)
    if reader is not None:
        try:
            result = reader(url)
            if hasattr(result, "__await__"):
                result = await result
        except Exception as exc:  # noqa: BLE001 — a bad reader is an unread pull request
            logger.warning("chore_pr_unread err=%s", type(exc).__name__)
            return None
        if result is None or result == "":
            return result
        if isinstance(result, str) and merged_when(result) is not None:
            return result.strip()[:40]
        return None
    coords = pull_coords(url)
    if coords is None:
        return None
    token = _token()
    if not token:
        logger.warning("chore_pr_unread reason=no_token")
        return None
    owner, repo, number = coords
    try:
        status, payload = await fetch_pull(owner, repo, number, token)
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_pr_unread err=%s", type(exc).__name__)
        return None
    if status != 200:
        logger.warning("chore_pr_unread http=%s", status)
        return None
    found = merged_at_of(payload)
    return found if found else ""


async def _closed_issue_face(request: Request, number: int) -> Optional[tuple[str, str]]:
    """Title and URL for an issue that has already left the open list. None when unread."""
    reader = getattr(request.app.state, "chore_issue_reader", None)
    if reader is not None:
        try:
            result = reader(number)
            if hasattr(result, "__await__"):
                result = await result
        except Exception as exc:  # noqa: BLE001
            logger.warning("chore_issue_unread err=%s", type(exc).__name__)
            return None
        return _face_pair(result)
    from scripts.session_pr_backfill import _REPO_RE

    repo = _repo()
    if not _REPO_RE.fullmatch(repo or ""):
        return None
    token = _token()
    if not token:
        return None
    try:
        status, payload = await fetch_one_issue(repo, number, token)
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_issue_unread err=%s", type(exc).__name__)
        return None
    if status != 200 or not isinstance(payload, dict):
        logger.warning("chore_issue_unread http=%s", status)
        return None
    return _face_pair(payload)


# Prime's chores read waits 8 seconds (prime_loop.CHORE_HTTP_TIMEOUT_SEC). The issue list
# already uses part of that. This caps only the merge check, so one slow GitHub call
# cannot turn into one 8 second wait per review card.
SETTLE_BUDGET_SEC = 2.0
SAVE_ATTEMPTS = 3


def _settle_budget(request: Request) -> float:
    raw = getattr(request.app.state, "chore_settle_budget_sec", SETTLE_BUDGET_SEC)
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return SETTLE_BUDGET_SEC


async def _within_budget(request: Request, deadline: float, call, *args):
    """The call's result, or None when the read has used its GitHub budget."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        return await asyncio.wait_for(call(request, *args), timeout=remaining)
    except asyncio.TimeoutError:
        logger.warning("chore_settle_budget")
        return None


async def _save_settled(redis: Any, before: dict[str, Any], progress: dict[str, Any]) -> dict[str, Any]:
    """Write this read's card changes onto the latest string.

    A client that can watch the key retries when another write lands after the
    read. A plain client, which is what the route tests use, sets once.
    """
    if getattr(redis, "pipeline", None) is None:
        stored = progress_from_raw(await redis.get(PROGRESS_KEY))
        settled = overlay_settled(stored, before, progress)
        if dump_progress(settled) != dump_progress(stored):
            await redis.set(PROGRESS_KEY, dump_progress(settled))
        return settled
    from redis.exceptions import WatchError

    for _attempt in range(SAVE_ATTEMPTS):
        async with redis.pipeline(transaction=True) as pipe:
            await pipe.watch(PROGRESS_KEY)
            stored = progress_from_raw(await pipe.get(PROGRESS_KEY))
            settled = overlay_settled(stored, before, progress)
            if dump_progress(settled) == dump_progress(stored):
                return settled
            pipe.multi()
            pipe.set(PROGRESS_KEY, dump_progress(settled))
            try:
                await pipe.execute()
                return settled
            except WatchError:
                continue
    logger.warning("chore_done_contended")
    return progress


async def _settle_merged(request: Request, progress: dict[str, Any],
                         issues: list[dict[str, Any]]) -> dict[str, Any]:
    """Move each review card whose pull request has merged, and write the done row once.

    GitHub is asked only until the budget runs out. A card that does not answer
    stays in review and is asked on the next read. Cards already answered in
    this read are still saved.
    """
    before = progress
    progress = remember_faces(progress, issues)
    today = denver_day(_now(request))
    deadline = time.monotonic() + _settle_budget(request)
    budget_spent = False
    repo = getattr(request.app.state, "chore_repo", None)
    if repo is None:
        repo = _repo()
    repo = str(repo or "")
    for item in reviews_to_check(progress):
        if budget_spent:
            break
        if repo and not pull_in_repo(item["url"], repo):
            logger.warning("chore_pr_other_repo issue=%s", item["issue"])
            continue
        merged_at = await _within_budget(request, deadline, _ask_merged_at, item["url"])
        if merged_at is None and deadline - time.monotonic() <= 0:
            budget_spent = True
            break
        if not merged_at:
            continue
        day = denver_day_of_merge(merged_at, fallback=today)
        progress = note_merged(
            progress, item["issue"], day=day, pr_url=item["url"], merged_at=merged_at)
    untitled: list[int] = []
    for key, card in (progress.get("cards") or {}).items():
        if not isinstance(card, dict) or card.get("column") != "done":
            continue
        if str(card.get("title") or "").strip():
            continue
        try:
            number = int(key)
        except (TypeError, ValueError):
            continue
        if number > 0:
            untitled.append(number)
    for number in sorted(untitled):
        if budget_spent:
            break
        face = await _within_budget(request, deadline, _closed_issue_face, number)
        if face is None and deadline - time.monotonic() <= 0:
            budget_spent = True
            break
        if face:
            progress = remember_faces(progress, [{
                "number": number, "title": face[0], "url": face[1]}])
    writer = getattr(request.app.state, "chore_event_writer", None)
    now = _now(request)
    for pending in unwritten_done(progress):
        when = merged_when(str(pending.get("merged_at") or ""), fallback=now) or now
        wrote = write_chore_event(
            issue=pending["issue"], verdict="done", day=pending["day"], occurred_at=when,
            act_id=pending.get("act_id"), pr_url=pending.get("pr_url"), label=pending.get("label"),
            merged_at=pending.get("merged_at"), noticed_at=now, writer=writer)
        if wrote:
            progress = mark_done_event(progress, pending["issue"])
        else:
            logger.warning("chore_done_event_unwritten issue=%s", pending["issue"])
    redis = _redis(request)
    if redis is None or dump_progress(before) == dump_progress(progress):
        return progress
    try:
        return await _save_settled(redis, before, progress)
    except Exception as exc:  # noqa: BLE001 — the next read tries the row again
        logger.warning("chore_done_unwritten err=%s", type(exc).__name__)
        return progress


@router.get("")
async def get_board(request: Request) -> dict[str, Any]:
    issues, issues_error = await _issues(request)
    state, order_error = await _load(request)
    state["progress"] = await _retry_taken_row(request, state["progress"])
    state["progress"] = await _settle_merged(request, state["progress"], issues)
    body = assemble(issues, juniper_order=state["juniper_order"], orion_order=state["orion_order"],
                    issues_error=issues_error, order_error=order_error)
    painted = paint(body, state["progress"], today=denver_day(_now(request)))
    extras = done_cards_outside(issues, state["progress"], repo=_repo())
    if extras:
        painted["cards"] = list(painted["cards"]) + extras
    return painted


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
        issue=body.issue, verdict=body.verb, day=body.day, occurred_at=now,
        concern_id=body.concern_id if body.verb == "offered" else None,
        seated=body.seated if body.verb == "offered" else None,
        writer=writer)
    if not wrote:
        return {"stored": False}
    try:
        await redis.set(PROGRESS_KEY, dump_progress(note_lived(
            progress, body.verb, body.issue, body.day, concern_id=body.concern_id)))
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
