"""pr.review_brief: one admitted durable run that writes a review brief without a harness turn.

    write -> finish
    write (refused, or GitHub / the ledger unreadable) -> failed
    A failed write after the pending row was loaded marks that row failed.
    disabled and before_cutoff do not.

Hub already parsed the fence and stored the pending SQL row. This graph loads that row, builds
the write-time body map (dig / now_root stack, not the poll's empty map), judges organs against
the prompt-time map on the row, appends the dig ledger, and marks the row written.

It does not ask the GPU pool. ``POST /runs`` still stores an admission object, because that
endpoint requires one. ``finish`` releases a hold only if one exists.

A second run of the same ``turn_id`` appends nothing (decision 21).
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, TypedDict

from app.body_map_pool import for_brief
from orion.schemas.pr_review_brief_run import PrReviewBriefRunBriefV1

logger = logging.getLogger("orion-durable-runs.pr_review_brief")


@dataclass
class ReviewBriefDeps:
    ledger: Any
    enabled: Callable[[], bool]
    not_before: Callable[[], datetime]
    load_pending: Callable[[str], Awaitable[dict | None]]
    mark_written: Callable[[str, str, dict, str], Awaitable[None]] | None
    mark_failed: Callable[[str, str], Awaitable[None]] | None
    fetch_files: Callable[[int], tuple[list[str], str]]
    map_paths: Callable[[list[str]], list]
    denylist: Callable[[], set[str] | None]


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """Ids and the outcome. Not the brief's words."""
    brief = state.get("brief") or {}
    return {
        "line": "pr_review_brief",
        "pr_number": brief.get("pr_number"),
        "turn_id": brief.get("turn_id"),
        "outcome": state.get("outcome"),
        "brief_id": state.get("brief_id") or None,
        "created": bool(state.get("created")),
    }


def _aware(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _before_cutoff(occurred: Any, cutoff: datetime) -> bool:
    when = _aware(occurred)
    start = _aware(cutoff)
    if when is None or start is None:
        return False
    return when < start


def review_cutoff(configured: Any) -> datetime:
    """The later of the env instant and ``REVIEWS_BEGAN_AT``.

    The writer uses this. The constant is not read on its own. An earlier env
    does not backfill a review from before the constant. A later env wins.
    """
    from app.pr_review_brief_ledger import REVIEWS_BEGAN_AT

    floor = _aware(REVIEWS_BEGAN_AT)
    when = _aware(configured)
    if floor is None:
        return when
    if when is None:
        return floor
    return max(when, floor)


def _prompt_files(stored: Any) -> list[str] | None:
    """The non-empty file list Orion was shown, or None.

    A missing list and an empty list are the same here. Neither means the pull
    request changes nothing. The writer fetches. A fetch that is also empty
    fails the row as ``prompt_files_empty`` and does not store a refusal.
    """
    if isinstance(stored, str):
        try:
            stored = json.loads(stored) if stored.strip() else None
        except ValueError:
            return None
    if not isinstance(stored, list):
        return None
    files = [str(path) for path in stored if str(path or "")]
    return files or None


def review_denylist(root: str) -> set[str]:
    """The personal-terms hashes, or raise with the absolute path.

    ``privacy_denylist`` returns None for a missing file, a bad line, and an empty
    file. Those are the same failure here: the check cannot run. The path is the
    message, so a mount change is not stored as a personal-term hit.
    """
    from pathlib import Path

    from orion.dig.body_map import privacy_denylist
    from orion.privacy.personal_terms import DENYLIST_REL

    path = Path(root) / DENYLIST_REL
    hashes = privacy_denylist(root)
    if hashes is None:
        raise FileNotFoundError(str(path))
    return hashes


def _failed(message: str) -> dict:
    return {"status": "failed", "last_error": message[:500], "outcome": None, "brief_id": None, "created": False}


async def _fail_loaded(deps: ReviewBriefDeps, turn_id: str, message: str) -> dict:
    """Fail the run and mark the pending row. A mark error does not hide the original failure."""
    mark = deps.mark_failed
    if mark is not None:
        try:
            await mark(turn_id, message[:500])
        except Exception as exc:
            logger.warning("review_brief_mark_failed_error turn_id=%s err=%s", turn_id, type(exc).__name__)
    return _failed(message)


def _skipped(outcome: str) -> dict:
    return {"status": "running", "outcome": outcome, "brief_id": None, "created": False, "last_error": None}


async def write_brief(state: dict, deps: ReviewBriefDeps) -> dict:
    """One attempt. Returns a state update. Does not checkpoint the brief's words."""
    if not deps.enabled():
        return _skipped("disabled")
    brief = PrReviewBriefRunBriefV1.model_validate(state["brief"])
    try:
        row = await deps.load_pending(brief.turn_id)
    except Exception as exc:
        return _failed(f"pending_row_unreadable: {type(exc).__name__}: {exc}")
    if not row:
        return _failed("pending_row_missing")
    if int(row.get("pr_number") or 0) != brief.pr_number:
        return await _fail_loaded(deps, brief.turn_id, "pending_pr_mismatch")
    try:
        cutoff = deps.not_before()
    except Exception as exc:
        return await _fail_loaded(deps, brief.turn_id, f"not_before_unreadable: {type(exc).__name__}: {exc}")
    if _before_cutoff(row.get("occurred_at"), cutoff):
        return _skipped("before_cutoff")
    shown = _prompt_files(row.get("prompt_files"))
    if shown is not None:
        # The list Orion was shown. A later push must not drop a path they cited from it.
        files = shown
        logger.info(
            "review_brief_files_from_prompt pr=%s turn_id=%s files=%s",
            brief.pr_number, brief.turn_id, len(files),
        )
    else:
        if isinstance(row.get("prompt_files"), list):
            logger.warning(
                "review_brief_prompt_files_empty pr=%s turn_id=%s",
                brief.pr_number, brief.turn_id,
            )
        try:
            fetched, _head = await asyncio.to_thread(deps.fetch_files, brief.pr_number)
        except Exception as exc:
            return await _fail_loaded(deps, brief.turn_id, f"github_files_failed: {type(exc).__name__}: {exc}")
        files = [str(path) for path in (fetched or []) if str(path or "")]
        if not files:
            # Not claims_refused. An empty list never becomes "Orion's cite was wrong."
            return await _fail_loaded(deps, brief.turn_id, "prompt_files_empty")
    try:
        write_map = await for_brief(deps.map_paths, files)
    except Exception as exc:
        return await _fail_loaded(deps, brief.turn_id, f"body_map_failed: {type(exc).__name__}: {exc}")
    # A shown list keeps the prompt-time atlas flag. A missing list is not an atlas
    # failure, so a fetched list uses the write-time read only.
    atlas_unavailable = bool(getattr(write_map, "atlas_unavailable", False))
    if shown is not None:
        atlas_unavailable = atlas_unavailable or bool(row.get("atlas_unavailable"))
    try:
        denylist = deps.denylist()
    except Exception as exc:
        return await _fail_loaded(deps, brief.turn_id, f"denylist_unreadable: {type(exc).__name__}: {exc}")
    if denylist is None:
        # None is the loader's "could not read," not a personal-term hit.
        return await _fail_loaded(
            deps, brief.turn_id, "denylist_unreadable: the personal-terms list could not be read")
    box: dict[str, Any] = {}

    def mirror(brief_id: str, payload: dict, written_at: str) -> None:
        box["brief_id"] = brief_id
        box["payload"] = payload
        box["written_at"] = written_at

    try:
        brief_id, created = await asyncio.to_thread(
            lambda: deps.ledger.write(
                pr_number=brief.pr_number,
                thread_id=str(row.get("thread_id") or brief.thread_id),
                turn_id=brief.turn_id,
                round_index=int(row["round_index"] if row.get("round_index") is not None else brief.round_index),
                prompt_body_map=row.get("prompt_body_map"),
                files=files,
                mapped_head_sha=str(row.get("mapped_head_sha") or ""),
                denylist=denylist,
                fence=row.get("fence_json"),
                correlation_id=row.get("correlation_id") or state.get("correlation_id"),
                roundup_id=row.get("roundup_id") or brief.roundup_id,
                write_body_map=write_map,
                no_questions=brief.no_questions,
                atlas_unavailable=atlas_unavailable,
                mirror=mirror,
            ))
    except Exception as exc:
        from app.pr_review_brief_ledger import ReviewBriefWriteError

        if isinstance(exc, ReviewBriefWriteError):
            return await _fail_loaded(deps, brief.turn_id, f"review_brief_refused: {exc}")
        return await _fail_loaded(deps, brief.turn_id, f"review_brief_write_failed: {type(exc).__name__}: {exc}")
    if deps.mark_written is not None and box:
        try:
            await deps.mark_written(brief.turn_id, box["brief_id"], box["payload"], box["written_at"])
        except Exception as exc:
            return await _fail_loaded(deps, brief.turn_id, f"review_brief_mirror_failed: {type(exc).__name__}: {exc}")
    outcome = "written" if created else "already_live"
    logger.info("review_brief_%s pr=%s turn_id=%s brief_id=%s", outcome, brief.pr_number, brief.turn_id, brief_id)
    return {
        "status": "running", "outcome": outcome, "brief_id": brief_id, "created": created, "last_error": None,
    }


def runtime_deps(settings: Any, pool: Any) -> ReviewBriefDeps:
    """Live deps: the self-dir ledger, the public GitHub client, dig's mapper, this pool."""
    from app.pr_field_note_poll import GitHubPublic
    from app.pr_review_brief_ledger import ReviewBriefLedger
    from app.pr_review_brief_preview import files_and_head, publish_atlas_env
    from app.pr_review_brief_store import load_pending, mark_failed, mark_written
    from orion.dig.body_map import map_changed_paths

    root = getattr(settings, "review_brief_now_root", "/mnt/scripts/Orion-Sapienform")
    repo = getattr(settings, "field_note_github_repo", "junebug-junie/Orion-Sapienform")

    def fetch(pr_number: int) -> tuple[list[str], str]:
        return files_and_head(GitHubPublic(repo), pr_number)

    def map_one(files: list[str]):
        publish_atlas_env(
            getattr(settings, "falkordb_uri", None),
            getattr(settings, "falkordb_bus_graph", None),
            getattr(settings, "orion_mesh_edge_pg_dsn", None),
        )
        return map_changed_paths(files, root=root)

    return ReviewBriefDeps(
        ledger=ReviewBriefLedger(getattr(settings, "review_brief_ledger_dir", "/mnt/orion-fcc/self")),
        enabled=lambda: bool(getattr(settings, "review_brief_enabled", False)),
        not_before=lambda: review_cutoff(getattr(settings, "review_brief_not_before", None)),
        load_pending=lambda turn_id: load_pending(pool, turn_id),
        mark_written=lambda turn_id, brief_id, payload, written_at: mark_written(
            pool, turn_id, brief_id, payload, written_at),
        mark_failed=lambda turn_id, reason: mark_failed(pool, turn_id, reason),
        fetch_files=fetch,
        map_paths=map_one,
        denylist=lambda: review_denylist(root),
    )


class ReviewBriefState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict[str, Any]
    admission: dict[str, Any]
    status: str
    last_error: str | None
    outcome: str | None
    brief_id: str | None
    created: bool
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None


def build_pr_review_brief_graph(admission: Any, checkpointer: Any, *, deps: ReviewBriefDeps):
    from langgraph.graph import END, START, StateGraph

    async def write(state: ReviewBriefState) -> dict:
        return await write_brief(state, deps)

    async def finish(state: dict) -> dict:
        released = await admission.release(dict(state), "completed")
        return {**released, "status": "completed"}

    async def failed(state: dict) -> dict:
        released = await admission.release(dict(state), "failed")
        return {**released, "status": "failed"}

    def after_write(state: dict) -> str:
        return "failed" if state.get("status") == "failed" else "finish"

    g: StateGraph = StateGraph(ReviewBriefState)
    g.add_node("write", write)
    g.add_node("finish", finish)
    g.add_node("failed", failed)
    g.add_edge(START, "write")
    g.add_conditional_edges("write", after_write)
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)
