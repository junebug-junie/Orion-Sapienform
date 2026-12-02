"""Orion's memory pages in the Hub (issue #3588): every version, its diffs, cites and guard flags.

Spec: docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md, "Corrections,
not approval". Juniper reads each version of page:juniper, page:origin, page:lately and page:anchor,
with a sentence diff to the previous version and to the fixed anchor, and the flattening guard's
flags (memory_page_fold_guard, issue #3553) beside the diff.

- ``GET  /api/memory-pages``: the pages, with version counts, the newest version and its flags.
- ``GET  /api/memory-pages/{slug}``: every version of one page (``orion/memory/pages/page_view.py``).
- ``POST /api/memory-pages/{slug}/versions/{version}/review``: Juniper read this version and did not
  veto it. The newest review is the guard's fixed anchor from the next fold on. Only a version the
  nightly fold wrote can be reviewed (400 ``not_an_anchor_candidate`` otherwise).

Pages are never edited here. Same asyncpg pool as the People card (``app.state.memory_pg_pool``).
The guard and review tables are optional reads: before their migration
(``manual_migration_memory_page_guard_v1.sql``) the view still shows every version, without flags.
Text from the database is rendered by static/js/memory-pages.js with textContent only.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from orion.memory.pages.fold import PRODUCED_BY
from orion.memory.pages.page_view import MAX_VERSIONS, PAGE_SLUGS, REVIEWABLE, page_view

from scripts import ask_routes

logger = logging.getLogger("orion-hub.memory-pages")

router = APIRouter(prefix="/api/memory-pages", tags=["memory-pages"])

_SUMMARY_SQL = """
SELECT concept_id, count(*) AS versions, max(version) AS latest_version, max(created_at) AS latest_at
FROM self_concept_history WHERE concept_id = ANY($1::text[]) GROUP BY concept_id
"""
_VERSIONS_SQL = """
SELECT version, content, created_at, produced_by FROM self_concept_history
WHERE concept_id = $1 ORDER BY version DESC LIMIT $2
"""
# The anchor candidates, fetched for their text even when older than the listed window: the newest
# reviewed version, and the first version the fold wrote (guard_sql.HISTORY_SQL's first row).
_ANCHOR_SQL = """
SELECT version, content, created_at, produced_by FROM self_concept_history
WHERE concept_id = $1 AND (version = ANY($2::int[]) OR version = (
    SELECT min(version) FROM self_concept_history WHERE concept_id = $1 AND produced_by = $3))
"""
_FOLD_VERSIONS_SQL = "SELECT version FROM self_concept_history WHERE concept_id = $1 AND produced_by = $2"
_GUARD_SQL = """
SELECT version, flags, detail, fixed_anchor_version, fixed_anchor_kind FROM memory_page_fold_guard
WHERE concept_id = $1
"""
_LATEST_FLAGS_SQL = """
SELECT DISTINCT ON (concept_id) concept_id, version, flags FROM memory_page_fold_guard
WHERE concept_id = ANY($1::text[]) ORDER BY concept_id, version DESC
"""
# The newest real fold attempt per page (orion-durable-runs, #4105): why a page has no guard reading.
_LATEST_ATTEMPT_SQL = """
SELECT DISTINCT ON (concept_id) concept_id, decision, error_kinds, attempted_at FROM memory_page_fold_attempt
WHERE concept_id = ANY($1::text[]) ORDER BY concept_id, attempted_at DESC
"""
_REVIEWS_SQL = "SELECT version, reviewed_at FROM memory_page_review WHERE concept_id = $1 ORDER BY reviewed_at DESC"
_VERSION_EXISTS_SQL = (
    "SELECT produced_by FROM self_concept_history WHERE concept_id = $1 AND version = $2 LIMIT 1"
)
_INSERT_REVIEW_SQL = "INSERT INTO memory_page_review (review_id, concept_id, version) VALUES ($1, $2, $3)"


def _slug(slug: str) -> str:
    key = str(slug or "").strip().lower()
    if key not in PAGE_SLUGS:
        raise HTTPException(status_code=404, detail="unknown_page")
    return key


_SCHEMA_ERRORS = tuple(e for e in (ask_routes._AsyncpgUndefinedTableError, ask_routes._AsyncpgUndefinedColumnError)
                       if e is not None)


async def _optional(conn: Any, sql: str, *args: Any, notes: list[str], name: str) -> list[dict[str, Any]]:
    """Rows from a table that may not be migrated yet: empty plus a note when it is missing. Any other
    error (a dropped connection) is raised, so flags never quietly vanish."""
    try:
        return [dict(r) for r in await conn.fetch(sql, *args)]
    except _SCHEMA_ERRORS as exc:
        logger.warning("memory_pages_optional_read_failed table=%s error=%s", name, exc)
        notes.append(f"{name}_unavailable")
        return []


@router.get("")
async def list_pages(request: Request) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    ids = list(PAGE_SLUGS.values())
    notes: list[str] = []
    try:
        async with pool.acquire() as conn:
            rows = {r["concept_id"]: dict(r) for r in await conn.fetch(_SUMMARY_SQL, ids)}
            flags = {r["concept_id"]: r for r in await _optional(conn, _LATEST_FLAGS_SQL, ids, notes=notes,
                                                                 name="memory_page_fold_guard")}
            attempts = {r["concept_id"]: r for r in await _optional(conn, _LATEST_ATTEMPT_SQL, ids, notes=notes,
                                                                    name="memory_page_fold_attempt")}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_pages_list_failed error=%s", exc)
        raise HTTPException(status_code=503, detail="memory_pages_unavailable") from exc
    pages = []
    for slug, cid in PAGE_SLUGS.items():
        r = rows.get(cid) or {}
        f = flags.get(cid) or {}
        guarded = bool(f) and f.get("version") == r.get("latest_version")
        a = attempts.get(cid)
        pages.append({
            "slug": slug, "concept_id": cid, "versions": int(r.get("versions") or 0),
            "latest_version": r.get("latest_version"),
            "latest_at": r["latest_at"].isoformat() if r.get("latest_at") else None,
            "latest_flags": list(f.get("flags") or []) if guarded else [],
            # No guard row at the newest version: the tab says "no reading", never an all-clear.
            "latest_guarded": guarded,
            "latest_attempt": ({"decision": a.get("decision"), "error_kinds": list(a.get("error_kinds") or []),
                                "attempted_at": a["attempted_at"].isoformat() if a.get("attempted_at") else None}
                               if a else None),
            "reviewable": slug in REVIEWABLE,
        })
    return {"ok": True, "pages": pages, "notes": notes}


@router.get("/{slug}")
async def get_page(slug: str, request: Request) -> dict[str, Any]:
    key = _slug(slug)
    cid = PAGE_SLUGS[key]
    pool = ask_routes._pool(request)
    notes: list[str] = []
    try:
        async with pool.acquire() as conn:
            rows = [dict(r) for r in await conn.fetch(_VERSIONS_SQL, cid, MAX_VERSIONS + 1)]
            truncated = len(rows) > MAX_VERSIONS
            rows = rows[:MAX_VERSIONS]
            reviews = await _optional(conn, _REVIEWS_SQL, cid, notes=notes, name="memory_page_review")
            guards = await _optional(conn, _GUARD_SQL, cid, notes=notes, name="memory_page_fold_guard")
            fold_versions = [int(r["version"]) for r in await conn.fetch(_FOLD_VERSIONS_SQL, cid, PRODUCED_BY)]
            anchor_rows = [dict(r) for r in await conn.fetch(
                _ANCHOR_SQL, cid, [int(r["version"]) for r in reviews[:1]], PRODUCED_BY)]
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_pages_read_failed page=%s error=%s", cid, exc)
        raise HTTPException(status_code=503, detail="memory_pages_unavailable") from exc
    view = page_view(key, rows, guard_rows=guards, reviews=reviews, anchor_rows=anchor_rows,
                     # A reviewable page anchors only on fold versions, even when it has none yet (every
                     # button then refuses, as the POST does); page:anchor lists all of its versions.
                     fold_versions=fold_versions if key in REVIEWABLE else (fold_versions or None),
                     truncated=truncated)
    view["ok"] = True
    view["notes"] = notes
    return view


@router.post("/{slug}/versions/{version}/review")
async def review_version(slug: str, version: int, request: Request) -> dict[str, Any]:
    """Juniper read this version and did not veto it: it becomes the guard's fixed anchor."""
    key = _slug(slug)
    if key not in REVIEWABLE:
        raise HTTPException(status_code=400, detail="page_not_reviewable")
    cid = PAGE_SLUGS[key]
    pool = ask_routes._pool(request)
    review_id = str(uuid.uuid4())
    try:
        async with pool.acquire() as conn:
            found = await conn.fetchrow(_VERSION_EXISTS_SQL, cid, int(version))
            if found is None:
                raise HTTPException(status_code=404, detail="unknown_version")
            if found["produced_by"] != PRODUCED_BY:
                # The guard anchors only on fold-written versions (guard.anchor_version): a review of
                # another version would save and move nothing.
                raise HTTPException(status_code=400, detail="not_an_anchor_candidate")
            await conn.execute(_INSERT_REVIEW_SQL, review_id, cid, int(version))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 -- table missing (migration) or DB away: not saved, say so
        logger.warning("memory_page_review_failed page=%s version=%s error=%s", cid, version, exc)
        raise HTTPException(status_code=503, detail="review_not_saved") from exc
    logger.info("memory_page_reviewed page=%s version=%s review_id=%s", cid, version, review_id)
    return {"ok": True, "concept_id": cid, "version": int(version), "review_id": review_id}
