"""Orion's memory pages in the Hub (issue #3588): every version, its diffs, cites and guard flags.

Spec: docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md, "Corrections,
not approval". Juniper reads each version of page:juniper, page:origin, page:lately and page:anchor,
with a sentence diff to the previous version and to the fixed anchor, and the flattening guard's
flags (memory_page_fold_guard, issue #3553) beside the diff.

- ``GET  /api/memory-pages``: the pages, with version counts, the newest version and its flags.
- ``GET  /api/memory-pages/{slug}``: every version of one page (``orion/memory/pages/page_view.py``).
- ``POST /api/memory-pages/{slug}/versions/{version}/review``: Juniper read this version and did not
  veto it. The newest review is the guard's fixed anchor from the next fold on. Only a version the
  nightly fold wrote can be reviewed (400 ``not_an_anchor_candidate`` otherwise). Refused (409) while
  the version has an active veto.
- ``POST /api/memory-pages/{slug}/versions/{version}/veto``: ``{"sentence_index": n}`` vetoes that
  sentence's claim; with ``"quote"`` it vetoes only that quote of Juniper's words. The next fold must
  not say the claim again: a sentence with 75% of its words (names left out) is refused
  (``orion/memory/pages/guard.py`` veto_check). A claim veto leaves her quoted words in it pinned;
  only a quote veto releases a quote.
- ``POST /api/memory-pages/{slug}/vetoes/{veto_id}/revoke``: undo a veto (revoked_at; never deleted).

Pages are never edited here. Same asyncpg pool as the People card (``app.state.memory_pg_pool``).
The guard and review tables are optional reads: before their migration
(``manual_migration_memory_page_guard_v1.sql``) the view still shows every version, without flags.
Text from the database is rendered by static/js/memory-pages.js with textContent only.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from orion.dig import wiki as scratch_wiki
from orion.memory.pages.fold import (
    PRODUCED_BY, WIKI_CORE_PAGE_SLUGS, _norm, extract_wiki_links, quoted_spans, render_text,
)
from orion.memory.pages.guard import PIN_MIN_WORDS, Veto, page_sentences, veto_check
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
_VERSION_EXISTS_SQL = "SELECT 1 FROM self_concept_history WHERE concept_id = $1 AND version = $2 LIMIT 1"
_VERSION_CONTENT_SQL = (
    "SELECT content, produced_by FROM self_concept_history WHERE concept_id = $1 AND version = $2 LIMIT 1"
)
_VETOES_SQL = """
SELECT veto_id, version, sentence_index, claim, refs, quote, created_at FROM memory_page_veto
WHERE concept_id = $1 AND revoked_at IS NULL ORDER BY created_at
"""
_VERSION_VETOED_SQL = """
SELECT 1 FROM memory_page_veto WHERE concept_id = $1 AND version = $2 AND revoked_at IS NULL LIMIT 1
"""
_SAME_VETO_SQL = """
SELECT veto_id FROM memory_page_veto
WHERE concept_id = $1 AND version = $2 AND sentence_index = $3 AND coalesce(quote, '') = coalesce($4, '')
  AND revoked_at IS NULL LIMIT 1
"""
_INSERT_VETO_SQL = """
INSERT INTO memory_page_veto (veto_id, concept_id, version, sentence_index, claim, refs, quote)
VALUES ($1, $2, $3, $4, $5, $6::text[], $7)
"""
_REVOKE_VETO_SQL = """
UPDATE memory_page_veto SET revoked_at = now()
WHERE veto_id = $1 AND concept_id = $2 AND revoked_at IS NULL RETURNING veto_id
"""


class VetoIn(BaseModel):
    sentence_index: int = Field(..., ge=0, le=500)
    quote: Optional[str] = Field(None, max_length=2000)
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


def _read_scratch_states(notes: list[str]) -> dict[str, str] | None:
    """Read-only map of live scratch wiki slugs -> 'scratch' | 'archived' | 'stale' for resolving
    core-page [[slug]] links. Never writes .opens.jsonl; returns None plus a note if unreadable."""
    try:
        listing = scratch_wiki.shelf_list()
    except Exception as exc:  # noqa: BLE001 -- degraded shelf must not block core-page view
        logger.warning("memory_pages_wiki_shelf_unreadable error=%s", type(exc).__name__)
        notes.append("wiki_shelf_unavailable")
        return None
    if not listing.get("wiki_dir_present"):
        return {}
    states: dict[str, str] = {}
    for p in listing.get("pages") or ():
        slug = p.get("slug")
        if not slug:
            continue
        if p.get("stale"):
            states[str(slug)] = "stale"
        elif p.get("archived"):
            states[str(slug)] = "archived"
        else:
            states[str(slug)] = "scratch"
    return states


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
            vetoes = await _optional(conn, _VETOES_SQL, cid, notes=notes, name="memory_page_veto")
            fold_versions = [int(r["version"]) for r in await conn.fetch(_FOLD_VERSIONS_SQL, cid, PRODUCED_BY)]
            anchor_rows = [dict(r) for r in await conn.fetch(
                _ANCHOR_SQL, cid, [int(r["version"]) for r in reviews[:1]], PRODUCED_BY)]
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_pages_read_failed page=%s error=%s", cid, exc)
        raise HTTPException(status_code=503, detail="memory_pages_unavailable") from exc
    needs_scratch = any(
        link not in WIKI_CORE_PAGE_SLUGS
        for r in rows
        for link in extract_wiki_links(render_text(str(r.get("content") or "")))
    )
    scratch_states = _read_scratch_states(notes) if needs_scratch else None
    view = page_view(key, rows, guard_rows=guards, reviews=reviews, anchor_rows=anchor_rows,
                     # A reviewable page anchors only on fold versions, even when it has none yet (every
                     # button then refuses, as the POST does); page:anchor lists all of its versions.
                     fold_versions=fold_versions if key in REVIEWABLE else (fold_versions or None),
                     truncated=truncated, vetoes=vetoes, scratch_states=scratch_states)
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
            row = await conn.fetchrow(_VERSION_CONTENT_SQL, cid, int(version))
            if row is None:
                raise HTTPException(status_code=404, detail="unknown_version")
            if row["produced_by"] != PRODUCED_BY:
                # The guard anchors only on fold-written versions (guard.anchor_version): a review of
                # another version would save and move nothing.
                raise HTTPException(status_code=400, detail="not_an_anchor_candidate")
            # Reviewed means "opened it and did not veto it": a version that holds a vetoed claim or
            # quote (set on it, or the same words set on another version) is not an anchor.
            vetoed_here = await conn.fetchrow(_VERSION_VETOED_SQL, cid, int(version)) is not None
            active = [Veto(created_at=v["created_at"], refs=tuple(v.get("refs") or ()), quote=v.get("quote"),
                           claim=str(v.get("claim") or "")) for v in await conn.fetch(_VETOES_SQL, cid)]
            if vetoed_here or not veto_check(str(row["content"] or ""), active, review=True).ok:
                raise HTTPException(status_code=409, detail="version_has_veto")
            await conn.execute(_INSERT_REVIEW_SQL, review_id, cid, int(version))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 -- table missing (migration) or DB away: not saved, say so
        logger.warning("memory_page_review_failed page=%s version=%s error=%s", cid, version, exc)
        raise HTTPException(status_code=503, detail="review_not_saved") from exc
    logger.info("memory_page_reviewed page=%s version=%s review_id=%s", cid, version, review_id)
    return {"ok": True, "concept_id": cid, "version": int(version), "review_id": review_id}


def _reviewable_slug(slug: str) -> str:
    key = _slug(slug)
    if key not in REVIEWABLE:
        raise HTTPException(status_code=400, detail="page_not_vetoable")
    return key


@router.post("/{slug}/versions/{version}/veto")
async def veto_sentence(slug: str, version: int, body: VetoIn, request: Request) -> dict[str, Any]:
    """Juniper vetoes one sentence's claim, or one quote of her words in it. Stored as a negative fact:
    the claim text and its cites, so the fold refuses the claim whichever record it comes back through."""
    key = _reviewable_slug(slug)
    cid = PAGE_SLUGS[key]
    pool = ask_routes._pool(request)
    veto_id = str(uuid.uuid4())
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(_VERSION_CONTENT_SQL, cid, int(version))
            if row is None:
                raise HTTPException(status_code=404, detail="unknown_version")
            sentences = page_sentences(str(row["content"] or ""))
            if body.sentence_index >= len(sentences):
                raise HTTPException(status_code=404, detail="unknown_sentence")
            sentence = sentences[body.sentence_index]
            quote = None
            if body.quote is not None:
                quote = next((q for q in quoted_spans(sentence.text) if _norm(q) == _norm(body.quote)), None)
                if quote is None:
                    raise HTTPException(status_code=400, detail="quote_not_in_sentence")
                if len(_norm(quote).split()) < PIN_MIN_WORDS:
                    # Only a pinnable quote can be vetoed: a 1-2 word span is ordinary words, not her quote.
                    raise HTTPException(status_code=400, detail="quote_too_short")
            same = await conn.fetchrow(_SAME_VETO_SQL, cid, int(version), body.sentence_index, quote)
            if same is not None:   # a double click: one veto, so one Undo clears it
                return {"ok": True, "veto_id": same["veto_id"], "concept_id": cid, "version": int(version),
                        "sentence_index": body.sentence_index, "quote": quote is not None, "existing": True}
            await conn.execute(_INSERT_VETO_SQL, veto_id, cid, int(version), body.sentence_index, sentence.text,
                               list(dict.fromkeys(sentence.refs)), quote)
    except HTTPException:
        raise
    except _SCHEMA_ERRORS as exc:   # migration not applied: say exactly that, not an opaque failure
        logger.warning("memory_page_veto_table_missing page=%s error=%s", cid, exc)
        raise HTTPException(status_code=503, detail="veto_table_missing") from exc
    except Exception as exc:  # noqa: BLE001 -- DB away: not saved, say so
        logger.warning("memory_page_veto_failed page=%s version=%s error=%s", cid, version, exc)
        raise HTTPException(status_code=503, detail="veto_not_saved") from exc
    logger.info("memory_page_vetoed page=%s version=%s sentence=%s quote=%s veto_id=%s", cid, version,
                body.sentence_index, quote is not None, veto_id)
    return {"ok": True, "veto_id": veto_id, "concept_id": cid, "version": int(version),
            "sentence_index": body.sentence_index, "quote": quote is not None}


@router.post("/{slug}/vetoes/{veto_id}/revoke")
async def revoke_veto(slug: str, veto_id: str, request: Request) -> dict[str, Any]:
    key = _reviewable_slug(slug)
    cid = PAGE_SLUGS[key]
    pool = ask_routes._pool(request)
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(_REVOKE_VETO_SQL, str(veto_id), cid)
    except _SCHEMA_ERRORS as exc:
        logger.warning("memory_page_veto_table_missing page=%s error=%s", cid, exc)
        raise HTTPException(status_code=503, detail="veto_table_missing") from exc
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_page_veto_revoke_failed page=%s error=%s", cid, exc)
        raise HTTPException(status_code=503, detail="veto_not_revoked") from exc
    if row is None:
        raise HTTPException(status_code=404, detail="unknown_veto")
    logger.info("memory_page_veto_revoked page=%s veto_id=%s", cid, veto_id)
    return {"ok": True, "veto_id": str(veto_id)}


# --- Phase 2 (Swing 5): dig page / dig pages read ledger & archive restore ----------------------

_DIG_LATEST_PAGE_SQL = """
SELECT concept_id, version, content, created_at, produced_by
FROM self_concept_history
WHERE concept_id = $1
ORDER BY version DESC
LIMIT 1
"""
_DIG_LIST_PAGES_SQL = """
SELECT DISTINCT ON (h.concept_id)
    h.concept_id, h.version, h.created_at,
    coalesce(st.status, 'active') AS status
FROM self_concept_history h
LEFT JOIN memory_page_status st ON st.concept_id = h.concept_id
WHERE h.concept_id = ANY($1::text[]) OR h.concept_id LIKE 'page:concept:%'
ORDER BY h.concept_id, h.version DESC
"""
_DIG_LIST_PAGES_NO_STATUS_SQL = """
SELECT DISTINCT ON (h.concept_id)
    h.concept_id, h.version, h.created_at,
    'active'::text AS status
FROM self_concept_history h
WHERE h.concept_id = ANY($1::text[]) OR h.concept_id LIKE 'page:concept:%'
ORDER BY h.concept_id, h.version DESC
"""
_DIG_PAGE_STATUS_SQL = "SELECT status FROM memory_page_status WHERE concept_id = $1"
_DIG_SIGHTING_SQL = (
    "SELECT 1 AS ok FROM cockpit_turn_sighting WHERE correlation_id::text = $1 LIMIT 1"
)
_DIG_READ_INSERT_SQL = """
INSERT INTO memory_page_read (read_id, concept_id, version, turn_id, read_at, source_kind, ref_id)
VALUES ($1, $2, $3, $4, now(), $5, $6)
"""
_DIG_RESTORE_SQL = """
INSERT INTO memory_page_status (concept_id, status, archived_at, restored_at, status_reason)
VALUES ($1, 'active', NULL, now(), 'opened')
ON CONFLICT (concept_id) DO UPDATE SET
    status = 'active',
    restored_at = now(),
    status_reason = 'opened'
"""


class DigPageOpenRequest(BaseModel):
    slug: str = Field(..., min_length=1, max_length=120)
    turn_id: Optional[str] = Field(default=None, max_length=120)


class DigPageListRequest(BaseModel):
    include_archived: bool = False
    turn_id: Optional[str] = Field(default=None, max_length=120)


def _resolve_dig_concept_id(slug: str) -> str:
    clean = str(slug or "").strip().lower()
    if clean in PAGE_SLUGS:
        return PAGE_SLUGS[clean]
    if clean.startswith("page:concept:") and len(clean) > len("page:concept:"):
        return clean
    if clean.startswith("page:") and clean in PAGE_SLUGS.values():
        return clean
    return f"page:concept:{clean}"


@router.post("/dig/open")
async def dig_open_page(body: DigPageOpenRequest, request: Request) -> dict[str, Any]:
    """Open one guarded page for ``orion.dig page <slug>``, log ``memory_page_read`` (dig.page),
    and restore an archived concept page back to active."""
    cid = _resolve_dig_concept_id(body.slug)
    tid = (body.turn_id or "").strip() or None
    pool = ask_routes._pool(request)
    restored = False
    status = "active"
    read_id = str(uuid.uuid4())
    async with pool.acquire() as conn:
        row = await conn.fetchrow(_DIG_LATEST_PAGE_SQL, cid)
        if row is None:
            raise HTTPException(status_code=404, detail="unknown_page")
        is_core = cid in PAGE_SLUGS.values()
        if not is_core:
            try:
                st_row = await conn.fetchrow(_DIG_PAGE_STATUS_SQL, cid)
                if st_row is not None and str(st_row["status"]) == "archived":
                    sighted = False
                    if tid:
                        try:
                            sighted = await conn.fetchrow(_DIG_SIGHTING_SQL, tid) is not None
                        except _SCHEMA_ERRORS:
                            sighted = False
                    if sighted:
                        await conn.execute(_DIG_RESTORE_SQL, cid)
                        restored = True
                        status = "active"
                    else:
                        status = "archived"
                        if tid:
                            logger.warning(
                                "memory_page_restore_refused page=%s reason=turn_id_not_sighted",
                                cid,
                            )
                elif st_row is not None:
                    status = str(st_row["status"] or "active")
            except _SCHEMA_ERRORS:
                pass
        try:
            await conn.execute(_DIG_READ_INSERT_SQL, read_id, cid, int(row["version"]), tid, "dig.page", body.slug)
        except _SCHEMA_ERRORS as exc:
            logger.warning("memory_page_read_table_missing page=%s error=%s", cid, exc)
            raise HTTPException(status_code=503, detail="memory_page_read_table_missing") from exc
    return {
        "ok": True,
        "read_id": read_id,
        "concept_id": cid,
        "version": int(row["version"]),
        "status": status,
        "restored": restored,
        "content": render_text(str(row["content"] or "")),
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
    }


@router.post("/dig/list")
async def dig_list_pages(body: DigPageListRequest, request: Request) -> dict[str, Any]:
    """List guarded memory pages for ``orion.dig pages``. Logs one ``dig.pages`` row (concept_id NULL)
    and never restores archived pages."""
    tid = (body.turn_id or "").strip() or None
    pool = ask_routes._pool(request)
    core_ids = list(PAGE_SLUGS.values())
    read_id = str(uuid.uuid4())
    async with pool.acquire() as conn:
        try:
            rows = await conn.fetch(_DIG_LIST_PAGES_SQL, core_ids)
        except _SCHEMA_ERRORS:
            rows = await conn.fetch(_DIG_LIST_PAGES_NO_STATUS_SQL, core_ids)
        try:
            await conn.execute(_DIG_READ_INSERT_SQL, read_id, None, None, tid, "dig.pages", None)
        except _SCHEMA_ERRORS as exc:
            logger.warning("memory_page_read_table_missing op=list error=%s", exc)
            raise HTTPException(status_code=503, detail="memory_page_read_table_missing") from exc
    pages: list[dict[str, Any]] = []
    for row in rows:
        cid = str(row["concept_id"])
        status = str(row["status"] or "active")
        if status == "archived" and not body.include_archived:
            continue
        is_core = cid in PAGE_SLUGS.values()
        slug = cid[len("page:"):] if is_core else cid[len("page:concept:"):]
        pages.append({
            "slug": slug,
            "concept_id": cid,
            "kind": "core" if is_core else "concept",
            "version": int(row["version"]),
            "status": status,
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        })
    pages.sort(key=lambda p: (0 if p["kind"] == "core" else 1, p["slug"]))
    return {"ok": True, "read_id": read_id, "pages": pages}
