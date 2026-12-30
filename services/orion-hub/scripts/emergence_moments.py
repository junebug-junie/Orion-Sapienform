"""Reads for the /emergence page: the newest check's sightings, and the rows that hold the words behind them.

Pure story building is in orion/emergence/moments.py. Every read here is bounded, read-only and keyed by an id a sighting
named, so nothing is joined that a sighting did not point at. Checked against orion/blind_registry.py: none of these
columns is a blind arm, and all text still goes through the unblinding an unlock snapshot uses.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Iterable

from orion.dig import wiki as scratch_wiki
from orion.emergence.moments import build_moments, refs_to_read

logger = logging.getLogger("orion-hub.emergence")

#: The most sightings, and the most ids of one kind, one page load reads. A cut is told on the page.
MAX_SIGHTINGS = 10_000
MAX_IDS = 400
MAX_ROWS = 2_000
READ_TIMEOUT_MS = 8_000


def _obj(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return None
    return raw


class _Reads:
    """Row and id limits. ``cut_by`` names each limit a read hit, and the page says which. Rows are read newest first, and each list of ids is cut by itself."""

    def __init__(self, conn: Any) -> None:
        self.conn, self.cut_by = conn, []

    def _hit(self, limit: int, of: str) -> None:
        if (told := f"{limit} {of}") not in self.cut_by:
            self.cut_by.append(told)

    def some(self, ids: Iterable[str]) -> list[str]:
        every = list(dict.fromkeys(str(i) for i in ids if i))
        if len(every) > MAX_IDS:
            self._hit(MAX_IDS, "records of one kind")
        return every[:MAX_IDS]

    async def fetch(self, sql: str, *args: Any, limit: int = MAX_ROWS, of: str = "rows for one kind of record") -> list[dict[str, Any]]:
        rows = [dict(r) for r in await self.conn.fetch(f"{sql} LIMIT {limit + 1}", *args)]
        if len(rows) > limit:
            self._hit(limit, of)
        return rows[:limit]


async def hide_ready(conn: Any) -> bool:
    """False until manual_migration_emergence_moment_hidden_v1.sql and Hub's grant are applied. The page then says it can not hide."""
    return bool(await conn.fetchval(
        "SELECT CASE WHEN to_regclass('emergence_moment_hidden') IS NULL THEN false ELSE has_table_privilege('emergence_moment_hidden', 'SELECT') "
        "AND has_table_privilege('emergence_moment_hidden', 'INSERT') AND has_table_privilege('emergence_moment_hidden', 'UPDATE') END"))


async def read_hidden(conn: Any) -> list[str]:
    return [r["story_key"] for r in await conn.fetch(
        f"SELECT story_key FROM emergence_moment_hidden WHERE shown_again_at IS NULL ORDER BY hidden_at DESC LIMIT {MAX_ROWS}")]


def _read_pages(slugs: Iterable[str]) -> tuple[dict[str, dict[str, Any]], bool]:
    """(slug -> page, could the wiki be read). A page that is gone is left out."""
    pages, readable = {}, True
    for slug in slugs:
        try:
            pages[slug] = scratch_wiki.shelf_page(slug)
        except FileNotFoundError:
            continue
        except (scratch_wiki.WikiError, OSError) as exc:
            logger.warning("emergence_moments_wiki_unreadable error=%s", type(exc).__name__)
            readable = False
    return pages, readable


async def load_moments(conn: Any) -> dict[str, Any]:
    """The newest good check, told as stories. Runs inside the caller's read-only transaction."""
    await conn.execute(f"SET LOCAL statement_timeout = {READ_TIMEOUT_MS}")
    runs = [dict(r) for r in await conn.fetch(
        "SELECT run_id, window_days, turn_window_days, status, error, stored_at FROM emergence_projector_run "
        "WHERE stored_at >= coalesce((SELECT max(stored_at) FROM emergence_projector_run WHERE status IN ('ok', 'partial')), '-infinity') "
        "ORDER BY stored_at DESC LIMIT 20")]
    good = next((r for r in runs if r["status"] in ("ok", "partial")), None)
    # A sighting the newest check did not find again keeps its row, but it is no longer true of the graph.
    reads = _Reads(conn)
    rows = [] if good is None else await reads.fetch(
        "SELECT sighting_id, invariant, domain_kind, seed_ref, path_refs, observed_at, scaffolding_account, surplus_summary, "
        "epistemic_verified FROM emergence_sighting WHERE run_id = $1 ORDER BY observed_at DESC NULLS LAST, sighting_id",
        good["run_id"], limit=MAX_SIGHTINGS, of="links from the check")
    ids = refs_to_read(rows)

    pursuits = [dict(r) for r in await conn.fetch(
        "SELECT pursuit_id, words, why, opened_turn_id, want_id, state, opened_at FROM orion_pursuit WHERE pursuit_id = ANY($1::text[]) ORDER BY opened_at DESC",
        reads.some(ids["pursuit"]))]
    pids = [p["pursuit_id"] for p in pursuits]
    steps = await reads.fetch(  # newest first, so a limit never drops how a story ended
        "SELECT step_id, pursuit_id, turn_id, kind, words, because, expected, result, refs, closed_as, outcome, at FROM orion_pursuit_step "
        "WHERE pursuit_id = ANY($1::text[]) ORDER BY at DESC", pids)
    trail = await reads.fetch(
        "SELECT moment_id, pursuit_id, turn_id, verdict, said_by, because, self_started, at FROM orion_pursuit_moment "
        "WHERE pursuit_id = ANY($1::text[]) ORDER BY at DESC", pids)
    wants = await reads.fetch(
        "SELECT event_id, want_id, action, words, because, status, at, stored_at, turn_corr, supersedes_event_id, also_supersedes, "
        "wait_for, from_need FROM orion_want_event WHERE want_id IN (SELECT want_id FROM orion_want_event "
        "WHERE want_id = ANY($1::text[]) OR event_id = ANY($2::text[]) OR turn_corr = ANY($3::text[])) ORDER BY at DESC",
        [*reads.some(ids["want"]), *reads.some(p["want_id"] for p in pursuits)], reads.some(ids["orion_want"]), reads.some(ids["turn"]))
    questions = [{**dict(r), "outcome": _obj(r["outcome"])} for r in await conn.fetch(
        "SELECT question_id, question, why, outcome, created_at, outcome_at FROM reverie_question WHERE question_id::text = ANY($1::text[])",
        reads.some(ids["reverie_question"]))]
    pages, wiki_readable = await asyncio.to_thread(_read_pages, reads.some(ids["wiki"]))

    turn_ids = [t for some in (ids["turn"], (p["opened_turn_id"] for p in pursuits), (w["turn_corr"] for w in wants if w["action"] == "spoke"),
                               (p.get("turn_id") for p in pages.values())) for t in reads.some(some)]
    turns: dict[str, dict[str, Any]] = {}
    for r in await conn.fetch(
            "SELECT correlation_id, ts, raw->>'source' AS source, raw->'surface_context' AS surface_context, "
            "raw->>'chat_history_source' AS chat_history_source FROM cockpit_turn_sighting "
            "WHERE correlation_id = ANY($1::text[]) AND stage = 'ingress' AND seq = 0", turn_ids):
        turns[r["correlation_id"]] = {"at": r["ts"], "source": r["source"], "surface_context": _obj(r["surface_context"]),
                                      "chat_history_source": r["chat_history_source"]}
    looks = set(reads.some(ids["turn"]))
    for r in await conn.fetch(
            "SELECT correlation_id, reply_turn_id, left(prompt, 2000) AS prompt, left(response, 2000) AS response, "
            "created_at AT TIME ZONE 'UTC' AS at FROM chat_history_log "
            "WHERE correlation_id = ANY($1::text[]) OR reply_turn_id = ANY($1::text[]) ORDER BY created_at", sorted(looks)):
        for tid in {r["correlation_id"], r["reply_turn_id"]} & looks:
            # No first line for this turn: its start and who opened it stay unknown.
            turns.setdefault(tid, {}).update(prompt=r["prompt"], response=r["response"], replied_at=r["at"])

    ready = await hide_ready(conn)
    told = build_moments(rows, want_events=wants, pursuits=pursuits, steps=steps, pursuit_moments=trail, turns=turns, questions=questions,
                         pages=pages, hidden=await read_hidden(conn) if ready else ())
    newest = runs[0] if runs else None
    return {
        **told, "hide_ready": ready, "wiki_readable": wiki_readable, "cut_by": reads.cut_by,
        "run": None if good is None else {k: good[k] for k in ("run_id", "window_days", "turn_window_days", "status", "stored_at")},
        # A later check that failed: the stories below are older than they look.
        "newest_failed": None if newest is None or newest is good else {"status": newest["status"], "stored_at": newest["stored_at"]},
    }
