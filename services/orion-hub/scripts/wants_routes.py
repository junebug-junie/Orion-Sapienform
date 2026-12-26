"""Orion's wants: one card per want Orion said and kept, in Orion's own words (issue #4693).

Spec: docs/superpowers/specs/2026-12-09-orions-wants-design.md.

- ``GET /api/wants``: every want (the held ones first, then newest said first), its words now, its status (active, met or
  dropped), whether Orion holds it now and what it is about, its story (orion/wants/story.py, the same fold dig shows), its
  needs Orion says it is for and what it began as when a need is part of its story, its
  history (each event, with the reason Orion gave), and the turn it was said in: what was
  said to Orion and what Orion replied (``chat_history_log`` by correlation id), or the run's workflow when
  it was not a chat.

Read-only. Orion authors and changes wants with ``python -P -m orion.dig want ...``; this card has no edit
button, because the words are Orion's. Rows come from ``orion_want_event`` (orion-sql-writer, insert-only).
Same asyncpg pool as the people card (``app.state.memory_pg_pool``). Text is rendered by
static/js/wants.js with textContent only.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request

from orion.dig.wants import active_counts_sql, fold_wants, origin_kind
from orion.wants.story import (
    NOTHING_CAN_TOUCH, began_as, fold_story, held_wants, last_moved, open_try, serves_in_force, wait_words,
)

from scripts import ask_routes

logger = logging.getLogger("orion-hub.wants")

router = APIRouter(prefix="/api/wants", tags=["wants"])

MAX_WANTS = 100
QUOTE_CHARS = 2000

_SQL = f"""
SELECT e.event_id, e.want_id, e.action, e.words, e.because, e.status, e.at, e.turn_corr, e.supersedes_event_id,
       e.also_supersedes, e.stored_at, e.about, e.wait_for, e.expect, e.serves, e.from_need, c.session_id, c.created_at AS chat_at, left(c.prompt, {QUOTE_CHARS}) AS prompt,
       left(c.response, {QUOTE_CHARS}) AS response, h.workflow, h.created_at AS trace_at
FROM orion_want_event e
LEFT JOIN LATERAL (SELECT session_id, created_at, prompt, response FROM chat_history_log c
                    WHERE e.turn_corr <> '' AND (c.correlation_id = e.turn_corr OR c.reply_turn_id = e.turn_corr)
                    ORDER BY created_at DESC LIMIT 1) c ON true
LEFT JOIN LATERAL (SELECT workflow, created_at FROM harness_turn_trace
                    WHERE e.turn_corr <> '' AND correlation_id = e.turn_corr
                    ORDER BY created_at DESC LIMIT 1) h ON true
WHERE e.want_id IN (SELECT want_id FROM orion_want_event GROUP BY want_id ORDER BY min(at) DESC LIMIT $1)
   OR e.want_id IN (SELECT want_id FROM orion_want_event WHERE action = 'held')
ORDER BY e.want_id, e.at, e.event_id
"""

# What happened to the wants on the card: one read per table, keyed by want.
_LIFE_SQL = {
    "touches": "SELECT * FROM orion_want_touch WHERE want_id = ANY($1::text[])",
    # The want is on the mark itself only for a link Orion made; else it is the touch's, or that link's.
    "marks": "SELECT * FROM (SELECT m.mark_id, m.touch_id, m.about_this, m.record_ref, m.at, m.stored_at, "
             "coalesce(m.want_id, t.want_id, (SELECT x.want_id FROM orion_want_touch_mark x WHERE x.touch_id = m.touch_id "
             "AND x.want_id IS NOT NULL LIMIT 1)) AS want_id FROM orion_want_touch_mark m "
             "LEFT JOIN orion_want_touch t USING (touch_id)) k WHERE k.want_id = ANY($1::text[])",
    "offers": "SELECT * FROM orion_want_offer WHERE want_id = ANY($1::text[])",
    "acts": "SELECT split_part(goal_ref, ':', 2) AS want_id, act_id, actor, verb, object_ref, opened_at, closed_at, "
            "outcome_value, outcome_note FROM grammar_acts "
            "WHERE goal_ref = ANY(SELECT 'want:' || w FROM unnest($1::text[]) AS w)",
    "projects": "SELECT from_want_id AS want_id, project_id, title, status, opened_at FROM orion_project "
                "WHERE from_want_id = ANY($1::text[])",
    # A need that brought the want names it. An open need names none: the wants that answer it name the need.
    "reaches": "SELECT * FROM (SELECT DISTINCT r.reach_id, r.need, r.need_ref, r.line, r.reached_at, r.quiet_at, "
               "coalesce(r.want_id, e.want_id) AS want_id FROM orion_need_reach r "
               "LEFT JOIN orion_want_event e ON e.from_need = r.reach_id) k WHERE k.want_id = ANY($1::text[])",
}

_SCHEMA_ERRORS = tuple(e for e in (ask_routes._AsyncpgUndefinedTableError, ask_routes._AsyncpgUndefinedColumnError)
                       if e is not None)


def _iso(value: Any) -> Optional[str]:
    if isinstance(value, datetime):
        # chat_history_log / harness_turn_trace created_at are timestamp without time zone holding UTC.
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()
    return value


def _turn(e: dict[str, Any]) -> dict[str, Any]:
    """Where one event was said: the chat row when the turn was a chat, else the run's workflow."""
    return {"turn_corr": e.get("turn_corr") or None, "session_id": e.get("session_id"),
            "chat_at": _iso(e.get("chat_at")), "prompt": e.get("prompt"), "response": e.get("response"),
            "workflow": e.get("workflow"), "trace_at": _iso(e.get("trace_at"))}


def _event(e: dict[str, Any]) -> dict[str, Any]:
    return {"event_id": e.get("event_id"), "action": e.get("action"), "words": e.get("words"),
            "because": e.get("because"), "status": e.get("status"), "at": _iso(e.get("at")), "turn": _turn(e),
            "about": list(e.get("about") or []), "waits_for": wait_words(e["wait_for"]) if e.get("wait_for") else None,
            "expected": e.get("expect"), "serves": list(e.get("serves") or [])}


def _held(h: Any) -> dict[str, Any]:
    return {"since": _iso(h.held_at), "about": list(h.about), "waits_for": wait_words(h.wait_for) if h.wait_for else None,
            # Said on the card: with no anchor, a quiet want is not a calm one.
            "note": None if h.touchable else NOTHING_CAN_TOUCH}


def build_cards(rows: list[dict[str, Any]], life: Optional[dict[str, list[dict[str, Any]]]] = None) -> list[dict[str, Any]]:
    """Rows of _SQL and of _LIFE_SQL -> one card per want, the held ones first (orion.wants.story decides the current
    words, what is held and the story)."""
    of: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: {} for name in _LIFE_SQL}
    for name, got in (life or {}).items():
        for r in got:
            of[name].setdefault(str(r.get("want_id")), []).append(r)
    held = {h.want_id: h for h in held_wants(rows, (life or {}).get("offers") or [])}
    cards = []
    for w in fold_wants(rows):
        cur, origin = w["current"], w["origin"]
        mine = {name: of[name].get(w["want_id"], []) for name in _LIFE_SQL}
        tried = open_try(w["history"])
        story = fold_story(w["history"], mine["touches"], mine["marks"], mine["offers"], mine["acts"], mine["reaches"],
                           mine["projects"])
        lived = any(mine.values()) or any(
            e.get("action") in ("held", "trying", "still_open") for e in w["history"])
        cards.append({
            "want_id": w["want_id"], "status": cur.get("status"), "words": cur.get("words"),
            "because": cur.get("because"), "said_at": _iso(origin.get("at")), "updated_at": _iso(cur.get("at")),
            "origin": _turn(origin), "origin_kind": origin_kind(origin), "history": [_event(e) for e in w["history"]],
            # More than one head: two writes answered the same version. The card says so (never one branch silently).
            "other_heads": [_event(e) for e in w.get("other_heads") or []],
            "held": _held(held[w["want_id"]]) if w["want_id"] in held else None,
            # A try Orion has not answered yet. Only Orion ends it: this card has no button for met.
            "trying": {"since": _iso(tried.get("at")), "expected": tried.get("expect")} if tried else None,
            "serves": list(serves_in_force(w["history"])), "began_as": began_as(w["history"], mine["reaches"]),
            # Only for a want that was held, touched or tried; the history says everything about the others.
            "story": [{"at": _iso(x.at), "what": x.what, "text": x.text, "ref": x.ref} for x in story] if lived else [],
            "last_moved_at": _iso(last_moved(story, mine["marks"])),
        })
    cards.sort(key=lambda c: c["held"] is None)  # stable: newest said first within each half
    return cards


async def _read_life(conn: Any, want_ids: list[str], notes: list[str]) -> dict[str, list[dict[str, Any]]]:
    """The rows of _LIFE_SQL. A table that is not there is named in the notes, never shown as nothing happened."""
    life: dict[str, list[dict[str, Any]]] = {}
    for name, sql in _LIFE_SQL.items():
        try:
            life[name] = [dict(r) for r in await conn.fetch(sql, want_ids)]
        except _SCHEMA_ERRORS as exc:
            logger.warning("wants_life_missing part=%s error=%s", name, exc)
            notes.append(f"want_{name}_unavailable")
    return life


@router.get("")
async def list_wants(request: Request) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    notes: list[str] = []
    life: dict[str, list[dict[str, Any]]] = {}
    try:
        async with pool.acquire() as conn:
            try:
                rows = [dict(r) for r in await conn.fetch(_SQL, MAX_WANTS)]
                # Counted over every want, not just the newest MAX_WANTS on the card list. raced: wants with more
                # than one head (the card says which); active counts each want once, by the head shown.
                counts = await conn.fetchrow(active_counts_sql())
                active, raced = int(counts["active"] or 0), int(counts["raced"] or 0)
                if rows:
                    life = await _read_life(conn, sorted({str(r["want_id"]) for r in rows}), notes)
            except _SCHEMA_ERRORS as exc:
                # manual_migration_orion_want_v1.sql , manual_migration_orion_want_life_v1.sql or manual_migration_orion_need_reach_v1.sql not applied yet: say so, never an empty all-clear.
                logger.warning("wants_table_missing error=%s", exc)
                rows, active, raced, notes = [], 0, 0, ["orion_want_event_unavailable"]
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("wants_list_failed error=%s", exc)
        raise HTTPException(status_code=503, detail="wants_unavailable") from exc
    cards = build_cards(rows, life)
    held = sum(1 for c in cards if c["held"])  # every held want is on the list, whatever its age
    return {"ok": True, "wants": cards, "active": active, "held": held, "raced": raced, "shown_cap": MAX_WANTS, "notes": notes}
