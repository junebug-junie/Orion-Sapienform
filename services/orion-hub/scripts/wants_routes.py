"""Orion's wants: one card per want Orion said and kept, in Orion's own words (issue #4693).

Spec: docs/superpowers/specs/2026-12-09-orions-wants-design.md.

- ``GET /api/wants``: every want (newest said first), its words now, its status (active or dropped), its
  history (each change and the drop, with the reason Orion gave), and the turn it was said in: what was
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

from scripts import ask_routes

logger = logging.getLogger("orion-hub.wants")

router = APIRouter(prefix="/api/wants", tags=["wants"])

MAX_WANTS = 100
QUOTE_CHARS = 2000

_SQL = f"""
SELECT e.event_id, e.want_id, e.action, e.words, e.because, e.status, e.at, e.turn_corr, e.supersedes_event_id,
       e.also_supersedes, e.stored_at, c.session_id, c.created_at AS chat_at, left(c.prompt, {QUOTE_CHARS}) AS prompt,
       left(c.response, {QUOTE_CHARS}) AS response, h.workflow, h.created_at AS trace_at
FROM orion_want_event e
LEFT JOIN LATERAL (SELECT session_id, created_at, prompt, response FROM chat_history_log c
                    WHERE e.turn_corr <> '' AND (c.correlation_id = e.turn_corr OR c.reply_turn_id = e.turn_corr)
                    ORDER BY created_at DESC LIMIT 1) c ON true
LEFT JOIN LATERAL (SELECT workflow, created_at FROM harness_turn_trace
                    WHERE e.turn_corr <> '' AND correlation_id = e.turn_corr
                    ORDER BY created_at DESC LIMIT 1) h ON true
WHERE e.want_id IN (SELECT want_id FROM orion_want_event GROUP BY want_id ORDER BY min(at) DESC LIMIT $1)
ORDER BY e.want_id, e.at, e.event_id
"""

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
            "because": e.get("because"), "status": e.get("status"), "at": _iso(e.get("at")), "turn": _turn(e)}


def build_cards(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows of _SQL -> one card per want (orion.dig.wants.fold_wants decides the current words)."""
    cards = []
    for w in fold_wants(rows):
        cur, origin = w["current"], w["origin"]
        cards.append({
            "want_id": w["want_id"], "status": cur.get("status"), "words": cur.get("words"),
            "because": cur.get("because"), "said_at": _iso(origin.get("at")), "updated_at": _iso(cur.get("at")),
            "origin": _turn(origin), "origin_kind": origin_kind(origin), "history": [_event(e) for e in w["history"]],
            # More than one head: two writes answered the same version. The card says so (never one branch silently).
            "other_heads": [_event(e) for e in w.get("other_heads") or []],
        })
    return cards


@router.get("")
async def list_wants(request: Request) -> dict[str, Any]:
    pool = ask_routes._pool(request)
    notes: list[str] = []
    try:
        async with pool.acquire() as conn:
            try:
                rows = [dict(r) for r in await conn.fetch(_SQL, MAX_WANTS)]
                # Counted over every want, not just the newest MAX_WANTS on the card list. raced: wants with more
                # than one head (the card says which); active counts each want once, by the head shown.
                counts = await conn.fetchrow(active_counts_sql())
                active, raced = int(counts["active"] or 0), int(counts["raced"] or 0)
            except _SCHEMA_ERRORS as exc:
                # manual_migration_orion_want_v1.sql not applied yet: say so, never an empty all-clear.
                logger.warning("wants_table_missing error=%s", exc)
                rows, active, raced, notes = [], 0, 0, ["orion_want_event_unavailable"]
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("wants_list_failed error=%s", exc)
        raise HTTPException(status_code=503, detail="wants_unavailable") from exc
    cards = build_cards(rows)
    return {"ok": True, "wants": cards, "active": active, "raced": raced, "shown_cap": MAX_WANTS, "notes": notes}
