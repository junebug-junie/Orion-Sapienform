"""Intention adapter for the choosing turn (project choice, part 2).

A concern ``project_choice:<n>`` becomes one ``intention.carry`` turn. It is background work with
dig, not a chat, and it pings nobody. The route is ``notes_only``. The turn writes its answer with
``dig project``. Code checks the rows, not the words.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

from orion.dig.project_shelf import (
    CHOICE_BY_CORR_SQL, TURN_CHANGED_IDEA_SQL, TURN_CHANGED_PROJECT_SQL, shelf_lines,
)
from orion.prime.project_choice import IDEAS_SQL, changed_mark
from orion.projects.hecate_session import compute_weekly_budget, format_budget_line, load_config
from orion.schemas.intention import IntentionSourceV1, aware
from orion.schemas.orion_project_session import OrionProjectSessionV1

PREFIX = "project_choice:"
SOURCE = "project_choice"
HORIZON_SEC = 7 * 24 * 3600


def horizon_from(opened_at: datetime) -> datetime:
    return opened_at + timedelta(seconds=HORIZON_SEC)


def order_horizon(ordered_at: datetime) -> datetime:
    return aware(ordered_at) + timedelta(seconds=HORIZON_SEC)


def take_on_refusal(_concern: Any) -> Optional[str]:
    return None


PROJECTS_SQL = (
    "SELECT project_id, title, status, close_note FROM orion_project "
    "WHERE status = 'active' ORDER BY opened_at ASC"
)
ENDINGS_SQL = (
    "SELECT project_id, close_note FROM orion_project "
    "WHERE close_note IS NOT NULL AND btrim(close_note) <> '' "
    "ORDER BY closed_at DESC NULLS LAST LIMIT 20"
)
LAST_SHOWN_SQL = "SELECT shown_full FROM orion_project_choice ORDER BY created_at DESC LIMIT 1"
HECATE_SESSIONS_SQL = (
    "SELECT session_id, project_id, concern_id, correlation_id, state, asked_at, woke_at, "
    "woke_source, ready_at, end_by, closing_at, shutdown_at, ended_at, woken_by, steps_run, "
    "end_reason, updated_at FROM orion_project_session "
    "WHERE COALESCE(woke_at, asked_at) >= now() - interval '7 days' ORDER BY asked_at DESC"
)


def _missing_shelf(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "does not exist" in text and ("orion_project_idea" in text or "orion_project_choice" in text)


def _missing_sessions(exc: BaseException) -> bool:
    text = str(exc).lower()
    return ("does not exist" in text or "permission denied" in text) and "orion_project_session" in text


async def fetch(conn: Any, event_ref: str) -> Optional[dict[str, Any]]:
    """The shelf, the active projects, how past projects ended, and recent hecate sessions."""
    if not event_ref.startswith(PREFIX):
        return None
    try:
        ideas = [dict(r) for r in await conn.fetch(IDEAS_SQL)]
        projects = [dict(r) for r in await conn.fetch(PROJECTS_SQL)]
        endings = [dict(r) for r in await conn.fetch(ENDINGS_SQL)]
        last = await conn.fetchrow(LAST_SHOWN_SQL)
    except Exception as exc:  # noqa: BLE001 -- a missing table is "cannot be read", anything else raises
        if _missing_shelf(exc):
            return None
        raise
    hecate_sessions: Optional[list[dict[str, Any]]] = None
    try:
        hecate_sessions = [dict(r) for r in await conn.fetch(HECATE_SESSIONS_SQL)]
    except Exception as exc:  # noqa: BLE001 -- unmigrated or ungranted table falls back cleanly
        if not _missing_sessions(exc):
            raise
    shown = list(last["shown_full"]) if last is not None and last["shown_full"] is not None else []
    return {
        "ideas": ideas, "projects": projects, "endings": endings, "last_shown_full": shown,
        "hecate_sessions": hecate_sessions,
    }


def delivery_detail(*, stored: bool, changed: bool) -> str:
    mark = changed_mark(changed)
    return f"choice recorded; {mark}" if stored else f"no choice row; {mark}"


async def turn_changed(conn: Any, correlation_id: str) -> bool:
    """True when this turn started an idea, filled a card, or ended a project."""
    if await conn.fetchrow(TURN_CHANGED_IDEA_SQL, correlation_id):
        return True
    return bool(await conn.fetchrow(TURN_CHANGED_PROJECT_SQL, correlation_id))


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str,
          now: Optional[datetime] = None) -> Union[IntentionSourceV1, str]:
    if not event_ref.startswith(PREFIX):
        return f"not a choosing concern: {event_ref!r}"
    if row is None:
        return "the shelf cannot be read"
    ideas = list(row.get("ideas") or [])
    last_full = {str(i) for i in (row.get("last_shown_full") or [])}
    full, titles, _ids, _title_ids = shelf_lines(ideas, last_full=last_full)
    projects = list(row.get("projects") or [])
    notes = list(row.get("endings") or [])
    project_lines = [f"- {p.get('project_id')} {p.get('title')} ({p.get('status')})" for p in projects] or ["- (none)"]
    ending_lines = [f"- {n.get('project_id')}: {n.get('close_note')}" for n in notes if n.get("close_note")] or ["- (none)"]
    at = now or datetime.now(timezone.utc)
    raw_sessions = row.get("hecate_sessions")
    if isinstance(raw_sessions, list):
        parsed = [OrionProjectSessionV1.model_validate(s) for s in raw_sessions]
        hecate_line = (
            format_budget_line(compute_weekly_budget(parsed, now=at, cfg=load_config()))
            + " Do not start a session from this turn."
        )
    else:
        hecate_line = (
            "Hecate time left this week could not be read. The allowance is 3 sessions, "
            "3 hours each. Do not start a session from this turn."
        )
    prompt = (
        "I am choosing what project to work on. Nobody asked me to now.\n\n"
        "Ideas in full:\n" + ("\n".join(full) or "(none)") + "\n\n"
        "Ideas by title only:\n" + ("\n".join(titles) or "(none)") + "\n\n"
        "Active projects:\n" + "\n".join(project_lines) + "\n\n"
        "How past projects ended:\n" + "\n".join(ending_lines) + "\n\n"
        f"{hecate_line}\n\n"
        f"Why this choosing turn is happening: {why.strip() or '(no why)'}\n\n"
        "Answer with dig, not with a chat. One of: start an idea whose card is filled in "
        "(`dig project start <idea_id>`), fill a card (`dig project scope`), pause or drop or finish a project "
        "(`dig project end`), or choose nothing (`dig project choose --pick nothing --why \"...\"`). "
        "Then `dig project choose --pick <id|nothing> --why \"...\" --by prime|backstop --order <id,id>` "
        "records the order and the reason. "
        "Pass --by backstop only when the why above says the shelf has waited. Otherwise pass --by prime. "
        "A dropped project is not a failure. I do not ping anyone."
    )
    return IntentionSourceV1(
        source=SOURCE, horizon_at=order_horizon(now or datetime.now(timezone.utc)),
        prompt=prompt, route="notes_only", quote_ref=event_ref,
    )
