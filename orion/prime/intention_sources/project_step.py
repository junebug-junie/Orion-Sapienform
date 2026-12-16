"""Intention adapter for one project step (safe-sandbox Swing B slice 2).

A concern ``project:<project_id>`` becomes one ``intention.carry`` turn whose folder is that
project's workdir. The route is ``notes_only``: the step closes by a row in ``orion_project_step``,
not by a chat ping.

``fetch`` is the only I/O (one read of ``orion_project``). ``adapt`` refuses a missing, closed, or
non-active row. ``take_on_refusal`` stays None: those cases are visible only after the row is read.

After the carry turn, Hub or Prime (not this module) compares git HEAD before and after and calls
``orion.dig.project.close_project_step``. That write is the close.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Union

from orion.dig.project import ENABLED_ENV, ProjectError, assert_workdir_under_root, enabled, projects_root
from orion.prime.state import PROJECT_EVENT_PREFIX
from orion.schemas.intention import IntentionSourceV1, aware

PREFIX = PROJECT_EVENT_PREFIX
SOURCE = "project_step"
# One week from when the step is ORDERED. Counted from the project's opened_at, every project stopped getting
# steps a week after it opened (issue #5258). The project itself has no end date.
HORIZON_SEC = 7 * 24 * 3600


FETCH_SQL = """
SELECT p.project_id, p.title, p.why, p.status, p.workdir, p.opened_at, p.closed_at, p.last_step_corr,
       i.first_step, i.done_when, i.stop_when
FROM orion_project p LEFT JOIN orion_project_idea i ON i.idea_id = p.idea_id
WHERE p.project_id = $1
"""


def project_id(event_ref: str) -> str:
    return event_ref[len(PREFIX):] if event_ref.startswith(PREFIX) else ""


def horizon_from(opened_at: datetime) -> datetime:
    """How long Prime may hold the concern without taking it on (from the concern's own opening)."""
    return opened_at + timedelta(seconds=HORIZON_SEC)


def order_horizon(ordered_at: datetime) -> datetime:
    """The step's deadline, from the moment it is ordered."""
    return aware(ordered_at) + timedelta(seconds=HORIZON_SEC)


def take_on_refusal(_concern: Any) -> Optional[str]:
    """None. Closed and missing projects are refused in ``adapt``, once the row is read.

    Concern text is not scanned. A kill switch or a wall that is down is also an ``adapt``
    refusal (the switch) or left to the carry path (the wall): neither is a property of the
    concern text.
    """
    return None


async def fetch(conn: Any, event_ref: str) -> Optional[dict[str, Any]]:
    pid = project_id(event_ref)
    if not pid:
        return None
    row = await conn.fetchrow(FETCH_SQL, pid)
    return dict(row) if row is not None else None


def _opened(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return aware(value)
    if isinstance(value, str) and value.strip():
        try:
            return aware(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))
        except ValueError:
            return None
    return None


def _card_text(row: dict[str, Any]) -> str:
    """The scope card Orion wrote before the project started. Empty for a project that has none."""
    said = (("The first step I planned", "first_step"), ("It is done when", "done_when"), ("I stop if", "stop_when"))
    lines = [f"{label}: {text}" for label, key in said if (text := str(row.get(key) or "").strip())]
    return "What I wrote before it started:\n" + "\n".join(lines) + "\n" if lines else ""


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str,
          now: Optional[datetime] = None) -> Union[IntentionSourceV1, str]:
    """The carry turn's source, or a plain sentence Prime is shown. ``now``: when the step is ordered."""
    pid = project_id(event_ref)
    if not pid:
        return f"not a project concern: {event_ref!r}"
    if not enabled():
        return f"{ENABLED_ENV} is off; project steps are disabled"
    if row is None:
        return f"no project {pid}: the row cannot be read"
    status = str(row.get("status") or "").strip()
    if status == "closed" or row.get("closed_at"):
        return f"project {pid} is closed"
    if status != "active":
        return f"project {pid} is not active (status {status or 'unknown'})"
    opened = _opened(row.get("opened_at"))
    if opened is None:
        return f"project {pid} has no opened_at"
    workdir = str(row.get("workdir") or "").strip()
    if not workdir:
        return f"project {pid} has no workdir"
    try:
        assert_workdir_under_root(Path(workdir), projects_root())
    except ProjectError as exc:
        return str(exc)
    title = str(row.get("title") or "").strip() or pid
    why_text = str(row.get("why") or "").strip()
    prompt = (
        "I am taking one step on a project of mine. Nobody asked me to now: I chose to take it on.\n\n"
        f"Project {title} ({pid}).\n"
        f"Why this project exists: {why_text or '(no why recorded)'}\n"
        f"{_card_text(row)}"
        f"The folder for this step is {workdir}. This is a project step in that folder. "
        "Work only in that folder.\n\n"
        f"Why I took this step now: {why.strip() or '(no why)'}\n\n"
        "Do one real step of the work. If the folder changed, leave a commit. "
        "I do not ping anyone about this step."
    )
    return IntentionSourceV1(
        source=SOURCE,
        horizon_at=order_horizon(now or datetime.now(timezone.utc)),
        prompt=prompt,
        route="notes_only",
        workdir=workdir,
        quote_ref=f"orion_project:{pid}"[:300],
        retrieval_query=title[:1000],
        # The project's age, not the step's: it ranks the run in the body economy (#3640). Unchanged by #5258.
        promised_at=opened,
    )


__all__ = [
    "FETCH_SQL", "HORIZON_SEC", "PREFIX", "SOURCE", "adapt", "fetch", "horizon_from", "order_horizon",
    "project_id", "take_on_refusal",
]
