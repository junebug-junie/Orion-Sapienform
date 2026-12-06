"""Open one Prime concern per active project that does not already have one.

Pure. The tick in ``services/orion-mind/app/prime_loop.py`` reads active ``orion_project`` rows and calls
``open_missing_project_concerns``. The kill switch ``ORION_DIG_PROJECT_ENABLED`` is the caller's: this
function does not read the environment.

A concern stays one per ``project:<id>`` while it is held or waiting, including after it is graded.
When that concern has left both lists, the next call opens another (a new id, because the ended id is
in the record and must not be reused). At most ``MAX_ACTIVE`` projects are considered. Seating uses
``seat_or_wait``, so a full concern list waits instead of growing past ``MAX_CONCERNS``.
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from orion.dig.project import MAX_ACTIVE
from orion.prime.slots import known_ids, seat_or_wait
from orion.prime.state import CONCERN_TEXT_CAP, PrimeConcernV1, PrimeStateV1, note_change

PREFIX = "project:"


def event_ref_for(project_id: str) -> str:
    return f"{PREFIX}{project_id}"


def _field(row: Any, name: str) -> Any:
    if isinstance(row, dict):
        return row.get(name)
    return getattr(row, name, None)


def concern_text(project_id: str, title: str, why: str) -> str:
    title_s = (title or "").strip() or project_id
    why_s = (why or "").strip()
    text = f"{title_s}: {why_s}" if why_s else title_s
    return text[:CONCERN_TEXT_CAP] or project_id


def concern_id_for(project_id: str, taken: set[str]) -> str:
    """A stable id for the first open, then a new one each time that id has already ended."""
    ref = event_ref_for(project_id)
    for n in range(64):
        raw = ref if n == 0 else f"{ref}#{n}"
        cid = hashlib.sha256(raw.encode()).hexdigest()[:16]
        if cid not in taken:
            return cid
    return hashlib.sha256(f"{ref}#overflow".encode()).hexdigest()[:16]


def _blocking_refs(state: PrimeStateV1) -> set[str]:
    return {c.event_ref for c in (*state.concerns, *state.waiting) if c.event_ref}


def open_missing_project_concerns(state: PrimeStateV1, projects: Any, now: datetime,
                                  ) -> tuple[PrimeStateV1, list[str]]:
    """(state, concern ids newly held or waiting).

    ``projects`` is active rows (dicts or objects with project_id, title, why, status). Non-active
    rows are skipped. One concern per project id. A project that already has a held or waiting
    concern on ``project:<id>`` is skipped.
    """
    seen: set[str] = set()
    chosen: list[tuple[str, str, str]] = []
    for row in projects or []:
        if str(_field(row, "status") or "").strip() != "active":
            continue
        pid = str(_field(row, "project_id") or "").strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        chosen.append((pid, str(_field(row, "title") or ""), str(_field(row, "why") or "")))
        if len(chosen) >= MAX_ACTIVE:
            break
    blocking = _blocking_refs(state)
    added: list[str] = []
    for pid, title, why in chosen:
        ref = event_ref_for(pid)
        if ref in blocking:
            continue
        cid = concern_id_for(pid, known_ids(state))
        text = concern_text(pid, title, why)
        concern = PrimeConcernV1(
            concern_id=cid, text=text, event_ref=ref, opened_at=now, last_evidence_at=now)
        state, _seated = seat_or_wait(state, concern, now)
        if cid not in known_ids(state):
            continue
        added.append(cid)
        blocking.add(ref)
        state = note_change(state, f"a project of mine is waiting for a step: {text}")
    return state, added


__all__ = [
    "PREFIX", "concern_id_for", "concern_text", "event_ref_for", "open_missing_project_concerns",
]
