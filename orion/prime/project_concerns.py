"""Open the one Prime concern the project family may hold.

Projects and the choosing turn share one of Prime's slots (issue #4913). Up to three projects
can still be active. They take turns in that slot.

Pure. The tick in ``services/orion-mind/app/prime_loop.py`` reads active ``orion_project`` rows and calls
``open_missing_project_concerns``. The kill switch ``ORION_DIG_PROJECT_ENABLED`` is the caller's: this
function does not read the environment.

A concern stays one per ``project:<id>`` while it is held or waiting, including after it is graded.
Also blocked while an intention carry for that concern is still open (the carry turn settles the
concern before the step row is written; without this block the next tick would open another step).
When that concern has left both lists and no intention is open for it, the next call opens another
(a new id, because an ended id must not be reused). At most ``MAX_ACTIVE``
projects are considered. Seating uses ``seat_or_wait``, so a full concern list waits instead of
growing past ``MAX_CONCERNS``.

Until issue #4524, a project is skipped for the rest of the UTC day after one attempt.
A completed step counts (``last_step_closed_at``, the latest ``orion_project_step.closed_at``).
A settled or failed ``project_step`` intention counts too, even when no step row was written
(an empty harness reply). The caller passes those project ids as ``attempted_today``, from
``intentions.done``. A row with neither can still open.

An id names its project: its first 8 characters come from the project, its last 8 from the project and
the moment the concern opened (issue #5263). Before that, ids came from a fixed list per project, and an
id that had left the 20-entry concern record was handed out a second time. Prime refuses to take on an id
it already carried, so such a concern held a slot and never got a step. ``end_reused_id_concerns`` ends
one and the same tick opens its replacement.

A concern's text says so when the project's newest recorded review said stop (issue #5272). It blocks
nothing and closes nothing: Prime still chooses. The text is fixed when the concern opens, so a concern
already taken on keeps its words until it ends; the next one reads the new verdict.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Optional

from orion.dig.project import MAX_ACTIVE, newest_review_sql
from orion.prime.project_choice import (
    CHOICE_HALF, CHOICE_PREFIX, ChoiceOffer, family_holding, last_held, pick_ref,
)
from orion.prime.slots import known_ids, seat_or_wait
from orion.prime.state import (
    CONCERN_OUTCOME_DISPLACED_PREFIX, CONCERN_TEXT_CAP, PROJECT_EVENT_PREFIX, PrimeConcernV1, PrimeStateV1,
    close_concern, note_change, project_stop_note,
)

PREFIX = PROJECT_EVENT_PREFIX

# last_step_closed_at is the completed-step half of the daily cap (one attempt per project per UTC day, until
# issue #4524); a failed intention with no step row is the other half (``project_ids_attempted_today``).
# last_verdict is the newest recorded review, however old: a later step without a review does not clear it.
ACTIVE_PROJECTS_SQL = (
    "SELECT p.project_id, p.title, p.why, p.status, "
    "(SELECT MAX(s.closed_at) FROM orion_project_step s WHERE s.project_id = p.project_id) "
    "AS last_step_closed_at, "
    f"{newest_review_sql('review_verdict', 'p.project_id')} AS last_verdict, "
    f"{newest_review_sql('closed_at', 'p.project_id')} AS last_verdict_at "
    "FROM orion_project p "
    "WHERE p.status = 'active' ORDER BY p.active_slot NULLS LAST, p.opened_at ASC "
    "LIMIT 3"
)


def event_ref_for(project_id: str) -> str:
    return f"{PREFIX}{project_id}"


def _field(row: Any, name: str) -> Any:
    if isinstance(row, dict):
        return row.get(name)
    return getattr(row, name, None)


def concern_text(project_id: str, title: str, why: str, last_verdict: Any = None,
                 last_verdict_at: Any = None) -> str:
    """Title and why. A standing stop is said right after the title, so a cut text loses the why first. It has its
    date, because a stop stands until a newer review, however old it gets."""
    title_s = (title or "").strip() or project_id
    if last_verdict == "stop":
        at = _as_utc(last_verdict_at)
        note = project_stop_note(f"{at:%Y-%m-%d}" if at else "an unread date")
        title_s = title_s[:CONCERN_TEXT_CAP - len(note)] + note
    why_s = (why or "").strip()
    text = f"{title_s}: {why_s}" if why_s else title_s
    return text[:CONCERN_TEXT_CAP] or project_id


def _digest(raw: str, chars: int) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()[:chars]


def project_half(project_id: str) -> str:
    """The first 8 characters of every concern id of this project."""
    return _digest(event_ref_for(project_id), 8)


def concern_id_for(project_id: str, opened_at: datetime, taken: set[str]) -> str:
    """A new id for a concern that opens now: the project's half, then a half from the opening moment.

    ``taken`` is every id that must not come back: held, waiting, ended, and carried out.
    """
    seed = f"{event_ref_for(project_id)}@{opened_at.astimezone(timezone.utc).isoformat()}"
    n = 0
    while True:
        cid = project_half(project_id) + _digest(seed if n == 0 else f"{seed}#{n}", 8)
        if cid not in taken:
            return cid
        n += 1


def _blocking_refs(state: PrimeStateV1, *, open_event_refs: Optional[set[str]] = None) -> set[str]:
    refs = {c.event_ref for c in (*state.concerns, *state.waiting) if c.event_ref}
    if open_event_refs:
        refs |= {r for r in open_event_refs if r}
    return refs


def open_intention_project_refs(intentions: Any, state: PrimeStateV1) -> set[str]:
    """``project:<id>`` refs whose concern still has an open intention carry."""
    open_list = getattr(intentions, "open", None) or []
    by_id = {c.concern_id: c.event_ref for c in (*state.concerns, *state.waiting) if c.event_ref}
    # Settled concerns leave the lists; map from the intention's own event_ref when present.
    out: set[str] = set()
    for op in open_list:
        ref = str(getattr(op, "event_ref", None) or "").strip()
        if not ref:
            cid = str(getattr(op, "concern_id", "") or "")
            ref = str(by_id.get(cid) or "").strip()
        if ref.startswith(PREFIX):
            out.add(ref)
    return out


def _as_utc(raw: Any) -> Optional[datetime]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        closed = raw
    else:
        text = str(raw).strip()
        if not text:
            return None
        try:
            closed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if closed.tzinfo is None:
        return closed.replace(tzinfo=timezone.utc)
    return closed.astimezone(timezone.utc)


def _utc_day(now: datetime):
    return now.astimezone(timezone.utc).date() if now.tzinfo else now.date()


def _step_closed_today(row: Any, now: datetime) -> bool:
    """True when the latest step closed on ``now``'s UTC calendar day."""
    closed = _as_utc(_field(row, "last_step_closed_at"))
    if closed is None:
        return False
    return closed.date() == _utc_day(now)


def concern_ids_for(project_id: str) -> set[str]:
    """Every id the fixed list before issue #5263 could give this project. Read only, never minted.

    Delete this reader once no old id is left in ``intentions.done`` (the last 30).
    """
    ref = event_ref_for(project_id)
    ids = {
        hashlib.sha256((ref if n == 0 else f"{ref}#{n}").encode()).hexdigest()[:16]
        for n in range(64)
    }
    ids.add(hashlib.sha256(f"{ref}#overflow".encode()).hexdigest()[:16])
    return ids


def names_project(concern_id: str, project_id: str) -> bool:
    """Whether a concern id belongs to this project. ``intentions.done`` stores no project id."""
    return concern_id.startswith(project_half(project_id)) or concern_id in concern_ids_for(project_id)


def finished_ids(intentions: Any) -> dict[str, datetime]:
    """Concern id -> when its last run closed, from ``intentions.done``."""
    out: dict[str, datetime] = {}
    for item in getattr(intentions, "done", None) or []:
        cid = str(_field(item, "concern_id") or "").strip()
        closed = _as_utc(_field(item, "closed_at"))
        if cid and closed is not None and (cid not in out or closed > out[cid]):
            out[cid] = closed
    return out


def end_reused_id_concerns(state: PrimeStateV1, now: datetime, *, finished: dict[str, datetime],
                           open_ids: Optional[set[str]] = None) -> tuple[PrimeStateV1, list[str]]:
    """(state, ids ended). Ends a held or waiting project concern that was given an id already carried out.

    Such a concern opened after that run closed, and Prime refuses to take it on (issue #5263). It writes
    no finished intention, so it does not use up the project's attempt for the day.
    """
    ended: list[str] = []
    for c in (*state.concerns, *state.waiting):
        closed = finished.get(c.concern_id)
        if (closed is None or closed >= c.opened_at or c.concern_id in (open_ids or set())
                or not (c.event_ref or "").startswith(PREFIX)):
            continue
        note = (f"{CONCERN_OUTCOME_DISPLACED_PREFIX} its id was already carried out at {closed.strftime('%Y-%m-%d %H:%MZ')}, so it could "
                f"never be taken on; a fresh concern can open in its place")
        state = close_concern(state, c, end="displaced", now=now, note=note)
        state = state.model_copy(update={
            "concerns": [h for h in state.concerns if h.concern_id != c.concern_id],
            "waiting": [w for w in state.waiting if w.concern_id != c.concern_id]})
        state = note_change(state, f"a project concern I could not take on was ended ({note[len(CONCERN_OUTCOME_DISPLACED_PREFIX) + 1:]}): "
                                   f"{c.text[:100]!r}",
                            code="concern_displaced", ref=f"prime_concern:{c.concern_id}", at=now)
        ended.append(c.concern_id)
    return state, ended


def project_ids_attempted_today(intentions: Any, projects: Any, now: datetime) -> set[str]:
    """Project ids whose ``project_step`` intention closed on ``now``'s UTC day.

    Counts every outcome (carried, failed, let go, expired). A failed deliver writes
    no step row; this set is what still blocks a reopen that day. ``done`` keeps the
    last 30 intentions, so an attempt older than that window is not seen here.
    """
    done = getattr(intentions, "done", None) or []
    day = _utc_day(now)
    closed_ids: set[str] = set()
    for item in done:
        if str(_field(item, "source") or "") != "project_step":
            continue
        closed = _as_utc(_field(item, "closed_at"))
        if closed is None or closed.date() != day:
            continue
        cid = str(_field(item, "concern_id") or "").strip()
        if cid:
            closed_ids.add(cid)
    if not closed_ids:
        return set()
    out: set[str] = set()
    for row in projects or []:
        pid = str(_field(row, "project_id") or "").strip()
        if pid and any(names_project(cid, pid) for cid in closed_ids):
            out.add(pid)
    return out


# How a concern of this family ends when Orion had its turn with it. Not ``displaced`` (something else took its place) and not
# ``lapsed``.
_HAD_ITS_TURN = ("dropped", "faded", "settled")


def _ended_today(state: PrimeStateV1, now: datetime) -> list[str]:
    """Concern ids that ended on ``now``'s UTC day after Orion let them go, left them undecided, or had their answer."""
    return [r.concern_id for r in state.concern_record
            if r.end in _HAD_ITS_TURN and (_as_utc(r.closed_at) or now).date() == _utc_day(now)]


def _born(row: Any, now: datetime) -> datetime:
    at = _as_utc(_field(row, "opened_at"))
    return at or now


def choice_concern(offer: ChoiceOffer, now: datetime, taken: set[str]) -> PrimeConcernV1:
    """The choosing concern, seated or ordered directly. The id's first half is the family."""
    cid = CHOICE_HALF + _digest(f"{CHOICE_PREFIX}{offer.n}@{now.isoformat()}", 8)
    while cid in taken:
        cid = CHOICE_HALF + _digest(cid + "#", 8)
    text = offer.text[:CONCERN_TEXT_CAP] or "choose a project"
    return PrimeConcernV1(
        concern_id=cid, text=text, event_ref=f"{CHOICE_PREFIX}{offer.n}",
        opened_at=now, last_evidence_at=now)


def open_missing_project_concerns(state: PrimeStateV1, projects: Any, now: datetime,
                                  *, open_event_refs: Optional[set[str]] = None,
                                  attempted_today: Optional[set[str]] = None,
                                  used_ids: Optional[set[str]] = None,
                                  choice: Optional[ChoiceOffer] = None,
                                  ) -> tuple[PrimeStateV1, list[str]]:
    """(state, concern ids newly held or waiting).

    One concern for the whole family. Active projects and, when the caller passes ``choice``,
    the choosing turn compete for it. The one that has gone longest without holding it wins.
    A family concern already held or waiting keeps the slot: nothing else opens beside it.

    A project that already has a held or waiting concern on ``project:<id>``, or an open
    intention for that ref, is not a candidate. A project whose latest step closed today (UTC),
    or whose id is in ``attempted_today``, is also skipped (one attempt per project per day,
    until issue #4524). So is one whose concern Orion let go of today: opened again at once, the same way, a no would mean
    nothing. The same holds for the choosing turn. ``used_ids`` are ids already carried out.
    """
    if family_holding(state.concerns, state.waiting):
        return state, []
    ended_today = _ended_today(state, now)
    if any(cid.startswith(CHOICE_HALF) for cid in ended_today):
        choice = None
    seen: set[str] = set()
    chosen: list[tuple[str, str, str, Any]] = []
    for row in projects or []:
        if str(_field(row, "status") or "").strip() != "active":
            continue
        pid = str(_field(row, "project_id") or "").strip()
        if not pid or pid in seen:
            continue
        seen.add(pid)
        chosen.append((pid, str(_field(row, "title") or ""), str(_field(row, "why") or ""), row))
        if len(chosen) >= MAX_ACTIVE:
            break
    blocking = _blocking_refs(state, open_event_refs=open_event_refs)
    eligible: list[tuple[str, str, str, Any]] = []
    for pid, title, why, row in chosen:
        ref = event_ref_for(pid)
        if ref in blocking:
            continue
        if (_step_closed_today(row, now) or pid in (attempted_today or set())
                or any(names_project(cid, pid) for cid in ended_today)):
            continue
        eligible.append((pid, title, why, row))
    halves = {project_half(pid): event_ref_for(pid) for pid, _t, _w, _r in eligible}
    if choice is not None:
        halves[CHOICE_HALF] = CHOICE_PREFIX
    held = last_held(state.concern_record, halves)
    candidates: list[tuple[Optional[datetime], datetime, str]] = [
        (held.get(event_ref_for(pid)), _born(row, now), event_ref_for(pid))
        for pid, _title, _why, row in eligible
    ]
    if choice is not None:
        candidates.append((held.get(CHOICE_PREFIX), choice.born, CHOICE_PREFIX))
    winner = pick_ref(candidates)
    if winner is None:
        return state, []
    taken = known_ids(state) | (used_ids or set())
    if winner == CHOICE_PREFIX:
        assert choice is not None
        concern = choice_concern(choice, now, taken)
        cid, ref, text = concern.concern_id, concern.event_ref or "", concern.text
        line = f"ideas are waiting and a project slot is free: {text}"
        state, _seated = seat_or_wait(state, concern, now)
        if cid not in known_ids(state):
            return state, []
        state = note_change(state, line, code="project_choice", ref=ref, at=now)
        return state, [cid]
    pid, title, why, row = next(item for item in eligible if event_ref_for(item[0]) == winner)
    cid = concern_id_for(pid, now, taken)
    ref = winner
    text = concern_text(pid, title, why, _field(row, "last_verdict"), _field(row, "last_verdict_at"))
    line = f"a project of mine is waiting for a step: {text}"
    concern = PrimeConcernV1(
        concern_id=cid, text=text, event_ref=ref, opened_at=now, last_evidence_at=now)
    state, _seated = seat_or_wait(state, concern, now)
    if cid not in known_ids(state):
        return state, []
    state = note_change(state, line, code="project_step", ref=ref, at=now)
    return state, [cid]


__all__ = [
    "ACTIVE_PROJECTS_SQL", "PREFIX", "concern_id_for", "concern_ids_for", "concern_text",
    "end_reused_id_concerns", "event_ref_for", "finished_ids", "names_project", "project_half",
    "choice_concern", "open_intention_project_refs", "open_missing_project_concerns",
    "project_ids_attempted_today",
]
