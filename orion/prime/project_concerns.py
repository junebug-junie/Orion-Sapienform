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

A project is skipped once it has used ``attempts_per_day`` attempts on the UTC day (issue #4524
asked for that number; Prime's setting ``PRIME_PROJECT_ATTEMPTS_PER_DAY`` ships at 2, this module's
own default stays 1, so a caller that never reads a setting keeps the old pace). Three lanes record an attempt, and the count used is the
LARGEST of them, never the sum -- a step row and the intention that wrote it are one attempt:

1. step rows closed today (``recent_step_closed_at``: this project's newest ``STEP_WINDOW`` closes,
   falling back to ``last_step_closed_at`` when the read has no array, where it can report only 0 or 1).
   A step row is any lane's work on the project, not only a concern Prime took on: issue #4524 asks how
   many steps a project took in a day, and every step row is written through one store
   (``orion/dig/project.py``, which Hub's project routes and the dig tool both use). So a step closed
   from a turn, or from ``orion.dig project``, uses one of the same attempts;
2. finished ``project_step`` intentions closed today, whatever their outcome, so an empty harness
   reply with no step row still counts -- the caller passes those counts from ``intentions.done``;
3. project concerns that got their answer today (ended ``settled`` in ``concern_record``).

A concern Prime let go of today (``dropped`` or ``faded``) is not an attempt and blocks the rest of
the day whatever the cap: opened again at once, the same way, a no would mean nothing.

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

# The daily cap counts attempts, not "has it run today". ``recent_step_closed_at`` is the step lane: the
# newest STEP_WINDOW closes, so the count is exact up to STEP_WINDOW attempts in a day and understates
# beyond it (a setting above STEP_WINDOW is refused in ``attempts_per_day``, so it cannot happen live).
# A row without that column (the bare read in prime_loop, or an older caller) falls back to
# ``last_step_closed_at``, which can report at most one attempt. last_verdict is the newest recorded
# review, however old: a later step without a review does not clear it.
STEP_WINDOW = 6
# What ``attempts_per_day`` may be set to at most: past the step lane's window the count is not exact.
MAX_ATTEMPTS_PER_DAY = STEP_WINDOW
# This module's own default: the pace before issue #4524, for a caller that passes nothing.
DEFAULT_ATTEMPTS_PER_DAY = 1

ACTIVE_PROJECTS_SQL = (
    "SELECT p.project_id, p.title, p.why, p.status, "
    "(SELECT MAX(s.closed_at) FROM orion_project_step s WHERE s.project_id = p.project_id) "
    "AS last_step_closed_at, "
    f"(SELECT (array_agg(s.closed_at ORDER BY s.closed_at DESC))[1:{STEP_WINDOW}] "
    "FROM orion_project_step s WHERE s.project_id = p.project_id AND s.closed_at IS NOT NULL) "
    "AS recent_step_closed_at, "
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


def _times(raw: Any) -> list[Any]:
    """An array column as a list. psycopg2 hands back a list; a text dump gives ``{a,b}``."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        return [part.strip().strip('"') for part in inner.split(",")] if inner else []
    return [text]


def steps_closed_today(row: Any, now: datetime) -> int:
    """How many of this project's steps closed on ``now``'s UTC calendar day.

    Reads the newest ``STEP_WINDOW`` closes (``recent_step_closed_at``), so the count is exact up to
    ``STEP_WINDOW``. The live read carries that array: ``_fetch_active_projects`` runs
    ``ACTIVE_PROJECTS_SQL`` and only falls back to the bare read when the whole ``orion_project_step``
    relation is missing -- and that fallback selects no step columns at all, so there the step lane
    reports 0 and the intention and settled lanes carry the cap alone. With an array absent but a
    ``last_step_closed_at`` present (a hand-built row) this reports only 0 or 1. The array is
    newest-first, so a first entry outside the day means no step closed today either way.
    """
    times = _times(_field(row, "recent_step_closed_at"))
    if not times:
        return 1 if _step_closed_today(row, now) else 0
    day = _utc_day(now)
    return sum(1 for raw in times if (closed := _as_utc(raw)) is not None and closed.date() == day)


def _attempts_cap(raw: Any) -> int:
    """The cap as an int in 1..MAX_ATTEMPTS_PER_DAY. Unset, unread or out of range falls back."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = DEFAULT_ATTEMPTS_PER_DAY
    return max(1, min(MAX_ATTEMPTS_PER_DAY, value))


def _attempt_counts(value: Any) -> dict[str, int]:
    """Per-project attempt counts. A plain set of ids (an older caller) counts as one attempt each."""
    if not value:
        return {}
    if isinstance(value, dict):
        return {str(k): max(0, int(v or 0)) for k, v in value.items()}
    try:
        from collections.abc import Mapping
    except ImportError:  # pragma: no cover - stdlib
        Mapping = dict  # type: ignore[assignment]
    if isinstance(value, Mapping):
        return {str(k): max(0, int(v or 0)) for k, v in value.items()}
    return {str(pid): 1 for pid in value}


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


def project_attempts_today(intentions: Any, projects: Any, now: datetime) -> dict[str, int]:
    """project id -> how many of its ``project_step`` intentions closed on ``now``'s UTC day.

    Counts every outcome (carried, failed, let go, expired). A failed deliver writes
    no step row; these counts are what still block a reopen that day. ``done`` keeps the
    last 30 intentions, so an attempt older than that window is not seen here.
    """
    done = getattr(intentions, "done", None) or []
    day = _utc_day(now)
    # Distinct concern ids: one concern is one attempt, however many rows its own retry left in ``done``
    # (a refused carry and the carry that followed it share a ``concern_id``, and ``done`` keeps both).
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
        return {}
    out: dict[str, int] = {}
    for row in projects or []:
        pid = str(_field(row, "project_id") or "").strip()
        if not pid:
            continue
        hits = sum(1 for cid in closed_ids if names_project(cid, pid))
        if hits:
            out[pid] = hits
    return out


# How a concern of this family ends when Orion had its turn with it. Not ``displaced`` (something else took its place) and not
# ``lapsed``.
_HAD_ITS_TURN = ("dropped", "faded", "settled")
# Of those, the ends that mean Orion got its answer: that attempt is spent.
_ANSWERED = ("settled",)
# And the ends that mean Prime let it go or could not decide: no answer, so the day is closed to it.
_DECLINED = ("dropped", "faded")


def _ended_today(state: PrimeStateV1, now: datetime) -> tuple[list[str], list[str]]:
    """(answered ids, declined ids) among concerns that ended on ``now``'s UTC day.

    ``answered`` is one whose run got its answer (``settled``): it counts as an attempt.
    ``declined`` is one Prime let go of (``dropped`` or ``faded``): it is not an attempt, and it
    blocks the rest of the day at any cap.
    """
    answered: list[str] = []
    declined: list[str] = []
    for r in state.concern_record:
        if r.end not in _HAD_ITS_TURN or (_as_utc(r.closed_at) or now).date() != _utc_day(now):
            continue
        (answered if r.end in _ANSWERED else declined).append(r.concern_id)
    return answered, declined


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
                                  attempts_today: Optional[Any] = None,
                                  attempts_per_day: Optional[int] = None,
                                  used_ids: Optional[set[str]] = None,
                                  choice: Optional[ChoiceOffer] = None,
                                  ) -> tuple[PrimeStateV1, list[str]]:
    """(state, concern ids newly held or waiting).

    One concern for the whole family. Active projects and, when the caller passes ``choice``,
    the choosing turn compete for it. The one that has gone longest without holding it wins.
    A family concern already held or waiting keeps the slot: nothing else opens beside it.

    A project that already has a held or waiting concern on ``project:<id>``, or an open
    intention for that ref, is not a candidate. Neither is one that has used up its
    ``attempts_per_day`` attempts on ``now``'s UTC day (issue #4524; unset means this module's
    own default, 1 -- the pace before the cap was a number). The count for a project is the
    LARGEST of its step rows closed today, the finished ``project_step`` intentions closed today
    (``attempts_today``: per-project counts, or a plain set of ids for an older caller, which
    counts as one each), and its concerns that got their answer today -- never the sum, because a
    step row and the intention that wrote it are one attempt. A project whose concern Prime let go
    of today (``dropped`` or ``faded``) is skipped whatever the cap: opened again at once, the same
    way, a no would mean nothing. The same holds for the choosing turn. ``used_ids`` are ids already
    carried out.
    """
    if family_holding(state.concerns, state.waiting):
        return state, []
    cap = _attempts_cap(attempts_per_day)
    counts = _attempt_counts(attempts_today)
    answered_today, declined_today = _ended_today(state, now)
    if any(cid.startswith(CHOICE_HALF) for cid in (*answered_today, *declined_today)):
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
        used = max(steps_closed_today(row, now), counts.get(pid, 0),
                   sum(1 for cid in answered_today if names_project(cid, pid)))
        if used >= cap or any(names_project(cid, pid) for cid in declined_today):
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
    "ACTIVE_PROJECTS_SQL", "DEFAULT_ATTEMPTS_PER_DAY", "MAX_ATTEMPTS_PER_DAY", "PREFIX",
    "STEP_WINDOW", "choice_concern", "concern_id_for", "concern_ids_for", "concern_text",
    "end_reused_id_concerns", "event_ref_for", "finished_ids", "names_project", "project_half",
    "open_intention_project_refs", "open_missing_project_concerns", "project_attempts_today",
    "steps_closed_today",
]
