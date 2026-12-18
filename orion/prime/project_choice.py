"""When the one project slot holds a project, and when it holds the choosing turn.

Spec sections 1 to 3 and 6 (docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md)
and the slot Juniper set (issue #4913): projects and the choice share 1 of Prime's 3 slots. Up to 3 projects
can still be active. They take turns in that one slot. The one that has gone longest without holding it goes
next. One Prime left alone counts as having held it.

Pure. The tick reads the shelf and saves the clock. Nothing here opens a socket.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

CHOICE_PREFIX = "project_choice:"
CHOICE_KEY = "orion:prime:project_choice"
QUIET = timedelta(days=7)
BACKSTOP_AFTER = timedelta(days=7)
IDLE_BACKSTOPS_STOP = 3
# Never held sorts before any real close, so it has waited the longest.
NEVER = datetime(1970, 1, 1, tzinfo=timezone.utc)
CHOICE_HALF = hashlib.sha256(b"project_choice:").hexdigest()[:8]

IDEAS_SQL = (
    "SELECT idea_id, title, why, from_want_id, created_at, first_step, done_when, stop_when, needs_hecate "
    "FROM orion_project_idea WHERE started_project_id IS NULL ORDER BY created_at ASC"
)


class ChoiceOffer(BaseModel):
    """One choosing concern the tick may seat. Built only when the trigger is true."""

    model_config = ConfigDict(extra="forbid")

    n: int = Field(ge=1)
    idea_n: int = Field(ge=1)
    born: AwareDatetime
    text: str


class ChoiceClockV1(BaseModel):
    """The choosing clock, in its own Redis key, so it is not a field of Prime's state."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "prime.project_choice.v1"
    trigger_since: Optional[AwareDatetime] = None
    quiet_until: Optional[AwareDatetime] = None
    nothing_at: Optional[AwareDatetime] = None
    active_at_nothing: Optional[int] = None
    idle_backstops: int = 0
    backstop_stopped: bool = False
    turn_open: bool = False
    choice_n: int = 0
    backstop_said_at: Optional[AwareDatetime] = None


def is_choice_ref(ref: Optional[str]) -> bool:
    return bool(ref) and ref.startswith(CHOICE_PREFIX)


def is_project_ref(ref: Optional[str]) -> bool:
    """A project concern. ``project_choice:`` does not start with ``project:``."""
    return bool(ref) and ref.startswith("project:")


def family_ref(ref: Optional[str]) -> bool:
    return is_project_ref(ref) or is_choice_ref(ref)


def slot_free(active_n: int, *, max_active: int = 3) -> bool:
    """A free active-project slot: room to start another project. Not Prime's concern slot."""
    return active_n < max_active


def trigger_on(active_n: int, idea_n: int, *, quiet_until: Optional[datetime], now: datetime,
               max_active: int = 3) -> bool:
    """A free project slot and at least one idea, and the 7-day quiet after choosing nothing is over."""
    if idea_n < 1 or not slot_free(active_n, max_active=max_active):
        return False
    return quiet_until is None or now >= quiet_until


def quiet_after(at: datetime, *, newest_idea_at: Optional[datetime], active_then: int,
                active_now: int) -> Optional[datetime]:
    """Seven days, unless a newer idea arrived or an active project ended (a slot opened)."""
    if newest_idea_at is not None and newest_idea_at > at:
        return None
    if active_now < active_then:
        return None
    return at + QUIET


def backstop_due(clock: ChoiceClockV1, now: datetime) -> bool:
    """The trigger has been true for 7 days, no choosing turn is open, and 3 idle backstops have not stacked."""
    if clock.turn_open or clock.backstop_stopped or clock.idle_backstops >= IDLE_BACKSTOPS_STOP:
        return False
    if clock.trigger_since is None:
        return False
    return now - clock.trigger_since >= BACKSTOP_AFTER


def advance(clock: ChoiceClockV1, now: datetime, *, active_n: int, idea_n: int,
            newest_idea_at: Optional[datetime]) -> tuple[ChoiceClockV1, bool]:
    """The clock for this tick, and whether the tick should order the backstop turn."""
    quiet = clock.quiet_until
    if clock.nothing_at is not None and clock.active_at_nothing is not None:
        quiet = quiet_after(clock.nothing_at, newest_idea_at=newest_idea_at,
                            active_then=clock.active_at_nothing, active_now=active_n)
    stopped = clock.backstop_stopped
    idle = clock.idle_backstops
    if stopped and newest_idea_at is not None and (
            clock.nothing_at is None or newest_idea_at > clock.nothing_at):
        stopped = False
        idle = 0
    on = trigger_on(active_n, idea_n, quiet_until=quiet, now=now)
    since = clock.trigger_since
    if not on:
        since = None
    elif since is None:
        since = now
    nxt = clock.model_copy(update={
        "trigger_since": since, "quiet_until": quiet, "backstop_stopped": stopped, "idle_backstops": idle,
    })
    return nxt, backstop_due(nxt, now)


def note_turn_opened(clock: ChoiceClockV1, now: datetime) -> ChoiceClockV1:
    """A choosing turn was ordered. The 7-day wait starts again, and a second one does not open beside it."""
    return clock.model_copy(update={"turn_open": True, "trigger_since": now})


def changed_mark(changed: bool) -> str:
    """The token Hub puts in the delivery note. The clock reads this, not the turn's words."""
    return "changed=1" if changed else "changed=0"


def note_says_changed(note: str) -> bool:
    return "changed=1" in (note or "")


def close_from_note(clock: ChoiceClockV1, *, note: str, thought_id: str, active_n: int,
                    at: datetime) -> ChoiceClockV1:
    """The tick's own record of who started the turn. ``thought_id`` backstop is the backstop."""
    started_by = "backstop" if thought_id == "backstop" else "prime"
    return note_turn_closed(
        clock, started_by=started_by, changed=note_says_changed(note), at=at, active_n=active_n)


def note_turn_closed(clock: ChoiceClockV1, *, started_by: str, changed: bool, at: datetime,
                     active_n: int) -> ChoiceClockV1:
    """What the rows changed, not what the turn said. Nothing from a backstop counts toward the stop."""
    idle = clock.idle_backstops
    stopped = clock.backstop_stopped
    quiet = clock.quiet_until
    nothing_at = clock.nothing_at
    active_at = clock.active_at_nothing
    if not changed and started_by == "backstop":
        idle += 1
        if idle >= IDLE_BACKSTOPS_STOP:
            stopped = True
    elif changed:
        idle = 0
        stopped = False
    if not changed:
        nothing_at = at
        active_at = active_n
        quiet = at + QUIET
    return clock.model_copy(update={
        "turn_open": False, "idle_backstops": idle, "backstop_stopped": stopped,
        "quiet_until": quiet, "nothing_at": nothing_at, "active_at_nothing": active_at,
    })


def family_holding(concerns: Any, waiting: Any) -> bool:
    return any(family_ref(getattr(c, "event_ref", None)) for c in (*concerns, *waiting))


def last_held(records: Any, ref_by_half: dict[str, str]) -> dict[str, datetime]:
    """The latest close of each family ref. A record whose id half we know is a hold, including one left alone."""
    out: dict[str, datetime] = {}
    for rec in records or []:
        cid = str(getattr(rec, "concern_id", "") or "")
        ref = ref_by_half.get(cid[:8])
        closed = getattr(rec, "closed_at", None)
        if ref is None or closed is None:
            continue
        prev = out.get(ref)
        if prev is None or closed > prev:
            out[ref] = closed
    return out


def pick_ref(candidates: list[tuple[Optional[datetime], datetime, str]]) -> Optional[str]:
    """(last held or never, born, ref). The longest wait wins. A tie goes to the earlier birth, then the ref."""
    if not candidates:
        return None
    _held, _born, ref = min(candidates, key=lambda c: (c[0] or NEVER, c[1], c[2]))
    return ref
