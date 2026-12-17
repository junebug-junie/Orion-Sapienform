"""Presence (OFF, PRESENT) and activation, worked out from what Prime's loop knows (issue #5156). Pure: no reads, no clock.

``step`` is called on every save, when an event arrives, and at both ends of a thought. It changes the stored value only when
something changed, and adds one event for each change.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional, Sequence

from orion.prime.handback import TurnSignalV1
from orion.prime.intention import PrimeIntentionsStateV1
from orion.prime.state import PrimeStateV1, new_id
from orion.schemas.agenda import THREAD_REF
from orion.schemas.presence import (RECENT_MAX, Activation, Presence, PresenceReason, PrimePresenceEventV1,
                                    PrimePresenceSwitchV1, PrimePresenceV1,
                                    UnreadEventV1, stale_after)

UNREAD_MAX = 50
BODY_HOLDS_DOWN = frozenset({"strained", "unknown"})  # a missing reading is not calm


def activation_of(*, thinking: bool, gathering: bool, body: str) -> Activation:
    """WAKE wins over all. A strained or unread body holds everything else at low_activity."""
    if thinking:
        return "wake"
    if gathering and body not in BODY_HOLDS_DOWN:
        return "gathering"
    return "low_activity"


def first(now: datetime, tick_sec: float) -> PrimePresenceV1:
    return _change(PrimePresenceV1(since=now, as_of=now, tick_sec=tick_sec, epoch=new_id()), now, "present", "low_activity", "first_start", None)


def _change(s: PrimePresenceV1, at: datetime, presence: Presence, activation: Activation, reason: PresenceReason,
            cause: Optional[str], **extra: object) -> PrimePresenceV1:
    event = PrimePresenceEventV1(event_id=f"presence:{new_id()}", epoch=s.epoch, seq=s.seq + 1, at=at, presence=presence,
                                 activation=activation, reason=reason, cause_ref=(cause or "")[:300] or None, **extra)
    return s.model_copy(update={"presence": presence, "activation": activation, "reason": reason, "cause_ref": event.cause_ref,
                                "since": at, "seq": event.seq, "recent": [*s.recent, event][-RECENT_MAX:]})


def back_after_gap(s: PrimePresenceV1, now: datetime) -> tuple[PrimePresenceV1, timedelta]:
    """Prime starts again. If it had not saved for 3 ticks, every reader took presence as OFF from that moment, so both ends
    are written now. Returns how long it was silent past that moment (zero when it was not)."""
    off_at = stale_after(s)
    if now <= off_at:
        return s, timedelta(0)
    if s.presence == "off":  # already OFF by the switch: the silence changed nothing for a reader
        return s, timedelta(0)
    s = _change(s, off_at, "off", "low_activity", "stopped_saving", None)
    return _change(s, now, "present", "low_activity", "saving_again", None), now - off_at


def arrived(s: PrimePresenceV1, ref: str, now: datetime) -> PrimePresenceV1:
    """A relevant event: unread until a tick has read the stored record behind it."""
    if any(u.ref == ref for u in s.unread):
        return s
    return s.model_copy(update={"unread": [*s.unread, UnreadEventV1(ref=ref[:300], at=now)][-UNREAD_MAX:]})


def read(s: PrimePresenceV1, prefix: str, started_at: datetime) -> PrimePresenceV1:
    """A read of the records behind ``prefix`` events that began at ``started_at`` worked. One that came later stays unread."""
    return s.model_copy(update={"unread": [u for u in s.unread if not (u.ref.startswith(prefix) and u.at <= started_at)]})


def step(s: PrimePresenceV1, now: datetime, *, off: bool, thought: Optional[str], body: str,
         switch: Optional[PrimePresenceSwitchV1] = None, ripe: Sequence[str] = ()) -> PrimePresenceV1:
    """The value now. ``ripe``: the ``thread:<id>`` refs of the threads that wait for a thought, the longest wait first; each holds
    "gathering" as an unread event does. ``thought``: the ref of the thought under way. A thought never changes presence. ``switch``: what the
    switch holds, so the row of a switch says what wrote it and why."""
    who = {"switched_by": switch.by, "switched_why": switch.why, "switched_at": switch.at} if switch is not None else {}
    had_body, s = s.body != "unknown", s.model_copy(update={"as_of": now, "body": body})
    if off:
        if s.presence == "off":
            return s
        return _change(s, now, "off", "low_activity", "switched_off", None, body=body, **who)
    act = activation_of(thinking=thought is not None, gathering=bool(s.unread or ripe), body=body)
    if s.presence == "off":
        return _change(s, now, "present", act, "switched_on", None, body=body, **who)
    if act == s.activation:
        if had_body == (body != "unknown"):
            return s
        # A reading that stops or comes back is written even when nothing else moved: a dead reading must not look like calm.
        return _change(s, now, "present", act, "body_unread" if had_body else "body_read", s.cause_ref, body=body)
    if act == "wake":
        why, cause = "thought_started", thought
    elif s.activation == "wake":
        why, cause = "thought_ended", ripe[0] if act == "gathering" and not s.unread else s.cause_ref
    elif act == "gathering":
        why = "body_clear" if s.reason in ("body_holds_down", "body_unread") else "event_arrived" if s.unread else "thread_ripe"
        cause = s.unread[0].ref if s.unread else ripe[0]
    else:
        held = "body_unread" if body == "unknown" else "body_holds_down"
        none_left = "threads_settled" if (s.cause_ref or "").startswith(THREAD_REF) else "events_read"
        why, cause = (held if s.unread or ripe else none_left), s.cause_ref
    return _change(s, now, "present", act, why, cause, body=body)


def off_since(s: PrimePresenceV1) -> Optional[datetime]:
    return s.since if s.presence == "off" else None


def stop_clocks(state: PrimeStateV1, paused_from: datetime, now: datetime) -> PrimeStateV1:
    """Expiry clocks stop while presence is OFF: every time a held or waiting concern expires by moves forward by the pause.
    A time inside the pause moves to now. Not moved: a question's age (its run goes on in Hub while Prime is off) and a day
    letter's deadline (Hub's run has the same one)."""
    pause = now - paused_from
    if pause <= timedelta(0):
        return state

    def on(t: Optional[datetime]) -> Optional[datetime]:
        return None if t is None else (t + pause if t <= paused_from else max(t, now))

    def moved(c):
        return c.model_copy(update={k: on(getattr(c, k)) for k in ("opened_at", "last_evidence_at", "act_opened_at")})

    return state.model_copy(update={"concerns": [moved(c) for c in state.concerns],
                                    "waiting": [moved(c) for c in state.waiting]})


def stop_intention_clocks(intentions: PrimeIntentionsStateV1, paused_from: datetime, now: datetime) -> PrimeIntentionsStateV1:
    """The same for what Prime took on: "not before" and the horizon move forward by the pause."""
    pause = now - paused_from
    if pause <= timedelta(0):
        return intentions
    return intentions.model_copy(update={"open": [o.model_copy(update={
        "not_before": o.not_before + pause if o.not_before else None, "horizon_at": o.horizon_at + pause})
        for o in intentions.open]})


def keep_heard(inbox: list[TurnSignalV1], held_ids: set[str], cap: int) -> list[TurnSignalV1]:
    """Turns heard while Prime is OFF wait to be folded until it is back. Over ``cap``, the oldest turns that made or kept no
    promise and are about nothing Prime holds go first."""
    if len(inbox) <= cap:
        return inbox
    matters = {s.correlation_id for s in inbox if s.promise_indices or s.promises_kept or held_ids & set(s.prompt_concern_ids)}
    spare = len(inbox) - cap
    out = []
    for s in inbox:
        if spare > 0 and s.correlation_id not in matters:
            spare -= 1
            continue
        out.append(s)
    return out[-cap:]


__all__ = ["keep_heard", "stop_intention_clocks", "BODY_HOLDS_DOWN", "UNREAD_MAX", "activation_of", "arrived", "back_after_gap", "first", "off_since", "read", "step",
           "stop_clocks"]
