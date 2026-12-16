"""What Juniper's chat tells Orion about a rest. Pure: no I/O, no clock of its own.

Two messages, both sent by her own Hub page through unified chat, so Orion answers them like any other turn:

- when she marks a host as resting, while Orion still has a model to answer with;
- when that host is back and settled, so Orion can look back on the rest. If it never shut down, that message says so.

The second is owed only for a rest whose first message was claimed (``after``). A wake that timed out owes nothing: that
is a fault, and the alarms are back.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from orion.rest_mode.state import LLM_HOST, RESTABLE_HOSTS, rest_windows, resting_hosts
from orion.schemas.rest_mode import RestModeStateV1, RestTransitionV1

REST_NOTE_WITHIN = timedelta(minutes=10)  # later than this, "I am about to shut it down" is no longer true
WAKE_NOTE_WITHIN = timedelta(hours=24)  # the Hub page may have been closed overnight

LOST = {
    "circe": "While it is off you have no model to think or chat with.",
    "hecate": "While it is off you cannot use deep thinking. Chat still works.",
}


@dataclass(frozen=True)
class RestNote:
    id: str  # the transition it speaks about
    host: str
    text: str
    after: Optional[str] = None  # the note that must have been sent before this one


def rest_text(host: str) -> str:
    return (f"I'm putting {host} to rest. {LOST[host]} Nothing counts its silence as a failure. "
            f"I'll wait for your answer before I shut it down: is there anything you want to finish "
            f"or keep in mind first?")


def wake_text(host: str, rested: timedelta) -> str:
    minutes = max(1, round(rested.total_seconds() / 60))
    span = f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"
    return (f"{host} is awake again after {span} of rest. Looking back on that stretch: what did you notice, and is "
            f"there anything that waited that you want to pick up now?")


def stayed_on_text(host: str) -> str:
    return f"{host} did not go to rest after all. It stayed on, so nothing you use there went away."


def _can_answer(state: RestModeStateV1, now: datetime) -> bool:
    """Does Orion have a model to answer with? A host only marked as resting still serves until it shuts down."""
    entry = state.hosts.get(LLM_HOST)
    if entry is not None and entry.status == "resting" and entry.quiet_at is None:
        return True
    if entry is not None and entry.by == "timeout" and now - entry.since <= WAKE_NOTE_WITHIN:
        return False  # it was asked to wake and never answered
    return LLM_HOST not in resting_hosts(state, now) and (entry is None or entry.status == "awake")


def notes_due(state: RestModeStateV1, now: datetime) -> list[RestNote]:
    if not _can_answer(state, now):
        return []
    out = []
    for host in RESTABLE_HOSTS:
        entry = state.hosts.get(host)
        windows = rest_windows(state, host)
        if entry is None or not windows:
            continue
        began, ended = windows[-1]
        rest_id = RestTransitionV1(host=host, from_status="awake", to_status="resting", at=began, by="juniper").transition_id
        if entry.status == "resting":
            if entry.by == "juniper" and entry.quiet_at is None and now - entry.since <= REST_NOTE_WITHIN:
                out.append(RestNote(rest_id, host, rest_text(host)))
        elif (entry.status == "awake" and entry.by == "heartbeat" and ended is not None
              and host not in resting_hosts(state, now) and now - entry.since <= WAKE_NOTE_WITHIN):
            wake_id = RestTransitionV1(host=host, from_status="resting", to_status="awake", at=ended, by="heartbeat").transition_id
            text = wake_text(host, ended - began) if entry.quiet_at is not None else stayed_on_text(host)
            out.append(RestNote(wake_id, host, text, after=rest_id))
    return out
