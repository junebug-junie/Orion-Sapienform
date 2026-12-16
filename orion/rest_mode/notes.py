"""What Juniper's chat tells Orion about a rest. Pure: no I/O, no clock of its own.

Two messages, both sent by her own Hub page through unified chat, so Orion answers them like any other turn:

- when she marks a host as resting, while Orion still has a model to answer with;
- when that host is back and settled, so Orion can look back on the rest. If it never shut down, that message says so.

A real rest owes its wake message whether or not the first one was sent. "It stayed on" is owed only when the first one
was (``after``): nobody was told otherwise. A wake that timed out owes nothing: that is a fault, and the alarms are back.

Her page sends them, but she did not type them. Each text opens by saying so, and the turn is stored under SOURCE, not
under the source of her typed chat.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional

from orion.rest_mode.state import LLM_HOST, RESTABLE_HOSTS, rest_windows, resting_hosts
from orion.schemas.rest_mode import RestModeStateV1, RestTransitionV1

SOURCE = "hub_rest_note"  # chat_history_log.source of these turns
PRESSED = "(Sent by the Rest button, not typed.) "
REST_NOTE_WITHIN = timedelta(minutes=10)  # later than this, "I am about to shut it down" is no longer true
WAKE_NOTE_WITHIN = timedelta(hours=24)  # the Hub page may have been closed overnight

LOST = {
    "circe": "While it is off you have no model for ordinary chat. A deep thinker turn may still run if hecate is awake.",
    "hecate": "While it is off you cannot use deep thinking. Chat still works.",
}


def note_meta(payload: Mapping[str, Any]) -> Optional[dict[str, str]]:
    """client_meta for the chat row of a rest note, None for any other turn. The id joins the row to the timeline:
    temporal_self_event.event_id = "rest_transition:" + rest_transition_id."""
    note_id = payload.get("rest_note_id")
    if payload.get("chat_history_source") != SOURCE or not isinstance(note_id, str) or not note_id:
        return None
    return {"rest_transition_id": note_id[:120]}


@dataclass(frozen=True)
class RestNote:
    id: str  # the transition it speaks about
    host: str
    text: str
    after: Optional[str] = None  # the note that must have been sent before this one
    rested: Optional[tuple[datetime, datetime]] = None  # a wake note's time off: the sender adds pool_text for it


def rest_text(host: str) -> str:
    return (f"{PRESSED}I'm putting {host} to rest. {LOST[host]} Nothing counts its silence as a failure. "
            f"I'll wait for your answer before I shut it down: is there anything you want to finish "
            f"or keep in mind first?")


def wake_text(host: str, rested: timedelta) -> str:
    minutes = max(1, round(rested.total_seconds() / 60))
    span = f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"
    return f"{PRESSED}{host} is awake again after {span} of rest."


def pool_text(pool: Optional[Mapping[str, Mapping[str, int]]]) -> str:
    """The facts a wake note carries: what the GPU pool ran ("granted") and refused ("unavailable") while the host was
    off, by kind. It claims a blank only when nothing ran. None: the counts could not be read, and it says that."""
    def kinds(event: str) -> str:
        return ", ".join(f"{n} {kind}" for kind, n in sorted((pool or {}).get(event, {}).items()))

    if pool is None:
        what = "The Hub could not read how much model work ran or was refused while it was off."
    else:
        ran, refused = kinds("granted"), kinds("unavailable")
        what = (f"While it was off the GPU pool ran these model requests: {ran}." if ran else
                "While it was off the GPU pool ran no model request, so there is nothing you should have noticed.")
        what += (f" It refused these because a machine was resting: {refused}." if refused else
                 " It refused none because of the rest.")
    return f"{what} Is there anything you want to pick up now? Nothing is a fine answer."


def stayed_on_text(host: str) -> str:
    return f"{PRESSED}{host} did not go to rest after all. It stayed on, so nothing you use there went away."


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
            if entry.quiet_at is not None:
                out.append(RestNote(wake_id, host, wake_text(host, ended - began), rested=(entry.quiet_at, ended)))
            else:
                out.append(RestNote(wake_id, host, stayed_on_text(host), after=rest_id))
    return out
