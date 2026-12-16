"""Prime's presence and activation, as other processes read them (issue #5156, docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md section 1).

The stored names: RESTING is ``low_activity`` (``resting`` means a powered-off host), AROUSED is ``gathering`` (the body already
has an arousal, which is a different quantity). One writer per key: orion-mind writes PRIME_PRESENCE_KEY, Hub the switch.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

PRIME_PRESENCE_KEY = "orion:prime:presence:latest"
PRIME_PRESENCE_SWITCH_KEY = "orion:prime:presence:switch"
PRIME_PRESENCE_CHANNEL = "orion:prime:presence"
PRIME_PRESENCE_EVENT_KIND = "prime.presence.event.v1"
TEMPORAL_SURPRISE_CHANNEL = "orion:temporal_self:surprise"
TEMPORAL_SURPRISE_KIND = "temporal_self.surprise.v1"

# Prime's state is too old to trust when it has not been saved for this many ticks: presence then counts as OFF.
STALE_TICKS = 3
# Changes kept beside the current value until orion-durable-runs has stored them (it looks once a minute).
RECENT_MAX = 200

Presence = Literal["off", "present"]
Activation = Literal["low_activity", "gathering", "wake", "deep_work"]
PresenceReason = Literal[
    "first_start", "switched_off", "switched_on",
    "stopped_saving", "saving_again",       # no save for STALE_TICKS; both rows are written when Prime is back
    "event_arrived", "events_read", "thought_started", "thought_ended",
    "body_holds_down", "body_clear",
]


class PrimePresenceEventV1(BaseModel):
    """One change of presence or activation. ``seq`` counts up by one, so a missing row shows."""

    model_config = ConfigDict(extra="ignore")

    schema_version: Literal["prime.presence.event.v1"] = PRIME_PRESENCE_EVENT_KIND
    event_id: str = Field(min_length=1, max_length=80)
    seq: int = Field(ge=1)
    at: AwareDatetime
    presence: Presence
    activation: Activation
    reason: PresenceReason
    cause_ref: Optional[str] = Field(default=None, max_length=300)  # the stored record behind it


class UnreadEventV1(BaseModel):
    """A relevant event no tick has read the stored record of yet."""

    model_config = ConfigDict(extra="ignore")

    ref: str = Field(min_length=1, max_length=300)
    at: AwareDatetime


class PrimePresenceV1(BaseModel):
    """The current value (PRIME_PRESENCE_KEY). Read it through ``presence_now``: an old ``as_of`` means OFF."""

    model_config = ConfigDict(extra="ignore")

    schema_version: Literal["prime.presence.v1"] = "prime.presence.v1"
    presence: Presence = "present"
    activation: Activation = "low_activity"
    reason: PresenceReason = "first_start"
    cause_ref: Optional[str] = None
    since: AwareDatetime
    as_of: AwareDatetime                    # the last save
    tick_sec: float = Field(gt=0)
    seq: int = Field(default=0, ge=0)
    unread: list[UnreadEventV1] = Field(default_factory=list)
    recent: list[PrimePresenceEventV1] = Field(default_factory=list)


class PrimePresenceSwitchV1(BaseModel):
    """The OFF switch Juniper holds (PRIME_PRESENCE_SWITCH_KEY). No key: never switched off."""

    model_config = ConfigDict(extra="ignore")

    off: bool
    at: AwareDatetime
    by: str = Field(default="juniper", max_length=40)


class TemporalSurpriseV1(BaseModel):
    """A commit of the chronicle stored surprises that Prime's hunger would count. Sent once, after the commit. A nudge: the
    rows are the truth."""

    model_config = ConfigDict(extra="ignore")

    schema_version: Literal["temporal_self.surprise.v1"] = TEMPORAL_SURPRISE_KIND
    event_ids: list[str] = Field(min_length=1, max_length=20)
    committed_at: AwareDatetime


def stale_after(state: PrimePresenceV1) -> datetime:
    return state.as_of + timedelta(seconds=STALE_TICKS * state.tick_sec)


def presence_now(state: Optional[PrimePresenceV1], now: datetime) -> tuple[Presence, Activation, str]:
    """(presence, activation, why) as a reader must take it. Nothing stored, or no save for 3 ticks: OFF."""
    if state is None:
        return "off", "low_activity", "not_stored"
    if now > stale_after(state):
        return "off", "low_activity", "stale"
    return state.presence, state.activation, state.reason


def parse_presence(raw: object) -> Optional[PrimePresenceV1]:
    if not raw:
        return None
    try:
        return PrimePresenceV1.model_validate_json(raw)
    except ValueError:
        return None


__all__ = [
    "Activation", "PRIME_PRESENCE_CHANNEL", "PRIME_PRESENCE_EVENT_KIND", "PRIME_PRESENCE_KEY", "PRIME_PRESENCE_SWITCH_KEY",
    "Presence", "PresenceReason", "PrimePresenceEventV1", "PrimePresenceSwitchV1", "PrimePresenceV1", "RECENT_MAX",
    "STALE_TICKS", "TEMPORAL_SURPRISE_CHANNEL", "TEMPORAL_SURPRISE_KIND", "TemporalSurpriseV1", "UnreadEventV1",
    "parse_presence", "presence_now", "stale_after",
]
