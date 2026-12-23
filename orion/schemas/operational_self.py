"""How Orion is running right now, measured by code: ``OperationalSelfStateV1`` (evolving self, Patch 6).

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 8. One snapshot in Redis
(``orion:self:operational:latest``), a cache over stored rows. It sits NEXT TO ``self:definition``,
Orion's own words, and never edits it. Not a bus payload: no channel carries it.

Every section says whether it is known and why not. A missing or old source is never shown as healthy.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

SourceReason = Literal["fresh", "absent", "stale", "unparseable", "read_failed"]


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OperationalSourceV1(_Forbid):
    """One source's standing when the snapshot was built. ``as_of``: the time of its newest record."""

    known: bool
    reason: SourceReason
    as_of: Optional[AwareDatetime] = None


class OperationalFacultyV1(_Forbid):
    faculty: str
    name: str                     # plain words
    status: Literal["broken", "unreliable", "miscalibrated"]
    since: Optional[AwareDatetime] = None
    # The track-record cue's own sentence; None when the window's numbers no longer support the status.
    sentence: Optional[str] = None
    flips_24h: int = 0


class OperationalHostV1(_Forbid):
    host: str
    # silent: no readings, and no rest was recorded. quiet: no readings, and the rest record could not be
    # read or is behind, so it may be resting.
    status: Literal["up", "resting", "silent", "quiet"]
    last_seen: AwareDatetime


class OperationalRouteV1(_Forbid):
    route: str                    # a chat route, or "painting" (the pool's diffusion role)
    # the pool's own word: up | down | resting | operator_closed | unknown; painting also: not_loaded
    status: str
    model: Optional[str] = None   # file or folder name; None when nothing is loaded or reported


class OperationalCarLinkV1(_Forbid):
    """What the newest link or fault row says, and when. Never "the link is up" for want of a loss."""

    kind: Literal["link_lost", "link_restored", "fault"]
    at: AwareDatetime
    evidence_ref: str


class OperationalTransitionV1(_Forbid):
    """One stored change. ``evidence_ref`` is the ``temporal_self_event`` row's ``event_id``."""

    at: AwareDatetime
    kind: Literal["faculty", "host", "car"]
    subject: str
    from_status: Optional[str] = None
    to_status: str
    label: str = ""
    evidence_ref: str


class OperationalSelfStateV1(_Forbid):
    schema_version: Literal["operational_self.state.v1"] = "operational_self.state.v1"
    computed_at: AwareDatetime
    # False: the switch is off. Written once at start, so a reader shows nothing instead of "not known".
    enabled: bool = True

    capabilities: OperationalSourceV1
    notable: list[OperationalFacultyV1] = Field(default_factory=list)   # worst first
    # How much of Orion the record can speak for: faculties with a verdict, and those with none yet.
    faculties_judged: int = 0
    faculties_unjudged: int = 0
    faculties_ungradeable: int = 0   # of the unjudged: the ones no number of tries would settle, as built
    # Sources the self-monitor could not read, or not all of, that hour. What they grade is missing from the record.
    record_sources_failed: list[str] = Field(default_factory=list)
    hosts_source: OperationalSourceV1
    hosts: list[OperationalHostV1] = Field(default_factory=list)
    models_source: OperationalSourceV1
    routes: list[OperationalRouteV1] = Field(default_factory=list)   # the shown ones
    seats_not_shown: int = 0   # model seats (pool roles) that no shown route runs on
    car_link_source: OperationalSourceV1
    car_link: Optional[OperationalCarLinkV1] = None
    car_last_record_at: Optional[AwareDatetime] = None   # the car's newest stored event of any kind
    car_last_opened_at: Optional[AwareDatetime] = None   # the newest time its serial link opened (session_opened)
    car_last_read_failed: bool = False
    transitions_source: OperationalSourceV1
    recent_transitions: list[OperationalTransitionV1] = Field(default_factory=list)   # newest first
    transitions_dropped: int = 0
    oldest_kept_at: Optional[AwareDatetime] = None


__all__ = [
    "OperationalCarLinkV1", "OperationalFacultyV1", "OperationalHostV1", "OperationalRouteV1",
    "OperationalSelfStateV1", "OperationalSourceV1", "OperationalTransitionV1", "SourceReason",
]
