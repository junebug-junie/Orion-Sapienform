"""Typed schemas for Swings 1–2 of the emergence graph backbone and locked door.

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.
No bus channel for Swing 1 receipts; Swing 2 locked-door approvals close an ``orion_ask``
row (``source_kind='emergence_unlock'``) and write one scoped ``emergence_unlock`` row.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orion.schemas.orion_pursuit import PURSUIT_ID_RE

EMERGENCE_SIGHTING_KIND = "emergence.sighting.v1"
EMERGENCE_PROJECTOR_RUN_KIND = "emergence.projector_run.v1"
EMERGENCE_UNLOCK_KIND = "emergence.unlock.v1"
EMERGENCE_UNLOCK_SNAPSHOT_KIND = "emergence.unlock_snapshot.v1"
EMERGENCE_INVITATION_KIND = "emergence.invitation.v1"
EMERGENCE_UNLOCK_ASK_KIND = "emergence_unlock"

UNLOCK_ID_RE = re.compile(r"eun_[0-9a-f]{12}")
INVITATION_ID_RE = re.compile(r"eiv_[0-9a-f]{12}")
SEED_REF_RE = re.compile(r"^[a-z][a-z0-9_]*:\S+$")

EmergenceInvariantKind = Literal[
    "topology_divergence",
    "cross_surface_bridge",
    "unprompted_drilldown",
    "diachronic_reach",
    "self_modeling_cycle",
    "counter_envelope_motif",
]
EmergenceDomainKind = Literal["cognitive", "physical"]
EmergenceUnlockStatus = Literal["open", "closed", "expired", "revoked"]
EmergenceInvitationStatus = Literal["open", "knocked", "declined", "expired"]


def deterministic_sighting_id(invariant: str, seed_ref: str, path_refs: tuple[str, ...] | list[str]) -> str:
    """Stable content-addressed ID so repeated projector passes upsert without duplicate rows."""
    raw = "|".join([invariant, seed_ref, *path_refs]).encode("utf-8")
    return "ems_" + hashlib.sha256(raw).hexdigest()[:20]


def new_unlock_id() -> str:
    return f"eun_{uuid4().hex[:12]}"


def new_invitation_id() -> str:
    return f"eiv_{uuid4().hex[:12]}"


def _checked_seed_ref(value: str) -> str:
    ref = str(value or "").strip()
    if not SEED_REF_RE.fullmatch(ref) or len(ref) > 256:
        raise ValueError("seed_ref must be an exact kind:id ref (<= 256 chars, no whitespace)")
    return ref


def _nonblank(value: str, field_name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field_name} must not be blank")
    return text


class EmergenceSightingV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["emergence.sighting.v1"] = EMERGENCE_SIGHTING_KIND
    sighting_id: str = Field(min_length=4, max_length=64)
    run_id: str = Field(min_length=4, max_length=80)
    invariant: EmergenceInvariantKind
    domain_kind: EmergenceDomainKind = "cognitive"
    seed_ref: str = Field(min_length=1, max_length=256)
    surfaces: list[str] = Field(default_factory=list)
    path_refs: list[str] = Field(default_factory=list)
    observed_at: datetime | None = None
    scaffolding_account: str = Field(min_length=1, max_length=1000)
    surplus_summary: str = Field(min_length=1, max_length=1000)
    epistemic_verified: bool | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class EmergenceProjectorRunV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["emergence.projector_run.v1"] = EMERGENCE_PROJECTOR_RUN_KIND
    run_id: str = Field(min_length=4, max_length=80)
    window_days: int = Field(ge=1, le=365)
    #: Turns have their own, shorter window: unprompted_drilldown counts these days, not window_days.
    turn_window_days: int = Field(ge=1, le=365)
    node_count: int = Field(ge=0)
    edge_count: int = Field(ge=0)
    designed_edge_count: int = Field(ge=0)
    observed_edge_count: int = Field(ge=0)
    total_episodes: int = Field(ge=0)
    routine_zero_episodes: int = Field(ge=0)
    routine_zero_ratio: float = Field(ge=0.0, le=1.0)
    sightings_by_invariant: dict[str, int] = Field(default_factory=dict)
    elapsed_sec: float = Field(ge=0.0)
    status: Literal["ok", "partial", "skipped", "error"] = "ok"
    error: str | None = None
    #: surface -> time of the oldest row read, or null when nothing in the window was found. A read that hit its row limit makes the run
    #: ``partial``. ``scratch_wiki`` can also hold words ("switched off", "scratch wiki not found"): why there is no time. Show it, do not parse it.
    read_back_to: dict[str, str | None] = Field(default_factory=dict)
    stored_at: datetime | None = None


class EmergenceUnlockAskRequestV1(BaseModel):
    """Orion's knock on the locked door from inside a live turn (POST /api/orion/emergence/ask)."""

    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(min_length=1, max_length=300)
    seed_ref: str = Field(min_length=3, max_length=256)
    because: str = Field(min_length=1, max_length=600)
    max_hops: int = Field(default=2, ge=1, le=3)
    pursuit_id: str | None = Field(default=None, pattern=PURSUIT_ID_RE.pattern + "$")
    invitation_id: str | None = Field(default=None, pattern=INVITATION_ID_RE.pattern + "$")

    @field_validator("seed_ref")
    @classmethod
    def _v_seed_ref(cls, value: str) -> str:
        return _checked_seed_ref(value)

    @field_validator("turn_id", "because")
    @classmethod
    def _v_nonblank(cls, value: str, info: Any) -> str:
        return _nonblank(value, info.field_name)


class EmergenceSanitizedSightingV1(BaseModel):
    """One sanitized, blind-stripped sighting delivered inside an approved unlock snapshot."""

    model_config = ConfigDict(extra="forbid")

    sighting_id: str = Field(min_length=4, max_length=64)
    #: 1 = names the seed itself; 2-3 = shares a ref with a nearer sighting, so it can be another episode.
    hop: int | None = Field(default=None, ge=1, le=3)
    run_id: str | None = Field(default=None, max_length=80)
    invariant: EmergenceInvariantKind
    domain_kind: EmergenceDomainKind = "cognitive"
    seed_ref: str = Field(min_length=1, max_length=256)
    surfaces: list[str] = Field(default_factory=list)
    path_refs: list[str] = Field(default_factory=list)
    observed_at: str | None = None
    scaffolding_account: str = Field(min_length=1, max_length=1000)
    surplus_summary: str = Field(min_length=1, max_length=1000)
    epistemic_verified: bool | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class EmergenceUnlockSnapshotV1(BaseModel):
    """Scoped, blind-stripped subgraph snapshot stored on an approved ``emergence_unlock`` row."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["emergence.unlock_snapshot.v1"] = EMERGENCE_UNLOCK_SNAPSHOT_KIND
    seed_ref: str = Field(min_length=1, max_length=256)
    max_hops: int = Field(default=2, ge=1, le=3)
    matched_sightings: list[EmergenceSanitizedSightingV1] = Field(default_factory=list)
    #: How many returned sightings name the seed itself.
    direct_count: int = Field(default=0, ge=0)
    #: Non-blind matches before the item cap. Blind rows are never in it, so it cannot reveal one.
    matched_before_cap: int = Field(default=0, ge=0)
    dropped_blind_count: int = Field(default=0, ge=0)
    redacted_sighting_count: int = Field(default=0, ge=0)
    projector_run_id: str | None = Field(default=None, max_length=80)
    projector_status: str | None = Field(default=None, max_length=32)
    window_days: int | None = Field(default=None, ge=1, le=365)
    turn_window_days: int | None = Field(default=None, ge=1, le=365)
    read_back_to: dict[str, str | None] = Field(default_factory=dict)
    sighting_run_ids: list[str] = Field(default_factory=list)
    runs_used: list[dict[str, Any]] = Field(default_factory=list)
    #: Any hop's read hit sighting_scan_limit; seed_scan_truncated = the direct matches themselves were cut.
    sighting_scan_truncated: bool = False
    seed_scan_truncated: bool = False
    sighting_scan_limit: int | None = Field(default=None, ge=1)
    generated_at: datetime | None = None
    note: str = Field(default="", max_length=1200)


class EmergenceUnlockV1(BaseModel):
    """One Juniper-approved, TTL-bounded unlock of the emergence locked door."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["emergence.unlock.v1"] = EMERGENCE_UNLOCK_KIND
    unlock_id: str = Field(pattern=UNLOCK_ID_RE.pattern + "$")
    ask_id: str = Field(min_length=1, max_length=128)
    seed_ref: str = Field(min_length=3, max_length=256)
    max_hops: int = Field(default=2, ge=1, le=3)
    because: str = Field(min_length=1, max_length=600)
    pursuit_id: str | None = Field(default=None, pattern=PURSUIT_ID_RE.pattern + "$")
    status: EmergenceUnlockStatus = "open"
    sighting_count: int = Field(default=0, ge=0)
    sanitized_snapshot: EmergenceUnlockSnapshotV1 | None = None
    approved_by: str = Field(default="juniper", min_length=1, max_length=64)
    approved_at: datetime | None = None
    expires_at: datetime
    closed_at: datetime | None = None
    closed_reason: str | None = Field(default=None, max_length=400)


class EmergenceInvitationV1(BaseModel):
    """Juniper's 'tap the glass' invitation marking a specific seed_ref as invitable."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["emergence.invitation.v1"] = EMERGENCE_INVITATION_KIND
    invitation_id: str = Field(pattern=INVITATION_ID_RE.pattern + "$")
    seed_ref: str = Field(min_length=3, max_length=256)
    sighting_id: str | None = Field(default=None, max_length=64)
    note: str = Field(min_length=1, max_length=600)
    status: EmergenceInvitationStatus = "open"
    ask_id: str | None = Field(default=None, max_length=128)
    created_at: datetime | None = None
    expires_at: datetime
    closed_at: datetime | None = None
