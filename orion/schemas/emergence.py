"""Typed schemas for Swing 1 of the emergence graph backbone.

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.
No bus channel: orion-durable-runs writes directly to Postgres (closed to orion_readonly)
and FalkorDB (``orion_emergence``).
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EMERGENCE_SIGHTING_KIND = "emergence.sighting.v1"
EMERGENCE_PROJECTOR_RUN_KIND = "emergence.projector_run.v1"

EmergenceInvariantKind = Literal[
    "topology_divergence",
    "cross_surface_bridge",
    "unprompted_drilldown",
    "diachronic_reach",
    "self_modeling_cycle",
    "counter_envelope_motif",
]
EmergenceDomainKind = Literal["cognitive", "physical"]


def deterministic_sighting_id(invariant: str, seed_ref: str, path_refs: tuple[str, ...] | list[str]) -> str:
    """Stable content-addressed ID so repeated projector passes upsert without duplicate rows."""
    raw = "|".join([invariant, seed_ref, *path_refs]).encode("utf-8")
    return "ems_" + hashlib.sha256(raw).hexdigest()[:20]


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
    graph_name: str = Field(min_length=1, max_length=128)
    node_count: int = Field(ge=0)
    edge_count: int = Field(ge=0)
    designed_edge_count: int = Field(ge=0)
    observed_edge_count: int = Field(ge=0)
    total_episodes: int = Field(ge=0)
    routine_zero_episodes: int = Field(ge=0)
    routine_zero_ratio: float = Field(ge=0.0, le=1.0)
    sightings_by_invariant: dict[str, int] = Field(default_factory=dict)
    falkor_nodes_written: int = Field(ge=0)
    falkor_edges_written: int = Field(ge=0)
    falkor_pruned_stale: bool = False
    elapsed_sec: float = Field(ge=0.0)
    status: Literal["ok", "partial", "skipped", "error"] = "ok"
    error: str | None = None
    #: surface -> time of the oldest row read. A row limit can stop a read short of window_days.
    read_back_to: dict[str, str | None] = Field(default_factory=dict)
    stored_at: datetime | None = None
