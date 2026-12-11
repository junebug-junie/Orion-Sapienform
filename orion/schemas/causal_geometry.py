from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field


CAUSAL_GEOMETRY_SNAPSHOT_KIND_V1 = "causal.geometry.snapshot.v1"
CAUSAL_GEOMETRY_SNAPSHOT_KIND_V2 = "causal.geometry.snapshot.v2"
CAUSAL_GEOMETRY_CLAIM_OBSERVED_LEAD = "observed_lead"
CAUSAL_GEOMETRY_CLAIM_EXPERIMENTAL_EFFECT = "experimental_effect"


class CausalGeometryEdgeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    target_id: str
    lag_sec: int
    strength: float = Field(ge=-1.0, le=1.0)  # signed correlation
    significance: float  # p-value or z-score from surrogate test, caller documents which
    n_samples: int = Field(ge=0)
    window_start: datetime
    window_end: datetime


class CausalGeometryEdgeV2(BaseModel):
    """Layer 1 lead row. `significance` is P(real) = 1 - time-shift p, not a p-value.

    Spec: docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md Layer 1.
    A row stays `observed_lead` until Layer 3 upgrades it to `experimental_effect`.
    """

    model_config = ConfigDict(extra="forbid")

    source_id: str
    target_id: str
    lag_sec: int
    strength: float = Field(ge=-1.0, le=1.0)
    significance: float = Field(ge=0.0, le=1.0)  # P(real)
    n_samples: int = Field(ge=0)
    window_start: datetime
    window_end: datetime
    claim_kind: Literal["observed_lead", "experimental_effect"] = CAUSAL_GEOMETRY_CLAIM_OBSERVED_LEAD
    bh_q: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Benjamini-Hochberg q over pairs actually scored this run. Partial when the "
            "deadline truncated the matrix (snapshot notes then include bh_q_partial=true). "
            "None if this pair was never scored."
        ),
    )


class CausalGeometryDivergenceEntryV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    target_id: str
    observed_strength: float | None = None
    designed_weight: float | None = None
    delta: float | None = None  # observed - designed, when both present
    status: Literal["observed_only", "designed_only", "both", "insufficient_data"]


class CausalGeometrySnapshotV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["causal.geometry.snapshot.v1"] = CAUSAL_GEOMETRY_SNAPSHOT_KIND_V1
    snapshot_id: str
    generated_at: datetime
    window_start: datetime
    window_end: datetime
    edges: list[CausalGeometryEdgeV1] = Field(default_factory=list)
    designed_topology_version: str | None = None
    divergence: list[CausalGeometryDivergenceEntryV1] = Field(default_factory=list)
    insufficient_data: bool = False
    notes: list[str] = Field(default_factory=list)


class CausalGeometrySnapshotV2(BaseModel):
    """Layer 1 snapshot: top leads by P(real), no BH alpha gate.

    Same Postgres columns as V1 (`CAUSAL_GEOMETRY_SNAPSHOT_SQL_COLUMNS`). Extra edge
    fields (`claim_kind`) live inside the `edges` jsonb. sql-writer keeps the V1 kind
    routed for rollback; the live producer publishes this kind.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["causal.geometry.snapshot.v2"] = CAUSAL_GEOMETRY_SNAPSHOT_KIND_V2
    snapshot_id: str
    generated_at: datetime
    window_start: datetime
    window_end: datetime
    edges: list[CausalGeometryEdgeV2] = Field(default_factory=list)
    designed_topology_version: str | None = None
    divergence: list[CausalGeometryDivergenceEntryV1] = Field(default_factory=list)
    insufficient_data: bool = False
    notes: list[str] = Field(default_factory=list)


# Single source of truth for the `causal_geometry_snapshots` Postgres table's
# column list, shared by the writer (services/orion-sql-writer/app/models/
# causal_geometry_snapshot.py's CausalGeometrySnapshotSQL, whose column names
# match these exactly) and the reader (services/orion-hub/scripts/api_routes.py's
# SELECT). Both services already depend on this schemas package, so declaring it
# once here -- rather than in either service's own internals -- keeps them from
# drifting on column names/order without either reaching into the other's code.
# Deliberately excludes `schema_version`: it's a fixed literal, never a column.
CAUSAL_GEOMETRY_SNAPSHOT_SQL_COLUMNS: tuple[str, ...] = (
    "snapshot_id",
    "generated_at",
    "window_start",
    "window_end",
    "designed_topology_version",
    "insufficient_data",
    "edges",
    "divergence",
    "notes",
)


# --- Layer 2: whole-body structure (Patch 4, issue #3291) -------------------------------------

WHOLE_BODY_STRUCTURE_KIND_V1 = "causal.geometry.structure.v1"


class StructureFeatureV1(BaseModel):
    """One Layer 2 feature for one 24 h window, against its shifted null.

    `observed` and the null are in nats. `z` is (observed - null mean) / null sd, None when the
    null has no spread. `p_real` is the share of null draws below the observed value (no alpha
    line). `gate_verdict` is the Patch 2 replay verdict this feature ships under
    (docs/superpowers/evidence/2026-11-24-whole-body-structure-replay/report.md).
    """

    model_config = ConfigDict(extra="forbid")

    observed: float
    null_mean: float
    null_sd: float
    z: float | None = None
    p_real: float = Field(ge=0.0, le=1.0)
    n_null: int = Field(ge=1)
    null_min_gap_buckets: int = Field(ge=0)
    channels: int = Field(ge=2)
    channels_by_group: dict[str, int] = Field(default_factory=dict)
    gate_verdict: Literal["keep", "keep_provisional_display_only"]
    # Hash of the merged channel names scored this hour. The set is re-selected hourly, so two
    # hours with different hashes are different measurements (Orion's review of PR #4846).
    channel_set_hash: str | None = None


class WholeBodyStructureV1(BaseModel):
    """Hourly Layer 2 row: only the features the Patch 2 gate kept.

    Kept: `body_coupling` (body pressures only; 30-day replay passed beat-null and rest) and
    `body_mind_coupling` (whole body; provisional, display only until its spark-signal link is
    traced). Held or dropped features (whole-body coupling, O-information, effective modes,
    leading share, drift) are not published. A feature is None when its block had too little
    data; `insufficient_data` is True when both are None.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["causal.geometry.structure.v1"] = WHOLE_BODY_STRUCTURE_KIND_V1
    structure_id: str
    generated_at: datetime
    window_start: datetime
    window_end: datetime
    # Start of the whole-body block (7 days) that body_mind_coupling's channel rule and shifted
    # copies draw from. The body block uses every row with body surprise (~27 days, as the replay).
    span_start: datetime
    insufficient_data: bool = False
    body_coupling: StructureFeatureV1 | None = None
    body_mind_coupling: StructureFeatureV1 | None = None
    source_row_counts: dict[str, int] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


# Column list of `whole_body_structure_hourly`, shared by the sql-writer model and the Hub reader
# (same reason as CAUSAL_GEOMETRY_SNAPSHOT_SQL_COLUMNS). Excludes the fixed `schema_version`.
WHOLE_BODY_STRUCTURE_SQL_COLUMNS: tuple[str, ...] = (
    "structure_id",
    "generated_at",
    "window_start",
    "window_end",
    "span_start",
    "insufficient_data",
    "body_coupling",
    "body_mind_coupling",
    "source_row_counts",
    "notes",
)

# A quarter of the 24 h window (288 five-minute buckets). A normal hour misses fewer than
# this: the bus mirror leaves some buckets partial. More than this, or a row published
# before its last bucket was stored, is a degraded hour (issue #4886).
STRUCTURE_BUCKETS_MISSING_DEGRADED = 72
_NEVER_STORED_NOTE = "never stored"


def _missing_buckets(counts: Mapping[str, Any] | None, key: str) -> int:
    if not isinstance(counts, Mapping):
        return 0
    raw = counts.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0
    return int(raw)


def structure_row_degraded(source_row_counts: Mapping[str, Any] | None, notes: Any) -> bool:
    """True when this hour was published on a hole the producer itself flagged.

    A later clean row for the same hour may replace it once. A redelivery of a clean
    hour, or another degraded row, must not.
    """
    if _missing_buckets(source_row_counts, "meta:window_bus_buckets_missing") > STRUCTURE_BUCKETS_MISSING_DEGRADED:
        return True
    if _missing_buckets(source_row_counts, "meta:window_body_buckets_missing") > STRUCTURE_BUCKETS_MISSING_DEGRADED:
        return True
    if isinstance(notes, str):
        return _NEVER_STORED_NOTE in notes
    if isinstance(notes, (list, tuple)):
        return any(_NEVER_STORED_NOTE in str(note) for note in notes)
    return False
