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


# What message traffic says about a pair of channels (issue #4869, orion/substrate/causal_geometry_links.py).
TrafficLink = Literal["same_trail", "same_publisher", "sensor_service", "none", "unknown"]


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
    # None: the link read failed, or the row is from before issue #4869. `unknown` could not be tested.
    # An orion-sql-writer from before these two fields rejects the whole snapshot: deploy it first.
    link: TrafficLink | None = None
    wildcard: bool | None = None  # one side pools several channels, such as orion:signals:*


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


class StructurePairV1(BaseModel):
    """One body channel and one mind channel that moved together in the scored 24 h (issue #4869).

    `r` is the plain correlation of their surprise. `link` says whether message traffic alone could
    explain it: `same_trail` (both carry the same correlation ids), `same_publisher` (one service
    publishes a real share of both), `sensor_service` (a sensor level against a channel orion-biometrics,
    which reads the sensors, also sends: a warning, not an explanation), `none` (tested, and none of these holds), `unknown`
    (the link read failed, or one side is read from a table with no publisher or ids).
    `wildcard` is True when either side pools several channels (`orion:signals:*`, not `reply:*`): a new member
    joining it steps the count up, and that reads as surprise until the 14-day profile catches up.
    """

    model_config = ConfigDict(extra="forbid")

    body: str
    mind: str
    r: float = Field(ge=-1.0, le=1.0)
    link: TrafficLink
    wildcard: bool = False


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
    # body_mind_coupling only: the strongest body x mind pairs by |r|, at most 10. None on
    # body_coupling and on rows stored before issue #4869.
    top_pairs: list[StructurePairV1] | None = Field(default=None, max_length=10)


class WholeBodyStructureV1(BaseModel):
    """Hourly Layer 2 row: only the features the Patch 2 gate kept.

    Kept: `body_coupling` (body pressures only; 30-day replay passed beat-null and rest) and
    `body_mind_coupling` (whole body; provisional, display only). Held or dropped features (whole-body coupling, O-information, effective modes,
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
_BUS_BUCKETS_MISSING = "meta:window_bus_buckets_missing"
_BODY_BUCKETS_MISSING = "meta:window_body_buckets_missing"
# Set to 1 when this row was published degraded. The note text can change; this key cannot.
STRUCTURE_PUBLISHED_DEGRADED_KEY = "meta:window_published_degraded"


def _missing_buckets(counts: Mapping[str, Any] | None, key: str) -> int:
    if not isinstance(counts, Mapping):
        return 0
    raw = counts.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0
    return int(raw)


def structure_row_degraded(source_row_counts: Mapping[str, Any] | None, notes: Any) -> bool:
    """True when this hour was published on a hole the producer itself flagged.

    The flag is the stamped key, a bus or body hole count over 72, or the
    "never stored" note. Rows stored before the stamp existed still match on
    the note and the hole count.
    """
    if _missing_buckets(source_row_counts, STRUCTURE_PUBLISHED_DEGRADED_KEY) > 0:
        return True
    if _missing_buckets(source_row_counts, _BUS_BUCKETS_MISSING) > STRUCTURE_BUCKETS_MISSING_DEGRADED:
        return True
    if _missing_buckets(source_row_counts, _BODY_BUCKETS_MISSING) > STRUCTURE_BUCKETS_MISSING_DEGRADED:
        return True
    if isinstance(notes, str):
        return _NEVER_STORED_NOTE in notes
    if isinstance(notes, (list, tuple)):
        return any(_NEVER_STORED_NOTE in str(note) for note in notes)
    return False


def structure_missing_total(source_row_counts: Mapping[str, Any] | None) -> int | None:
    """Bus holes plus body holes. None when either count was not stored as a number."""
    if not isinstance(source_row_counts, Mapping):
        return None
    total = 0
    for key in (_BUS_BUCKETS_MISSING, _BODY_BUCKETS_MISSING):
        raw = source_row_counts.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        total += int(raw)
    return total


def structure_row_should_replace(
    stored_counts: Mapping[str, Any] | None,
    stored_notes: Any,
    incoming_counts: Mapping[str, Any] | None,
    incoming_notes: Any,
) -> bool:
    """True when the incoming hour should overwrite the stored one.

    A still-degraded incoming row never overwrites. A degraded stored hour is
    replaced by a clean one, even when the hole count is unchanged (the note
    cleared). A clean stored hour is replaced only by a clean row that is
    missing strictly fewer buckets.
    """
    if structure_row_degraded(incoming_counts, incoming_notes):
        return False
    if structure_row_degraded(stored_counts, stored_notes):
        return True
    stored_missing = structure_missing_total(stored_counts)
    incoming_missing = structure_missing_total(incoming_counts)
    if stored_missing is None or incoming_missing is None:
        return False
    return incoming_missing < stored_missing
