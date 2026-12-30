"""Bus traffic rollup: one 5-minute bucket of bus traffic, as seen by orion-bus-mirror.

Patch 1 of docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md. The mirror's raw
SQLite log keeps only 24 h and its FalkorDB graph keeps only running averages, so no bus
history survived past a day. This event carries one closed 5-minute bucket; orion-sql-writer
stores it as one row in `bus_traffic_rollup_5m`. The reader is the Patch 2 replay eval.

Channel `orion:bus:traffic:rollup`, kind `bus.traffic.rollup.v1`.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BUS_TRAFFIC_ROLLUP_CHANNEL = "orion:bus:traffic:rollup"
BUS_TRAFFIC_ROLLUP_KIND = "bus.traffic.rollup.v1"
BUS_TRAFFIC_ROLLUP_BUCKET_SEC = 300


def _require_tz(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("bucket timestamps must be timezone-aware")
    return value


class BusTrafficPublishV1(BaseModel):
    """Messages one organ published on one channel inside a bucket.

    Hops say which organ followed which. They do not say who published on a
    channel. This row is that edge. Mind atlas Patch 1,
    docs/superpowers/specs/2026-12-10-mind-atlas-design.md (PR #4942).
    """

    model_config = ConfigDict(extra="forbid")

    organ: str
    channel: str
    count: int = Field(ge=1)


class BusTractStepV1(BaseModel):
    """One change of (organ, channel) inside a thought path."""

    model_config = ConfigDict(extra="forbid")

    organ: str
    channel: str
    node: str | None = None
    offset_ms: int = Field(ge=0)


class BusTractV1(BaseModel):
    """One closed segment of a correlation id. A quiet gap starts a new segment.

    organ_count is every organ that took a step, including an organ the 200-step
    cap then left out of steps. Channel changes on the first organ, before the
    hop, do not add an organ.
    """

    model_config = ConfigDict(extra="forbid")

    correlation_id: str = Field(min_length=1)
    segment_started_at: datetime
    ended_at: datetime
    closed_by: Literal["idle", "shutdown"]
    steps: list[BusTractStepV1] = Field(min_length=2, max_length=200)
    # Real (organ, channel) changes, including ones left out of steps.
    # Higher than len(steps) when the 200 cap dropped the middle, or when
    # same-organ channel changes before the first hop were kept only as the
    # first step and the latest step.
    step_count: int = Field(ge=2)
    # Distinct organs that took a step. Includes an organ the 200 cap left out
    # of steps. Same-organ channel changes before the first hop do not add one.
    organ_count: int = Field(ge=2)
    # True when steps is not the whole path.
    truncated: bool = False

    @field_validator("segment_started_at", "ended_at")
    @classmethod
    def _tract_times_are_tz_aware(cls, value: datetime) -> datetime:
        return _require_tz(value)


class BusTractBatchV1(BaseModel):
    """Up to 500 closed segments, one bus message. The envelope id is fresh and is
    never one of the correlation ids inside the batch."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["bus.tract.batch.v1"] = "bus.tract.batch.v1"
    batch_id: str = Field(min_length=1)
    node: str
    tracts: list[BusTractV1] = Field(min_length=1, max_length=500)


BUS_TRACT_CHANNEL = "orion:bus:tract"
BUS_TRACT_BATCH_KIND = "bus.tract.batch.v1"
# Juniper, 2026-12-11: thought paths are kept 180 days, then pruned.
BUS_TRACT_RETENTION_DAYS = 180


class BusTrafficHopV1(BaseModel):
    """Cross-organ hops seen in one bucket: a message from `to_organ` that shares a
    correlation_id with an earlier message from `from_organ` (orion-bus-mirror's ChainTracker)."""

    model_config = ConfigDict(extra="forbid")

    from_organ: str
    to_organ: str
    count: int = Field(ge=1)
    # Mean seconds between the prior organ's message and this one, as observed by the mirror.
    latency_mean_sec: float = Field(ge=0.0)


class BusTrafficRollupV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["bus.traffic.rollup.v1"] = "bus.traffic.rollup.v1"
    # Deterministic: f"{node}:{bucket_start.isoformat()}" -- a re-published bucket hits the
    # sql-writer's insert-only duplicate-key path instead of making a second row.
    rollup_id: str
    node: str
    bucket_start: datetime
    bucket_end: datetime
    # Every message the mirror received in the bucket, including undecodable ones.
    message_count: int = Field(ge=0)
    # Keyed by catalog-normalized channel name (orion.bus.census.normalize_channel_name), so
    # per-request reply channels collapse onto their wildcard catalog entry.
    channel_counts: dict[str, int] = Field(default_factory=dict)
    hops: list[BusTrafficHopV1] = Field(default_factory=list)
    # Empty on rows written before this field existed. The sql-writer ships the
    # column before the mirror starts filling it (the model is extra="forbid").
    publishes: list[BusTrafficPublishV1] = Field(default_factory=list)
    decode_failures: int = Field(default=0, ge=0)
    # Closed thought-path segments dropped because the publish queue was full.
    tracts_dropped: int = Field(default=0, ge=0)
    # Raw-log rows plus graph writes the mirror dropped because that store's queue was full.
    # The messages themselves are in message_count. A floor: writes lost at a stop or a crash
    # are not in it. Consumer first, like publishes.
    writes_dropped: int = Field(default=0, ge=0)
    # This mirror's own orion:bus:tract messages. Kept off channel_counts and hops
    # so the tract channel cannot become a concept member.
    self_published: int = Field(default=0, ge=0)
    # True when the mirror was not listening for part of the bucket (process start, or a
    # silence longer than the mirror's gap threshold, e.g. a Redis drop and resubscribe).
    # Counts in a partial bucket are an undercount, not a traffic dip: readers exclude them.
    partial: bool = False

    @field_validator("bucket_start", "bucket_end")
    @classmethod
    def _bucket_times_are_tz_aware(cls, value: datetime) -> datetime:
        return _require_tz(value)


# Column list of the `bus_traffic_rollup_5m` table, shared by the writer
# (services/orion-sql-writer/app/models/bus_traffic_rollup.py) and its shape test.
# Excludes `schema_version`: a fixed literal, never a column.
BUS_TRAFFIC_ROLLUP_SQL_COLUMNS: tuple[str, ...] = (
    "rollup_id",
    "node",
    "bucket_start",
    "bucket_end",
    "message_count",
    "channel_counts",
    "hops",
    "publishes",
    "decode_failures",
    "tracts_dropped",
    "writes_dropped",
    "self_published",
    "partial",
)
