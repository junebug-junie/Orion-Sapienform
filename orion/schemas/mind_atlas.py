"""Bus payloads for the mind atlas reducer.

One channel carries three batch kinds. sql-writer stores them. The channel is
measurement, not an experience. Orion's now is a later patch.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


MIND_ATLAS_CHANNEL = "orion:mind_atlas:batch"
MIND_ATLAS_BATCH_KIND = "mind.atlas.batch.v1"
WINDOW_KIND = "mind.atlas.window.v1"
CONTACT_BATCH_KIND = "mind.atlas.contact_batch.v1"
ENRICHMENT_BATCH_KIND = "mind.atlas.tract_enrichment.v1"
ENRICHMENT_BATCH_LIMIT = 500


def _require_tz(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value


class MindAtlasContactV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bucket_start: datetime
    grain: Literal["5m", "1h", "6h", "1d"]
    rail: str = Field(min_length=1)
    src_kind: str = Field(min_length=1)
    src: str = Field(min_length=1)
    dst_kind: str = Field(min_length=1)
    dst: str = Field(min_length=1)
    count: int = Field(ge=1)
    work_tokens: float = Field(ge=0)
    work_gpu_sec: float = Field(ge=0)
    latency_mean_sec: float | None = Field(default=None, ge=0)

    @field_validator("bucket_start")
    @classmethod
    def _tz(cls, value: datetime) -> datetime:
        return _require_tz(value)


class MindAtlasConceptV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept_id: str = Field(min_length=1)
    level: int = Field(ge=0, le=1)
    name_terms: str = ""
    name_from: Literal["channels", "members"] = "members"
    members: dict[str, float]
    mass: float = Field(ge=0)
    parent_ids: list[str]
    event: Literal["born", "died", "split", "merged", "grew", "shrank", "continued"]


class MindAtlasWindowV1(BaseModel):
    """One grain of the map. Concepts are the token lens. Message variants stay in the replay."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["mind.atlas.window.v1"] = WINDOW_KIND
    window_start: datetime
    window_end: datetime
    grain: Literal["1h", "6h", "1d"]
    partial: bool
    unattributed_share: float = Field(ge=0, le=1)
    rail_share: dict
    dark_rails: list[dict]
    measures: dict
    contacts: list[MindAtlasContactV1]
    concepts: list[MindAtlasConceptV1]

    @field_validator("window_start", "window_end")
    @classmethod
    def _tz(cls, value: datetime) -> datetime:
        return _require_tz(value)


class MindAtlasContactBatchV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["mind.atlas.contact_batch.v1"] = CONTACT_BATCH_KIND
    bucket_start: datetime
    grain: Literal["5m"] = "5m"
    contacts: list[MindAtlasContactV1]

    @field_validator("bucket_start")
    @classmethod
    def _tz(cls, value: datetime) -> datetime:
        return _require_tz(value)


class MindAtlasTractEnrichmentV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: str = Field(min_length=1)
    segment_started_at: datetime
    calls: list[dict]
    gpu: list[dict]

    @field_validator("segment_started_at")
    @classmethod
    def _tz(cls, value: datetime) -> datetime:
        return _require_tz(value)


class MindAtlasTractEnrichmentBatchV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["mind.atlas.tract_enrichment.v1"] = ENRICHMENT_BATCH_KIND
    updates: list[MindAtlasTractEnrichmentV1] = Field(max_length=ENRICHMENT_BATCH_LIMIT)


class MindAtlasBatchV1(BaseModel):
    """One message. Exactly one of window, contact_batch, enrichment is set."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["mind.atlas.batch.v1"] = MIND_ATLAS_BATCH_KIND
    batch_id: str = Field(min_length=1)
    node: str = Field(min_length=1)
    window: MindAtlasWindowV1 | None = None
    contact_batch: MindAtlasContactBatchV1 | None = None
    enrichment: MindAtlasTractEnrichmentBatchV1 | None = None

    @field_validator("enrichment")
    @classmethod
    def _one_body(cls, value, info):
        bodies = [info.data.get("window"), info.data.get("contact_batch"), value]
        if sum(body is not None for body in bodies) != 1:
            raise ValueError("a mind atlas batch carries exactly one of window, contact_batch, enrichment")
        return value
