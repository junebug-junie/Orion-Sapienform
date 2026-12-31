"""Mind atlas rows. Patch 2 of the 2026-12-10 design.

The reducer in orion-field-digester publishes `mind.atlas.batch.v1` on
`orion:mind_atlas:batch`. This writer replaces one window, one 5-minute
contact bucket, or stamps work onto thought paths. Replacing a window is
safe to repeat: the same hour published twice leaves one copy.
"""

from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, JSON
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import TypeDecorator

from app.db import Base

_JSONB = JSON().with_variant(JSONB(), "postgresql")


class _JSONSafe(TypeDecorator):
    impl = _JSONB
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return json.loads(json.dumps(value, default=str))


class MindAtlasContactSQL(Base):
    __tablename__ = "mind_atlas_contact"

    bucket_start = Column(DateTime(timezone=True), primary_key=True)
    grain = Column(String, primary_key=True)
    rail = Column(String, primary_key=True)
    src_kind = Column(String, primary_key=True)
    src = Column(String, primary_key=True)
    dst_kind = Column(String, primary_key=True)
    dst = Column(String, primary_key=True)
    count = Column(Integer, nullable=False)
    work_tokens = Column(Float, nullable=False)
    work_gpu_sec = Column(Float, nullable=False)
    latency_mean_sec = Column(Float, nullable=True)


class MindAtlasWindowSQL(Base):
    __tablename__ = "mind_atlas_window"

    window_start = Column(DateTime(timezone=True), primary_key=True)
    grain = Column(String, primary_key=True)
    window_end = Column(DateTime(timezone=True), nullable=False)
    partial = Column(Boolean, nullable=False)
    unattributed_share = Column(Float, nullable=False)
    measures = Column(_JSONSafe, nullable=False)
    rail_share = Column(_JSONSafe, nullable=False)
    dark_rails = Column(_JSONSafe, nullable=False)


class MindAtlasConceptSQL(Base):
    __tablename__ = "mind_atlas_concept"

    window_start = Column(DateTime(timezone=True), primary_key=True)
    grain = Column(String, primary_key=True)
    concept_id = Column(String, primary_key=True)
    level = Column(Integer, nullable=False)
    name_terms = Column(String, nullable=False, default="")
    name_from = Column(String, nullable=False, default="members")
    members = Column(_JSONSafe, nullable=False)
    mass = Column(Float, nullable=False)
    parent_ids = Column(_JSONSafe, nullable=False)
    event = Column(String, nullable=False)


def contact_row(contact, *, bucket_start: datetime | None = None, grain: str | None = None) -> MindAtlasContactSQL:
    return MindAtlasContactSQL(
        bucket_start=bucket_start or contact.bucket_start,
        grain=grain or contact.grain,
        rail=contact.rail,
        src_kind=contact.src_kind,
        src=contact.src,
        dst_kind=contact.dst_kind,
        dst=contact.dst,
        count=contact.count,
        work_tokens=contact.work_tokens,
        work_gpu_sec=contact.work_gpu_sec,
        latency_mean_sec=contact.latency_mean_sec,
    )
