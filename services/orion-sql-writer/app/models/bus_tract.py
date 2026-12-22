"""One closed thought-path segment. Mind atlas Patch 1 (PR #4942).

Channel `orion:bus:tract`, kind `bus.tract.batch.v1`. A batch is many segments.
`write_tract_batch` inserts one row per segment. The pair
(correlation_id, segment_started_at) is the key, so a re-delivered batch
does not make a second row. `calls`, `gpu`, and `enriched_at` stay empty
until Patch 2.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import Boolean, Column, DateTime, Integer, String

from app.db import Base
from app.models.bus_traffic_rollup import _JSONSafe
from orion.schemas.bus_traffic import BUS_TRACT_RETENTION_DAYS

# One batch may delete at most this many old rows. A multi-day backlog then
# takes many batches, and one delete cannot roll the new rows back.
PRUNE_ROW_LIMIT = 2000


class BusTractSQL(Base):
    __tablename__ = "bus_tract"

    correlation_id = Column(String, primary_key=True)
    segment_started_at = Column(DateTime(timezone=True), primary_key=True, index=True)
    ended_at = Column(DateTime(timezone=True), nullable=False)
    closed_by = Column(String, nullable=False)
    steps = Column(_JSONSafe, nullable=False)
    step_count = Column(Integer, nullable=False)
    organ_count = Column(Integer, nullable=False)
    truncated = Column(Boolean, nullable=False, default=False)
    calls = Column(_JSONSafe, nullable=True)
    gpu = Column(_JSONSafe, nullable=True)
    enriched_at = Column(DateTime(timezone=True), nullable=True)


def prune_old_tracts(
    session,
    *,
    now: datetime | None = None,
    keep_days: int = BUS_TRACT_RETENTION_DAYS,
    limit: int = PRUNE_ROW_LIMIT,
) -> int:
    """Delete up to `limit` segments that started more than `keep_days` before `now`.

    The cut is wall-clock, not "the newest row minus 180 days", so a quiet
    week does not keep ancient rows alive. The cap keeps one batch from
    deleting a multi-day backlog in a single statement.
    """
    if keep_days < 1 or limit < 1:
        return 0
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=keep_days)
    stale = (
        session.query(BusTractSQL)
        .filter(BusTractSQL.segment_started_at < cutoff)
        .order_by(BusTractSQL.segment_started_at.asc())
        .limit(limit)
        .all()
    )
    for row in stale:
        session.delete(row)
    return len(stale)
