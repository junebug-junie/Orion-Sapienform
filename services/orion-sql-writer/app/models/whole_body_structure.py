import json

from sqlalchemy import Boolean, Column, DateTime, JSON, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import TypeDecorator

from app.db import Base

# Generic JSON on SQLite (tests), JSONB on Postgres (prod).
_JSONB = JSON().with_variant(JSONB(), "postgresql")


class _JSONSafe(TypeDecorator):
    """Round-trips through json so nothing non-JSON-native reaches the driver (same reason as
    causal_geometry_snapshot._JSONSafeList: `_write_row()` dumps without mode="json")."""

    impl = _JSONB
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return json.loads(json.dumps(value, default=str))


class WholeBodyStructureSQL(Base):
    """Causal geometry Layer 2: one hourly whole-body structure row (Patch 4, issue #3291).

    Channel `orion:causal_geometry:structure`, kind `causal.geometry.structure.v1`
    (`orion.schemas.causal_geometry.WholeBodyStructureV1`), produced by orion-field-digester
    (`orion/substrate/whole_body_structure_producer.py`). Column names match the pydantic fields
    and `WHOLE_BODY_STRUCTURE_SQL_COLUMNS`. `structure_id` = "wbs:<window_end iso>" is
    deterministic, so a re-delivered hour is skipped. The one exception is a row the producer
    flagged as degraded: a later clean row for that same hour replaces it once (issue #4886).
    Reader: orion-hub `/api/causal-geometry/structure`.
    """

    __tablename__ = "whole_body_structure_hourly"

    structure_id = Column(String, primary_key=True)
    generated_at = Column(DateTime(timezone=True), nullable=False)
    window_start = Column(DateTime(timezone=True), nullable=False)
    window_end = Column(DateTime(timezone=True), nullable=False, index=True)
    span_start = Column(DateTime(timezone=True), nullable=False)
    insufficient_data = Column(Boolean, nullable=False)
    body_coupling = Column(_JSONSafe, nullable=True)
    body_mind_coupling = Column(_JSONSafe, nullable=True)
    source_row_counts = Column(_JSONSafe, nullable=False)
    notes = Column(_JSONSafe, nullable=False)


# 90 days of hourly rows. The Layer 3 and Φ work read weeks, not years; ~2k small rows.
STRUCTURE_RETENTION_DAYS = 90


def prune_old_structure_rows(session, *, keep_days: int = STRUCTURE_RETENTION_DAYS) -> int:
    """Delete rows whose window ended more than `keep_days` before the newest row."""
    from sqlalchemy import func

    if keep_days < 1:
        return 0
    newest = session.query(func.max(WholeBodyStructureSQL.window_end)).scalar()
    if newest is None:
        return 0
    from datetime import timedelta

    return (
        session.query(WholeBodyStructureSQL)
        .filter(WholeBodyStructureSQL.window_end < newest - timedelta(days=keep_days))
        .delete(synchronize_session=False)
    )


def replace_degraded_structure_row(session, data: dict) -> bool:
    """Overwrite one stored hour when it was published degraded and the new row is not.

    Same primary key, new columns. A redelivery of a clean hour is left as it is. So is
    another degraded row: the stored hour stays until a clean one arrives, and that clean
    row is itself not replaced.
    """
    from orion.schemas.causal_geometry import structure_row_degraded

    structure_id = data.get("structure_id")
    if not structure_id:
        return False
    existing = session.get(WholeBodyStructureSQL, structure_id)
    if existing is None:
        return False
    if not structure_row_degraded(existing.source_row_counts, existing.notes):
        return False
    if structure_row_degraded(data.get("source_row_counts"), data.get("notes")):
        return False
    for key, value in data.items():
        if key != "structure_id":
            setattr(existing, key, value)
    session.commit()
    return True
