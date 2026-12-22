"""Body car tables (services/orion-sql-db/manual_migration_embodied_body_v1.sql, Phase 4; _v2.sql, Phase 6).

Same columns and defaults as the migrations, in the same order, so Base.metadata.create_all at boot and
the migrations build the same table in either order. Written only by app/physical_body_persist.py.
"""
from sqlalchemy import BigInteger, Boolean, Column, DateTime, String, text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

from app.db import Base


class EmbodiedActionSQL(Base):
    __tablename__ = "embodied_action"

    action_id = Column(String, primary_key=True)
    body_id = Column(String, nullable=False)
    node = Column(String)
    source = Column(String)
    who = Column(String)
    correlation_id = Column(String)
    requested = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    applied = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    status = Column(String, nullable=False)
    reason = Column(String)
    motion_observed = Column(Boolean)
    witness_reason = Column(String)
    witness = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    timeline = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    uno_session = Column(String)
    seq = Column(BigInteger)
    cmd_id = Column(String)
    started_at = Column(DateTime(timezone=True))
    ended_at = Column(DateTime(timezone=True))
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
    evidence_refs = Column(ARRAY(String), nullable=False, server_default=text("'{}'"))
    # Phase 6 (manual_migration_embodied_body_v2.sql). All nullable: an attended nudge sets none.
    why = Column(String)
    orion_session_id = Column(String)
    human_label = Column(String)
    label_by = Column(String)
    demo_kind = Column(String)
    applied_trace = Column(JSONB)
    trace_truncated = Column(Boolean)


class EmbodiedBodyEventSQL(Base):
    __tablename__ = "embodied_body_event"

    event_id = Column(String, primary_key=True)
    body_id = Column(String, nullable=False)
    node = Column(String)
    kind = Column(String, nullable=False)
    from_value = Column(String)
    to_value = Column(String)
    detail = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    observed_at = Column(DateTime(timezone=True), nullable=False)
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
