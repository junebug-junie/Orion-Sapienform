"""Body car free roam tables (services/orion-sql-db/manual_migration_body_roam_v1.sql).

Same columns and defaults as the migrations, in the same order, so Base.metadata.create_all at boot and the
migrations build the same table in either order. Written only by app/body_roam_persist.py.

body_place and body_roam_motion_model are in the same migration but are not here: orion-body-roam writes them.
"""
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, text
from sqlalchemy.dialects.postgresql import JSONB

from app.db import Base


class EmbodiedRoamSegmentSQL(Base):
    __tablename__ = "embodied_roam_segment"

    segment_id = Column(String, primary_key=True)
    roam_id = Column(String, nullable=False)
    lease_id = Column(String, nullable=False)
    seq_no = Column(Integer, nullable=False)
    started_by = Column(String, nullable=False)
    intent = Column(String, nullable=False)
    why = Column(String)
    correlation_id = Column(String)
    started_at = Column(DateTime(timezone=True), nullable=False)
    ended_at = Column(DateTime(timezone=True), nullable=False)
    uno_session = Column(String)
    speed_ceiling = Column(Integer, nullable=False)
    trace = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    events = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    driven_share = Column(Float, nullable=False)
    shift_px_total = Column(Float, nullable=False)
    stuck_count = Column(Integer, nullable=False, server_default=text("0"))
    escapes = Column(Integer, nullable=False, server_default=text("0"))
    decision_ids = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    look_before = Column(String)
    look_after = Column(String)
    roam_ended_reason = Column(String)
    node = Column(String)
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
    # Added by manual_migration_body_roam_sense_trace_v1.sql.
    sense_trace = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))


class BodyRoamDecisionSQL(Base):
    __tablename__ = "body_roam_decision"

    decision_id = Column(String, primary_key=True)
    roam_id = Column(String, nullable=False)
    correlation_id = Column(String)
    decided_at = Column(DateTime(timezone=True), nullable=False)
    intent = Column(String, nullable=False)
    look_sha256 = Column(String)
    look_taken_at = Column(DateTime(timezone=True))
    caption = Column(String)
    place_id = Column(String)
    place_is_new = Column(Boolean)
    options = Column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    chosen_by = Column(String, nullable=False)
    chosen = Column(String)
    probabilities = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    kev_latency_ms = Column(Float)
    bias = Column(Float)
    pace = Column(String)
    outcome = Column(String, nullable=False)
    timings_ms = Column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))
    # Added by manual_migration_body_house_map_v1.sql. none_as_null: a field the planner left out is SQL NULL, not
    # the JSON word null, so "IS NULL" finds it. orion-body-roam blanks these when Orion forgets a place.
    look_embedding = Column(JSONB(none_as_null=True))
    embedding_model = Column(String)
    belief = Column(JSONB(none_as_null=True))
    place_sure = Column(Boolean)
    route_guess = Column(JSONB(none_as_null=True))
    place_refused = Column(Boolean)
    map_state = Column(String)
