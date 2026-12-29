from sqlalchemy import JSON, Column, DateTime, Index, Integer, String, Text
from sqlalchemy.sql import func

from app.db import Base


class SelfConceptHistorySQL(Base):
    __tablename__ = "self_concept_history"

    entry_id = Column(String, primary_key=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    concept_id = Column(String, nullable=False)
    version = Column(Integer, nullable=False, default=1)
    content = Column(Text, nullable=False)
    # Generic JSON (not the Postgres-only JSONB dialect type) -- portable
    # across sqlite, which the real end-to-end write-path test uses; nothing
    # here needs JSONB-specific indexing/querying.
    evidence_refs = Column(JSON, nullable=True)
    produced_by = Column(String, nullable=False)
    # Nullable. Only self:definition / self:body rows written after the supersede/patch1 migrations set them.
    prior_entry_id = Column(String, nullable=True)
    retest_outcome = Column(String, nullable=True)
    change_note = Column(Text, nullable=True)
    change_note_by = Column(Text, nullable=True)
    # Nullable. Stamped in place by Hub when a self.now sitting reaffirms this standing row
    # (issue #5527) instead of appending a photocopy version.
    reaffirmed_at = Column(DateTime(timezone=True), nullable=True)
    reaffirmed_count = Column(Integer, nullable=True)
    reaffirmed_run_id = Column(Text, nullable=True)
    # reaffirmed_run_ids (text[]) is written by Hub's raw UPDATE, not by this insert model.
    # The sqlite write-path tests create this table from the model, and ARRAY is Postgres-only.
    # withdrawn_at and withdrawn_reason are Hub's too: it stamps them when Orion takes an answer back.

    __table_args__ = (
        Index("idx_self_concept_history_created_at", "created_at"),
        Index("idx_self_concept_history_concept_id", "concept_id"),
    )
