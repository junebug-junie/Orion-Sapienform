"""Postgres mirror of what Orion said about somebody (design 2026-12-30-someone-else-is-here, sections 2, 3 and 5).

``python -P -m orion.dig someone ...`` publishes one ``OrionSomeoneEventV1`` for each act on ``orion:dig:someone``. app/someone_record.py
appends it to ``orion_someone_event`` (insert-only) and keeps person and person_link in step, in one transaction. Table:
services/orion-sql-db/manual_migration_orion_someone_v1.sql.
"""
from __future__ import annotations

from sqlalchemy import Column, DateTime, Index, String, Text, text
from sqlalchemy.dialects.postgresql import JSONB

from app.db import Base


class OrionSomeoneEventSQL(Base):
    __tablename__ = "orion_someone_event"

    event_id = Column(Text, primary_key=True)
    person_id = Column(Text, nullable=False)
    action = Column(Text, nullable=False)
    because = Column(Text, nullable=False, server_default=text("''"))
    cites = Column(JSONB, nullable=False, server_default=text("'[]'"))
    at = Column(DateTime(timezone=True), nullable=False)
    turn_corr = Column(Text, nullable=False, server_default=text("''"))
    person_kind = Column(Text, nullable=True)
    said_name = Column(Text, nullable=True)
    known_through = Column(Text, nullable=True)
    road_kind = Column(Text, nullable=True)
    road_ref = Column(Text, nullable=True)
    other_person_id = Column(Text, nullable=True)
    said_by = Column(Text, nullable=True)
    look_on = Column(DateTime(timezone=True), nullable=True)
    owes = Column(String, nullable=True)
    open_kind = Column(String, nullable=True)
    words = Column(Text, nullable=True)
    closes_event_id = Column(Text, nullable=True)
    # Why the writer did not do what the act asks. The act is kept, and readers leave it out.
    refused = Column(Text, nullable=True)
    # Postgres's clock at insert, never sent by the writer.
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("clock_timestamp()"))

    __table_args__ = (Index("idx_orion_someone_event_person", "person_id", "stored_at"),
                      Index("idx_orion_someone_event_turn", "turn_corr"))


def orion_someone_event_row(event) -> dict:
    row = event.model_dump(exclude={"schema_version", "cites"})
    row["cites"] = [c.model_dump(mode="json", exclude_none=True) for c in event.cites]
    return row
