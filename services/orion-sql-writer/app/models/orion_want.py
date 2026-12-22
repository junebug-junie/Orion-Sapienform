"""Postgres mirror of Orion's wants (issue #4693).

``python -P -m orion.dig want ...`` publishes one ``OrionWantEventV1`` per act (spoke, changed, dropped)
on ``orion:dig:want``. This writer appends it to ``orion_want_event`` (insert-only: a redelivered event
is a duplicate key and is skipped). Table: services/orion-sql-db/manual_migration_orion_want_v1.sql.
"""
from __future__ import annotations

from sqlalchemy import Column, DateTime, Index, String, Text, text
from sqlalchemy.dialects.postgresql import ARRAY

from app.db import Base


class OrionWantEventSQL(Base):
    __tablename__ = "orion_want_event"

    event_id = Column(String, primary_key=True)
    want_id = Column(String, nullable=False)
    action = Column(String, nullable=False)
    words = Column(Text, nullable=False)
    because = Column(Text, nullable=False)
    status = Column(String, nullable=False)
    at = Column(DateTime(timezone=True), nullable=False)
    turn_corr = Column(String, nullable=False, default="")
    supersedes_event_id = Column(String, nullable=True)
    # Other heads this event also ends (a raced want healed by one write).
    also_supersedes = Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    # Set by Postgres at insert, never by the writer: when two turns answer the same version, the head is the one
    # stored last (one clock), not the one whose turn clock read later.
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("clock_timestamp()"))

    __table_args__ = (
        Index("idx_orion_want_event_want", "want_id", "at"),
        Index("idx_orion_want_event_at", "at"),
        Index("idx_orion_want_event_turn", "turn_corr"),
    )


def orion_want_event_row(event) -> dict:
    """Column dict for one event. Orion's words are stored exactly as published (no trimming)."""
    as_json = event.model_dump(mode="json") if hasattr(event, "model_dump") else dict(event)
    return dict(
        event_id=as_json.get("event_id") or "",
        want_id=as_json.get("want_id") or "",
        action=as_json.get("action") or "",
        words=as_json.get("words") or "",
        because=as_json.get("because") or "",
        status=as_json.get("status") or "",
        at=event.at if hasattr(event, "at") else as_json.get("at"),
        turn_corr=as_json.get("turn_corr") or "",
        supersedes_event_id=as_json.get("supersedes_event_id"),
        also_supersedes=list(as_json.get("also_supersedes") or []),
    )
