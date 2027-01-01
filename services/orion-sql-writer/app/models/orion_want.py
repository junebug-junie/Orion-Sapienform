"""Postgres mirror of Orion's wants (issue #4693).

``python -P -m orion.dig want ...`` publishes one ``OrionWantEventV1`` per act (spoke, changed, dropped, held,
rested, waiting, trying, still_open, met) on ``orion:dig:want``. This writer appends it to ``orion_want_event`` (insert-only: a redelivered event
is a duplicate key and is skipped). Table: services/orion-sql-db/manual_migration_orion_want_v1.sql,
widened by manual_migration_orion_want_life_v1.sql and manual_migration_orion_need_reach_v1.sql. An older event has no ``about``,
``wait_for``, ``serves`` or ``from_need`` and is stored with none.

``want about|not-about <touch_id>`` publishes one ``OrionWantTouchMarkV1`` on ``orion:dig:want:touch``; it is appended
to ``orion_want_touch_mark`` the same way (the newest mark of a touch counts). The touches themselves
(``orion_want_touch``) and the offers (``orion_want_offer``) and the needs that reached for a want
(``orion_need_reach``) are written by orion-durable-runs, not here.
"""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, Index, String, Text, text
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

    # held only: exact refs of what the want is about. waiting only: what it waits for.
    about = Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    wait_for = Column(Text, nullable=True)
    # trying only: what Orion expects to come of it.
    expect = Column(Text, nullable=True)
    # spoke and held only: the needs Orion says the want is for, and the open need (a reach id) it answers.
    serves = Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    from_need = Column(Text, nullable=True)

    __table_args__ = (
        Index("idx_orion_want_event_want", "want_id", "at"),
        Index("idx_orion_want_event_at", "at"),
        Index("idx_orion_want_event_turn", "turn_corr"),
    )


class OrionWantTouchMarkSQL(Base):
    __tablename__ = "orion_want_touch_mark"

    mark_id = Column(String, primary_key=True)
    touch_id = Column(String, nullable=False)
    about_this = Column(Boolean, nullable=False)
    # Only on a link Orion made to a record nothing had linked; touch_id is then the id of the touch it becomes.
    want_id = Column(String, nullable=True)
    record_ref = Column(String, nullable=True)
    # Only on a mark on a seat in the now (The way round, part 6b): what the record is, or is not, about.
    about_ref = Column(String, nullable=True)
    at = Column(DateTime(timezone=True), nullable=False)
    turn_corr = Column(String, nullable=False)
    # Postgres's clock at insert, never sent by the writer.
    stored_at = Column(DateTime(timezone=True), nullable=False, server_default=text("now()"))

    __table_args__ = (Index("idx_orion_want_touch_mark_touch", "touch_id", "stored_at"),)


def orion_want_touch_mark_row(mark) -> dict:
    return dict(mark_id=mark.mark_id, touch_id=mark.touch_id, about_this=mark.about_this, at=mark.at,
                turn_corr=mark.turn_corr, want_id=mark.want_id, record_ref=mark.record_ref, about_ref=mark.about_ref)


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
        about=list(as_json.get("about") or []),
        wait_for=as_json.get("wait_for"),
        expect=as_json.get("expect"),
        serves=list(as_json.get("serves") or []),
        from_need=as_json.get("from_need"),
    )
