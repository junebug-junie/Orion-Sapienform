"""Postgres mirror of the idea shelf and the choosing-turn record (issue #5273).

``dig project idea|scope|start`` publishes ``OrionProjectIdeaV1`` (one row, merged on idea_id).
``dig project choose`` publishes ``OrionProjectChoiceV1`` (one row per turn).
Table: services/orion-sql-db/manual_migration_orion_project_v6.sql.
"""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, String, Text, text
from sqlalchemy.dialects.postgresql import ARRAY

from app.db import Base


class OrionProjectIdeaSQL(Base):
    __tablename__ = "orion_project_idea"

    idea_id = Column(String, primary_key=True)
    title = Column(Text, nullable=False)
    why = Column(Text, nullable=False)
    from_want_id = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)
    created_corr = Column(Text, nullable=False, default="")
    first_step = Column(Text, nullable=False, default="")
    done_when = Column(Text, nullable=False, default="")
    stop_when = Column(Text, nullable=False, default="")
    needs_hecate = Column(Text, nullable=False, default="")
    started_project_id = Column(Text, nullable=True)
    card_corr = Column(Text, nullable=True)
    started_corr = Column(Text, nullable=True)


class OrionProjectChoiceSQL(Base):
    __tablename__ = "orion_project_choice"

    choice_id = Column(String, primary_key=True)
    shown_full = Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    shown_title = Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    rank_order = Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    unranked = Column(ARRAY(Text), nullable=False, server_default=text("'{}'"))
    pick = Column(Text, nullable=False)
    reason = Column(Text, nullable=False)
    correlation_id = Column(Text, nullable=False)
    started_by = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)
    changed = Column(Boolean, nullable=False)


def _dump(event) -> dict:
    return event.model_dump(mode="json") if hasattr(event, "model_dump") else dict(event)


def _when(event, key: str):
    return getattr(event, key) if hasattr(event, key) else _dump(event).get(key)


_IDEA_KEEP = (
    "started_project_id", "started_corr", "card_corr",
    "first_step", "done_when", "stop_when", "needs_hecate",
)


def prepare_idea_write(sess, data: dict) -> dict:
    """A redelivered idea or scope event must not wipe a start or a filled card.

    An empty incoming field keeps the stored value. A new row has nothing to keep.
    """
    out = dict(data)
    iid = str(out.get("idea_id") or "")
    if not iid:
        return out
    row = sess.execute(text(
        "SELECT started_project_id, started_corr, card_corr, first_step, done_when, "
        "stop_when, needs_hecate FROM orion_project_idea WHERE idea_id = :iid"
    ), {"iid": iid}).fetchone()
    if row is None:
        return out
    for i, key in enumerate(_IDEA_KEEP):
        if not out.get(key) and row[i]:
            out[key] = row[i]
    return out


def orion_project_idea_row(event) -> dict:
    raw = _dump(event)
    return dict(
        idea_id=raw.get("idea_id") or "",
        title=raw.get("title") or "",
        why=raw.get("why") or "",
        from_want_id=raw.get("from_want_id") or None,
        created_at=_when(event, "created_at"),
        created_corr=raw.get("created_corr") or "",
        first_step=raw.get("first_step") or "",
        done_when=raw.get("done_when") or "",
        stop_when=raw.get("stop_when") or "",
        needs_hecate=raw.get("needs_hecate") or "",
        started_project_id=raw.get("started_project_id") or None,
        card_corr=raw.get("card_corr") or None,
        started_corr=raw.get("started_corr") or None,
    )


def orion_project_choice_row(event) -> dict:
    raw = _dump(event)
    return dict(
        choice_id=raw.get("choice_id") or "",
        shown_full=list(raw.get("shown_full") or []),
        shown_title=list(raw.get("shown_title") or []),
        rank_order=list(raw.get("rank_order") or []),
        unranked=list(raw.get("unranked") or []),
        pick=raw.get("pick") or "",
        reason=raw.get("reason") or "",
        correlation_id=raw.get("correlation_id") or "",
        started_by=raw.get("started_by") or "",
        created_at=_when(event, "created_at"),
        changed=bool(raw.get("changed")),
    )
