"""Postgres mirror of Orion projects (safe-sandbox Swing B slice 1).

Live open and close arrive as ``OrionProjectV1`` on the bus. This writer assigns
``active_slot`` (1..3) under the same advisory lock ``orion.dig.project`` uses,
and clears the slot when the row closes. A NULL slot on an active row would
escape the unique partial index.
"""
from __future__ import annotations

from sqlalchemy import Column, DateTime, Index, SmallInteger, String, Text, text

from app.db import Base

# Keep equal to orion.dig.project.ACTIVE_SLOT_LOCK / ACTIVE_SLOTS.
ACTIVE_SLOT_LOCK = 4462002
ACTIVE_SLOTS = (1, 2, 3)
MAX_ACTIVE = 3


class ProjectSlotFull(RuntimeError):
    """No free active slot. The row is not written."""


class OrionProjectSQL(Base):
    __tablename__ = "orion_project"

    project_id = Column(String, primary_key=True)
    title = Column(String, nullable=False)
    why = Column(Text, nullable=False, default="")
    status = Column(String, nullable=False)
    workdir = Column(String, nullable=False)
    opened_at = Column(DateTime(timezone=True), nullable=False)
    closed_at = Column(DateTime(timezone=True), nullable=True)
    last_step_corr = Column(String, nullable=False, default="")
    opened_corr = Column(String, nullable=False, default="")
    active_slot = Column(SmallInteger, nullable=True)
    idea_id = Column(String, nullable=True)
    close_note = Column(Text, nullable=True)

    __table_args__ = (
        Index("idx_orion_project_status", "status"),
        Index("idx_orion_project_opened", "opened_at"),
        Index("uq_orion_project_idea", "idea_id", unique=True, postgresql_where=text("idea_id IS NOT NULL")),
    )


class OrionProjectIdeaSQL(Base):
    """One idea on Orion's shelf (manual_migration_orion_project_v6.sql). A scope card rewrites the whole row."""

    __tablename__ = "orion_project_idea"

    idea_id = Column(String, primary_key=True)
    title = Column(Text, nullable=False)
    why = Column(Text, nullable=False)
    from_want_id = Column(String, nullable=True)
    written_corr = Column(String, nullable=False, default="")
    written_at = Column(DateTime(timezone=True), nullable=False)
    first_step = Column(Text, nullable=True)
    done_when = Column(Text, nullable=True)
    stop_when = Column(Text, nullable=True)
    needs_hecate = Column(Text, nullable=True)
    card_at = Column(DateTime(timezone=True), nullable=True)


def orion_project_idea_row(idea) -> dict:
    """Column dict for one idea: its words exactly as published, its times as datetimes."""
    return {c.name: getattr(idea, c.name) for c in OrionProjectIdeaSQL.__table__.columns}


def prepare_project_write(sess, data: dict) -> dict:
    """Slot for an active merge, or NULL when the row is not active.

    An active row that already holds a slot keeps it (a redelivered open).
    A new active row takes the lowest free slot in 1..3. No free slot raises
    ``ProjectSlotFull`` so a fourth active project is not inserted with a NULL
    slot. Close (and any other non-active status) clears the slot.
    """
    out = dict(data)
    status = str(out.get("status") or "")
    if status != "active":
        out["active_slot"] = None
        return out
    sess.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": ACTIVE_SLOT_LOCK})
    pid = str(out.get("project_id") or "")
    existing = sess.execute(
        text("SELECT status, active_slot FROM orion_project WHERE project_id = :pid"),
        {"pid": pid},
    ).fetchone()
    if existing is not None and str(existing[0]) == "active" and existing[1] is not None:
        out["active_slot"] = int(existing[1])
        return out
    used_rows = sess.execute(text(
        "SELECT active_slot FROM orion_project "
        "WHERE status = 'active' AND active_slot IS NOT NULL"
    )).fetchall()
    used = {int(row[0]) for row in used_rows if row[0] is not None}
    counted = sess.execute(text(
        "SELECT count(*) FROM orion_project WHERE status = 'active'"
    )).fetchone()
    active_n = int(counted[0]) if counted else 0
    already_active = existing is not None and str(existing[0]) == "active"
    newcomers = 0 if already_active else 1
    free = [slot for slot in ACTIVE_SLOTS if slot not in used]
    if active_n + newcomers > MAX_ACTIVE or not free:
        raise ProjectSlotFull(
            f"refused: no free active_slot (slots 1..{MAX_ACTIVE}; already {active_n} active)"
        )
    out["active_slot"] = free[0]
    return out


def orion_project_row(project) -> dict:
    as_json = project.model_dump(mode="json") if hasattr(project, "model_dump") else dict(project)
    return dict(
        project_id=as_json.get("project_id") or "",
        title=as_json.get("title") or "",
        why=as_json.get("why") or "",
        status=as_json.get("status") or "",
        workdir=as_json.get("workdir") or "",
        opened_at=project.opened_at if hasattr(project, "opened_at") else as_json.get("opened_at"),
        closed_at=project.closed_at if hasattr(project, "closed_at") else as_json.get("closed_at"),
        last_step_corr=as_json.get("last_step_corr") or "",
        opened_corr=as_json.get("opened_corr") or "",
        idea_id=as_json.get("idea_id") or None,
        close_note=as_json.get("close_note") or None,
    )