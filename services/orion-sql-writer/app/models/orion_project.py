"""Postgres mirror of Orion projects (safe-sandbox Swing B slice 1)."""
from __future__ import annotations

from sqlalchemy import Column, DateTime, Index, String, Text

from app.db import Base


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

    __table_args__ = (
        Index("idx_orion_project_status", "status"),
        Index("idx_orion_project_opened", "opened_at"),
    )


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
    )