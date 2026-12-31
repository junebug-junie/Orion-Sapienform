"""Orion project rows (safe-sandbox Swing B slice 1).

Governor ``dig project`` publishes lifecycle events; sql-writer mirrors to ``orion_project``.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

ORION_PROJECT_KIND = "orion.project.v1"
ORION_PROJECT_CHANNEL = "orion:dig:project"

ProjectStatus = Literal["active", "paused", "closed"]


class OrionProjectV1(BaseModel):
    schema_version: Literal["orion.project.v1"] = "orion.project.v1"
    project_id: str = Field(default_factory=lambda: f"proj_{uuid4().hex[:12]}")
    title: str
    why: str = ""
    status: ProjectStatus = "active"
    workdir: str
    opened_at: datetime
    closed_at: Optional[datetime] = None
    last_step_corr: str = ""
    opened_corr: str = ""  # turn correlation id that opened the project (slice 1)
    # Choosing turn (issue #5273). Absent on an older event. The writer keeps a stored value when these arrive empty.
    idea_id: Optional[str] = None
    close_note: Optional[str] = None
    close_corr: Optional[str] = None
    # The want this project came from (life of a want, 2026-12-24). The writer keeps a stored value when it arrives empty.
    from_want_id: Optional[str] = None