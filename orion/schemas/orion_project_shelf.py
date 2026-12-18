"""Idea shelf and choosing-turn record (issue #5273).

``dig project idea|scope|start|choose|end`` publishes one event. sql-writer mirrors it.
Ideas are not projects: they have no folder and no slot.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

ORION_PROJECT_IDEA_KIND = "orion.project_idea.v1"
ORION_PROJECT_IDEA_CHANNEL = "orion:dig:project_idea"
ORION_PROJECT_CHOICE_KIND = "orion.project_choice.v1"
ORION_PROJECT_CHOICE_CHANNEL = "orion:dig:project_choice"

StartedBy = Literal["prime", "backstop"]


class OrionProjectIdeaV1(BaseModel):
    schema_version: Literal["orion.project_idea.v1"] = "orion.project_idea.v1"
    idea_id: str = Field(default_factory=lambda: f"idea_{uuid4().hex[:12]}")
    title: str
    why: str
    from_want_id: Optional[str] = None
    created_at: datetime
    created_corr: str = ""
    first_step: str = ""
    done_when: str = ""
    stop_when: str = ""
    needs_hecate: str = ""
    started_project_id: Optional[str] = None
    card_corr: Optional[str] = None
    started_corr: Optional[str] = None


class OrionProjectChoiceV1(BaseModel):
    schema_version: Literal["orion.project_choice.v1"] = "orion.project_choice.v1"
    choice_id: str = Field(default_factory=lambda: f"choice_{uuid4().hex[:12]}")
    shown_full: list[str] = Field(default_factory=list)
    shown_title: list[str] = Field(default_factory=list)
    rank_order: list[str] = Field(default_factory=list)
    unranked: list[str] = Field(default_factory=list)
    pick: str
    reason: str
    correlation_id: str
    started_by: StartedBy
    created_at: datetime
    changed: bool = False
