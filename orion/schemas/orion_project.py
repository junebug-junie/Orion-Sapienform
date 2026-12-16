"""Orion's projects and the ideas they start from (safe-sandbox Swing B slice 1; project choice part 2, issue #5273).

Governor ``dig project`` publishes; sql-writer mirrors to ``orion_project`` and ``orion_project_idea``.
An idea is not a project: no folder, no slot. A started idea is the ``orion_project`` row that names it.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

ORION_PROJECT_KIND = "orion.project.v1"
ORION_PROJECT_CHANNEL = "orion:dig:project"
ORION_PROJECT_IDEA_KIND = "orion.project.idea.v1"
ORION_PROJECT_IDEA_CHANNEL = "orion:dig:project_idea"

# Every step's prompt repeats the title, the why and the card.
TITLE_MAX_CHARS = 200
WHY_MAX_CHARS = 2000
CARD_MAX_CHARS = 500
CLOSE_NOTE_MAX_CHARS = 1000
# The scope card: all four or none. Code checks they are filled in, never whether they are good.
CARD_FIELDS = ("first_step", "done_when", "stop_when", "needs_hecate")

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
    idea_id: Optional[str] = None  # the idea it started from. None on a project opened before the shelf existed
    close_note: Optional[str] = None  # "done: ...", "dropped: ..." or "paused: ...", in Orion's words


class OrionProjectIdeaV1(BaseModel):
    """One idea on Orion's shelf, with its scope card once Orion has written one. Every event carries the whole row."""

    schema_version: Literal["orion.project.idea.v1"] = "orion.project.idea.v1"
    idea_id: str = Field(default_factory=lambda: f"idea_{uuid4().hex[:12]}", pattern=r"^idea_[0-9a-f]{12}$")
    title: str = Field(min_length=1, max_length=TITLE_MAX_CHARS)
    why: str = Field(min_length=1, max_length=WHY_MAX_CHARS)
    from_want_id: Optional[str] = None  # orion_want_event.want_id, never want_ledger
    written_corr: str = ""
    written_at: datetime
    first_step: Optional[str] = Field(default=None, max_length=CARD_MAX_CHARS)
    done_when: Optional[str] = Field(default=None, max_length=CARD_MAX_CHARS)
    stop_when: Optional[str] = Field(default=None, max_length=CARD_MAX_CHARS)
    needs_hecate: Optional[str] = Field(default=None, max_length=CARD_MAX_CHARS)  # words; "no" is an answer
    card_at: Optional[datetime] = None

    @model_validator(mode="after")
    def _card_is_whole_or_absent(self) -> "OrionProjectIdeaV1":
        filled = [bool((getattr(self, name) or "").strip()) for name in CARD_FIELDS]
        if any(filled) != all(filled) or any(filled) != (self.card_at is not None):
            raise ValueError("a scope card needs all of " + ", ".join(CARD_FIELDS) + " and card_at, or none of them")
        return self