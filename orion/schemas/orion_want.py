"""Orion's wants: a want Orion said, in Orion's own words (issue #4693).

Spec: docs/superpowers/specs/2026-12-09-orions-wants-design.md.

Orion authors every row with ``python -P -m orion.dig want ...``. Nothing extracts a want from
chat text for Orion. Each command publishes one ``OrionWantEventV1`` on ``orion:dig:want``;
orion-sql-writer appends it to ``orion_want_event`` (insert-only). A want's current words and
status are its newest event; the older events are its history.

``turn_corr`` is the correlation id of the turn the command ran in (the harness sets
``ORION_TURN_CORRELATION_ID`` for the turn's Bash). For a chat turn it equals
``chat_history_log.correlation_id``, so a later turn can open what was said when the want was spoken.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ORION_WANT_KIND = "orion.want.v1"
ORION_WANT_CHANNEL = "orion:dig:want"

WANT_ID_RE = re.compile(r"want_[0-9a-f]{12}")
EVENT_ID_RE = re.compile(r"wantev_[0-9a-f]{12}")
MAX_WORDS_CHARS = 1000
MAX_BECAUSE_CHARS = 1000
MAX_ALSO_SUPERSEDES = 8

WantAction = Literal["spoke", "changed", "dropped"]
WantStatus = Literal["active", "dropped"]


def new_want_id() -> str:
    return f"want_{uuid4().hex[:12]}"


def new_event_id() -> str:
    return f"wantev_{uuid4().hex[:12]}"


class OrionWantEventV1(BaseModel):
    """One act on one want: spoke (a new want), changed (new words, same want), dropped (no longer wanted)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["orion.want.v1"] = "orion.want.v1"
    event_id: str = Field(default_factory=new_event_id)
    want_id: str
    action: WantAction
    # Orion's exact words for the want after this event (a drop repeats the words it drops).
    words: str = Field(min_length=1, max_length=MAX_WORDS_CHARS)
    because: str = Field(min_length=1, max_length=MAX_BECAUSE_CHARS)
    status: WantStatus
    at: datetime
    # The turn this command ran in; "" when it ran outside a turn (no ORION_TURN_CORRELATION_ID).
    turn_corr: str = Field(default="", max_length=128)
    # The event this one replaces (changed / dropped); None for spoke.
    supersedes_event_id: Optional[str] = None
    # Other heads this event also ends. Only when two turns answered the same version at once (a raced want):
    # one change or drop then supersedes every head, so the want has one head again and keeps all its history.
    also_supersedes: list[str] = Field(default_factory=list, max_length=MAX_ALSO_SUPERSEDES)

    @field_validator("want_id")
    @classmethod
    def _want_id(cls, v: str) -> str:
        if not WANT_ID_RE.fullmatch(v or ""):
            raise ValueError(f"want_id must match want_<12 hex>, got {v!r}")
        return v

    @field_validator("event_id")
    @classmethod
    def _event_id(cls, v: str) -> str:
        if not EVENT_ID_RE.fullmatch(v or ""):
            raise ValueError(f"event_id must match wantev_<12 hex>, got {v!r}")
        return v

    @field_validator("words", "because")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not str(v).strip():
            raise ValueError("must not be blank")
        return v

    @field_validator("at")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("at must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _shape(self) -> "OrionWantEventV1":
        if self.action == "spoke" and self.supersedes_event_id is not None:
            raise ValueError("a spoke event starts a want; it supersedes nothing")
        if self.action != "spoke" and not self.supersedes_event_id:
            raise ValueError(f"a {self.action} event names the event it supersedes")
        if self.supersedes_event_id is not None and not EVENT_ID_RE.fullmatch(self.supersedes_event_id):
            raise ValueError("supersedes_event_id must match wantev_<12 hex>")
        if self.also_supersedes:
            if self.action == "spoke":
                raise ValueError("a spoke event starts a want; it supersedes nothing")
            if any(not EVENT_ID_RE.fullmatch(x or "") for x in self.also_supersedes):
                raise ValueError("also_supersedes ids must match wantev_<12 hex>")
            if len(set(self.also_supersedes)) != len(self.also_supersedes) or \
                    self.supersedes_event_id in self.also_supersedes:
                raise ValueError("also_supersedes names each other head once, never supersedes_event_id again")
        if self.event_id == self.supersedes_event_id or self.event_id in self.also_supersedes:
            raise ValueError("an event never supersedes itself (the want would have no head)")
        want_status = "dropped" if self.action == "dropped" else "active"
        if self.status != want_status:
            raise ValueError(f"a {self.action} event leaves the want {want_status}, not {self.status}")
        return self
