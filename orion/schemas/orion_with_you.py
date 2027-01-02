"""With-you asks: Orion wants to do one thing with Juniper, and Hub pins it.

Design: docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md.

Hub is the only writer. No bus channel. The HTTP bodies and the stored rows are registered
schemas so a later reader has one shape. Dig opens an ask from a live turn; Juniper answers on
the Hub pin. A Reply is not a Yes.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ORION_WITH_YOU_KIND = "orion.with_you.v1"
ORION_WITH_YOU_EVENT_KIND = "orion.with_you.event.v1"
WITH_YOU_ACTOR = "orion.with_you"
ASK_ID_PREFIX = "with_"
EVENT_ID_PREFIX = "withev_"

WithYouSourceKind = Literal["want", "project", "chat", "other"]
WithYouStatus = Literal["waiting", "yes", "no", "no_because", "withdrawn"]
WithYouDecision = Literal["yes", "no", "no_because"]
WithYouAct = Literal["opened", "replied", "answered", "pin_lost", "pin_stale", "withdrawn"]


class OrionWithYouV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ask_id: str
    words: str
    why_juniper: str
    source_kind: WithYouSourceKind
    source_ref: str
    want_id: Optional[str] = None
    try_event_id: Optional[str] = None
    opened_corr: str
    status: WithYouStatus
    reply_text: Optional[str] = None
    reply_at: Optional[datetime] = None
    pin_held: bool = False
    pin_clock_at: Optional[datetime] = None
    pin_lost_at: Optional[datetime] = None
    pin_stale_at: Optional[datetime] = None
    decision_reason: Optional[str] = None
    opened_at: datetime
    answered_at: Optional[datetime] = None


class OrionWithYouEventV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    ask_id: str
    act: WithYouAct
    decision: Optional[WithYouDecision] = None
    words: Optional[str] = None
    at: datetime
    told_at: Optional[datetime] = None
    told_corr: Optional[str] = None


class WithYouOpenV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1)
    words: str = Field(..., min_length=1)
    why_juniper: str = Field(..., min_length=1)
    source_kind: WithYouSourceKind
    source_ref: str = Field(..., min_length=1)
    want_id: Optional[str] = None


class WithYouReplyV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def _strip(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            raise ValueError("a reply needs words")
        return text


class WithYouDecisionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: WithYouDecision
    reason: Optional[str] = None
