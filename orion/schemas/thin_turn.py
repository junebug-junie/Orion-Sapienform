"""The thin turn: Orion answers in a few seconds from a short reply, and thinks further when the turn asks for it.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md. Two doors use it: the car's clock lines and
Fluid in Hub. The code that runs it is ``orion/hub/thin_turn.py``.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# thin_reply: the short reply is the whole answer. thin_then_deep: it is spoken first and the unified turn follows as a
# linked reply. escalate: no short reply; the unified turn answers, as before this existed.
TurnDepth = Literal["thin_reply", "thin_then_deep", "escalate"]
ThinSurface = Literal["car", "desk"]

THIN_REPLY = "thin_reply"
THIN_THEN_DEEP = "thin_then_deep"
ESCALATE = "escalate"

# The verb and the gateway route of the short path. The route is named by the caller, never picked by the gateway.
THIN_REPLY_VERB = "thin_reply"
THIN_STANCE_ROUTE = "quick_turn"
# Two spoken sentences. A longer answer is not a thin reply: it is cut nowhere, it escalates.
THIN_REPLY_MAX_CHARS = 600


class TurnDepthV1(BaseModel):
    """Which path answered one turn, and why. ``reason`` is a code word, never her words."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["turn.depth.v1"] = "turn.depth.v1"
    correlation_id: str = Field(min_length=1, max_length=128)
    depth: TurnDepth
    reason: str = Field(min_length=1, max_length=120)
    surface: ThinSurface
    # The first reply's id, on the linked deeper reply only.
    parent_correlation_id: Optional[str] = Field(default=None, max_length=128)


class ThinTurnKeptV1(BaseModel):
    """Hub answered Juniper with this thin stance, so it counts as Orion's. Nothing is sent for one that was thrown away."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["thin.turn.kept.v1"] = "thin.turn.kept.v1"
    # The chat turn, under which the kept writes are stored.
    correlation_id: str = Field(min_length=1, max_length=128)
    # The id the stance and the short reply were asked under.
    thin_correlation_id: str = Field(min_length=1, max_length=128)
    # Orion's words when the short reply said no after the stance had said go on: the decision was that no.
    reply_refusal: Optional[str] = Field(default=None, max_length=THIN_REPLY_MAX_CHARS)


class ThinReplyV1(BaseModel):
    """What the thin_reply verb answered. An empty reply can not be built as speech: the caller escalates instead."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["thin.reply.v1"] = "thin.reply.v1"
    disposition: Literal["speak", "refuse", "escalate"]
    text: str = Field(default="", max_length=THIN_REPLY_MAX_CHARS)
    # The stance event the reply was written from.
    stance_ref: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _words_when_spoken(self) -> "ThinReplyV1":
        self.text = "" if self.disposition == "escalate" else self.text.strip()
        if self.disposition != "escalate" and not self.text:
            raise ValueError("a thin reply that speaks or refuses needs words")
        return self
