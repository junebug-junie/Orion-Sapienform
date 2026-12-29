"""Typed contracts for Orion's wonder sittings.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md.
No new bus channel, workflow, or service; these models define the binding carried on
HarnessRunRequestV1.wonder_binding and the Hub API / internal hand shapes.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

WonderSittingKind = Literal["open_out", "take_a_stand"]
WonderOutcome = Literal["page", "stand", "not_yet", "declined", "gave_up_waiting", "failed"]
WonderStandMove = Literal["first", "keep", "change", "let_go"]
WonderMeetingAnswer = Literal["fits", "against", "nothing_to_do_with_it"]
#: Hub's answer when Juniper is talking, or the body is busy, before a turn. Not a fault: the durable run waits and
#: carries on from the saved turns, and no attempt is spent (orion-durable-runs ``WAITS_FOR_QUIET``).
WONDER_NOT_IDLE = "wonder_not_idle_between_turns"

WonderLineState = Literal["queued", "gave_up_waiting", "no_tension", "sources_unread", "not_idle", "daily_cap", "cooldown", "off", "idle"]
WonderMoveLabel = Literal["parts", "borrowed", "agreeing", "settled", "vague", "open"]


class WonderBindingV1(BaseModel):
    """Carried on HarnessRunRequestV1.wonder_binding.

    Tells the governor and FCC motor: zero built-in tools, strict MCP config with ONLY
    orion-wonder, wonder_prefix instead of the ordinary prefix, no finalize judge or pre-turn
    probe, and redact prompt/reply/steps to ``wonder_turn:<sitting_id>:<turn_n>`` in traces
    and cockpit sightings.
    """

    model_config = ConfigDict(extra="ignore")

    sitting_id: str
    turn_n: int = Field(ge=1)
    turn_id: str
    kind: WonderSittingKind = "open_out"
    hub_url: str = ""
    token: str = ""
    place: str = "here"
    when: str = ""
    holding: str = ""
    allow_living_it: bool = False
    page_turn: bool = False  # this turn asks for the page: only its last message is the answer

    @property
    def trace_pointer(self) -> str:
        return f"wonder_turn:{self.sitting_id}:{self.turn_n}"


class WonderHandRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sitting_id: str
    turn_id: str
    token: str
    hand: Literal["remember", "reread", "see", "feel", "what_i_chose", "ask_juniper", "make_want", "hand_concern"]
    args: dict[str, Any] = Field(default_factory=dict)


class WonderHandResponseV1(BaseModel):
    model_config = ConfigDict(extra="ignore")

    words: str
    day: str = ""
    source: str = ""
    image_base64: Optional[str] = None
    mime_type: Optional[str] = None
    refused: bool = False


def redact_wonder_run_artifact(run: Any, pointer: str) -> Any:
    """Replace prompt/reply/draft words with the wonder_turn pointer before harness_turn_trace publish."""
    return run.model_copy(
        update={
            "final_text": pointer,
            "draft_text": pointer,
            "draft_preview_text": None,
            "memory_digest": None,
            "recall_debug": None,
            "reflection": None,
            "reading_receipts": [],
            "source_fetches": [],
        }
    )
