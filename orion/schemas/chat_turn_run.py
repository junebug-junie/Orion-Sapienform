"""chat.orion_turn: one of Juniper's Hub chat turns, run as an admitted durable run.

Design: docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md.

Before this, a Hub or harness-governor restart killed any chat turn in flight and nothing tried
it again. Moving chat onto durable-runs' single-step harness graph gives chat the same GPU pool
admission (at ``priority="interactive"``, ahead of system and background), retries, and restart
survival that consults, intention carries and session round-ups already have.

Each message gets a deterministic ``run_id`` (``chat-<chat_correlation_id>``): resubmitting the
same message through cortex-orch's durable front door hits the same run, and Hub's ``persist_as``
path writes every side effect keyed on ``chat_correlation_id`` (never the per-attempt id) with a
"done for this id" guard so retries cannot double-write.

ADDITIVE ``DurableWorkflowV1`` value on ``extra="forbid"`` / ``Literal`` models: deploy the state
consumers (orion-sql-writer, orion-hub, orion-actions) and orion-cortex-orch, then
orion-durable-runs; Hub submits last behind ``HUB_CHAT_DURABLE_ENABLED``.
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from orion.core.bus.bus_schemas import AttachmentRefV1

CHAT_ORION_TURN_WORKFLOW = "chat.orion_turn"
CHAT_ORION_TURN_NODES: tuple[str, ...] = ("harness_step", "finish")
CHAT_ORION_TURN_STEP_KEY = "turn"
# Hub's turn ``source`` for durable chat turns (gives resume_key ``chat-<id>:chat``).
CHAT_ORION_TURN_TAG = "chat"
CHAT_ORION_TURN_MESSAGE_MAX_CHARS = 120000


def chat_turn_run_id(chat_correlation_id: str) -> str:
    """Deterministic: one durable run per chat message. A resubmit of the same message is the same run."""
    cleaned = str(chat_correlation_id or "").strip()
    if not cleaned:
        raise ValueError("chat_correlation_id must be non-empty")
    return f"chat-{cleaned}"


class ChatOrionTurnBriefV1(BaseModel):
    """The turn's whole input. ``chat`` is a required literal so this brief can never be confused
    with another member of ``DurableRunRequestV1.brief``'s union (they all forbid unknown keys)."""

    model_config = ConfigDict(extra="forbid")

    chat: Literal["chat.orion_turn"]
    # The message's own id, stable across attempts; every Hub write keys on this id.
    chat_correlation_id: str = Field(min_length=1, max_length=128)
    # Juniper's Hub session id (used for continuity rehydration and persisted rows).
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=CHAT_ORION_TURN_MESSAGE_MAX_CHARS)
    # When the message reached Hub, on Hub's clock. Not the moment she pressed send: the page may wait up to 15 s
    # for its connection first (app.js waitForWebSocketOpen). It never re-sends an old message. Required: a retry runs minutes or hours later, and without this her
    # saved message would carry the attempt's start (issue #5805).
    sent_at: AwareDatetime
    mode: Literal["orion", "agent"] = "orion"
    fcc_model_label: Optional[str] = Field(default=None, max_length=200)
    client_meta: Optional[dict[str, Any]] = None
    # Content-addressed refs only, never raw image bytes.
    attachments: list[AttachmentRefV1] = Field(default_factory=list, max_length=16)
    # The step's budget per attempt (the attempt timer and Hub's turn limit derive from it).
    timeout_sec: float = Field(ge=60.0, le=7200.0)
    user_id: Optional[str] = Field(default=None, max_length=128)
    surface_context: Optional[dict[str, Any]] = None
    utterance_origin: Optional[Literal["juniper", "orion"]] = "juniper"
    turn_origin: Optional[str] = Field(default=None, max_length=64)
    chat_history_source: Optional[str] = Field(default=None, max_length=64)
    caller_outside_docker: bool = False
    disable_tts: bool = False

    @field_validator("chat_correlation_id", "session_id")
    @classmethod
    def _non_blank_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("identifier must not be blank")
        return cleaned

    @field_validator("chat_correlation_id")
    @classmethod
    def _uuid_id(cls, value: str) -> str:
        UUID(value)    # the saved-chat envelopes need one: refuse before a GPU is spent, not after
        return value
