from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer

from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.repair_evidence import RepairEvidenceV1


class TurnWindowMessageV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # brought: other people's words Juniper brought with the message before it (orion/schemas/carried.py). Only the harness
    # request carries it. A governor from before it refuses the turn, so Hub first asks its /health (Hub scripts/carried_words.py).
    role: Literal["user", "assistant", "system", "brought"]
    content: str = Field(min_length=1)
    # When the message was said, if a real timestamp exists for it (the Hub's
    # receive time for a live websocket turn, or chat_history_log.created_at
    # for a rehydrated one). None means "unknown" -- never invented. Rendered
    # into the harness RECENT CONVERSATION block (orion/harness/prefix.py) so
    # the motor can tell order and elapsed time apart.
    at: datetime | None = None
    # True when this line came from one of Juniper's other browser sessions
    # (the cross-chat blend, 2026-12-13-hub-cross-chat-blend design). The Hub
    # marks it; build_turn_window copies it; format_recent_turns renders the
    # words "other chat" and changes the block header. Declared here because
    # this model forbids unknown fields. None means "not marked" -- never
    # invented.
    other_chat: bool | None = None
    # Hub runs one chat turn per compute lane at once (Hub scripts/turn_lanes.py). True on
    # Juniper's message while another of Orion's turns is still answering it, so this turn
    # knows an answer is on its way. Rendered by format_recent_turns.
    still_answering: bool | None = None
    # On a reply that landed after other messages: how the message it answers starts.
    answers: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unknown_at(self, handler):  # type: ignore[no-untyped-def]
        # Every consumer of this model validates with extra="forbid". Dropping
        # `at` when it is None keeps payloads that carry no timestamp (every
        # pre-turn appraisal request) byte-identical to before this field
        # existed, so an un-rebuilt consumer never sees a key it would reject.
        # Same rule for other_chat: omitted when false/None, so an
        # un-rebuilt consumer never sees the new key at all.
        data = handler(self)
        if isinstance(data, dict):
            if data.get("at") is None:
                data.pop("at", None)
            if not data.get("other_chat"):
                data.pop("other_chat", None)
            for key in ("still_answering", "answers"):
                if not data.get(key):
                    data.pop(key, None)
        return data


class PreTurnAppraisalOptionsV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fail_closed: bool = True
    timeout_ms: int = Field(default=60000, ge=100, le=180000)
    max_turns: int = Field(default=8, ge=1, le=32)


class PreTurnAppraisalRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: str
    session_id: str
    turn_window: list[TurnWindowMessageV1]
    paradigms_requested: list[str] = Field(default_factory=lambda: ["repair_pressure"])
    contract_before: dict[str, Any] = Field(default_factory=lambda: {"mode": "default"})
    options: PreTurnAppraisalOptionsV1 = Field(default_factory=PreTurnAppraisalOptionsV1)
    # The turn's GPU pool hold, when it has one (durable/background turns: world-pulse reads,
    # curiosity, field notes). cortex-exec then runs the probe ON that seat (route `agent` + this
    # ref; orion.llm.resource_lease.held_call_route) instead of the small `quick_turn` lane. None
    # (Juniper's chat turns) keeps `quick_turn`. Added 2026-11-12: consumer-first deploy --
    # cortex-exec must accept this field before the Hub sends it.
    gpu_lease: GpuLeaseRefV1 | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_gpu_lease(self, handler):  # type: ignore[no-untyped-def]
        # extra="forbid" on every consumer: a request with no hold stays byte-identical to before
        # this field existed, so an un-rebuilt cortex-exec never sees `gpu_lease: null` on
        # Juniper's turns. Only a held turn's request carries the key.
        data = handler(self)
        if isinstance(data, dict) and data.get("gpu_lease") is None:
            data.pop("gpu_lease", None)
        return data


class TurnAppraisalParadigmSliceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    appraisal_kind: Literal["repair_pressure"]
    level: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    dimensions: dict[str, float] = Field(default_factory=dict)
    evidence: list[RepairEvidenceV1] = Field(default_factory=list)
    contract_delta: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class TurnAppraisalBundleV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    correlation_id: str
    paradigms: dict[str, TurnAppraisalParadigmSliceV1] = Field(default_factory=dict)
    metadata_attachments: dict[str, Any] = Field(default_factory=dict)
    grammar_scalars: dict[str, dict[str, float]] = Field(default_factory=dict)
    failed_paradigms: list[str] = Field(default_factory=list)
    # Why each failed paradigm produced no reading, e.g. {"repair_pressure": "shed:cabinet_hot"}
    # (the GPU pool refused the probe), "llm_unavailable" (empty reply), "TimeoutError".
    # A failed paradigm has NO slice in `paradigms`: its level is unknown, never 0.0.
    failure_reasons: dict[str, str] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _omit_empty_failure_reasons(self, handler):  # type: ignore[no-untyped-def]
        # Every consumer validates with extra="forbid" (Hub, orion-thought via the stance
        # request). Dropping the key when empty keeps a successful bundle byte-identical to
        # before this field existed, so an un-rebuilt consumer only ever sees it on a turn whose
        # appraisal already failed.
        data = handler(self)
        if isinstance(data, dict) and not data.get("failure_reasons"):
            data.pop("failure_reasons", None)
        return data
