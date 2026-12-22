from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatStanceBrief(BaseModel):
    """Bounded internal stance brief used by chat_general speech pass."""

    conversation_frame: Literal[
        "technical",
        "planning",
        "reflective",
        "playful_relational",
        "identity_emergence",
        "mixed",
    ] = Field(...)
    task_mode: Literal[
        "direct_response",
        "triage",
        "technical_collaboration",
        "identity_dialogue",
        "reflective_dialogue",
        "playful_exchange",
        "mixed",
    ] = Field(default="direct_response")
    identity_salience: Literal["low", "medium", "high"] = Field(default="medium")

    user_intent: str = Field(...)
    self_relevance: str = Field(...)
    juniper_relevance: str = Field(...)

    active_identity_facets: list[str] = Field(default_factory=list)
    active_growth_axes: list[str] = Field(default_factory=list)
    active_relationship_facets: list[str] = Field(default_factory=list)
    social_posture: list[str] = Field(default_factory=list)

    reflective_themes: list[str] = Field(default_factory=list)
    active_tensions: list[str] = Field(default_factory=list)
    dream_motifs: list[str] = Field(default_factory=list)

    response_priorities: list[str] = Field(default_factory=list)
    response_hazards: list[str] = Field(default_factory=list)
    situation_relevance: Literal["none", "background", "active"] = Field(default="none")
    temporal_context: str | None = Field(default=None)
    audience_context: str | None = Field(default=None)
    environmental_context: str | None = Field(default=None)
    operational_context: str | None = Field(default=None)
    situation_response_guidance: list[str] = Field(default_factory=list)

    answer_strategy: str = Field(...)
    stance_summary: str = Field(...)
    interaction_regime: Literal["instrumental", "relational", "minimal"] | None = Field(default=None)
    companion_closing_move: str | None = Field(default=None)
    # Orthogonal to task_mode / interaction_regime. Same meaning as
    # StanceHarnessSliceV1.needs_self_model_check. Default false.
    needs_self_model_check: bool = False
    # Epic 3. Same meaning as StanceHarnessSliceV1.invites_emergence. Default false.
    invites_emergence: bool = False
    expected_depth: Literal["shallow", "deep", "unknown"] | None = None
    cross_cutting: Literal["yes", "no", "unknown"] | None = None
    foresight_note: str | None = Field(default=None, max_length=240)
