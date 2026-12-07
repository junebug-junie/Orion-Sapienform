"""Town simulation bus contracts (living-world design §7).

Simulation-only. Never route these payloads to personal memory, crystallization,
or recall. Scores may later feed self-calibration; town content stays walled.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TownEffectV1(Strict):
    op: Literal["stock_delta", "need_delta", "fact_set", "trust_delta", "place_flag", "belief_set"]
    target: str = Field(min_length=1, max_length=160)
    value: bool | float | int | str
    source: str | None = None


class TownConditionV1(Strict):
    kind: Literal["stock", "fact", "need", "trust"]
    target: str = Field(min_length=1, max_length=160)
    cmp: Literal[">=", "<=", ">", "<", "==", "!="]
    value: bool | float | int | str


class TownQuestSpecV1(Strict):
    goal: list[TownConditionV1] = Field(min_length=1, max_length=8)
    participants: list[str] = Field(min_length=1, max_length=8)
    deadline_in_minutes: int = Field(ge=5, le=20160)
    reward: list[TownEffectV1] = Field(default_factory=list, max_length=15)
    penalty: list[TownEffectV1] = Field(default_factory=list, max_length=15)


class TownSourceRefV1(Strict):
    kind: Literal["digest", "weather"]
    id: str = Field(min_length=1, max_length=200)


class TownSimEventRequestV1(Strict):
    correlation_id: str = Field(min_length=1, max_length=100)
    world_id: str = Field(min_length=1, max_length=100)
    source: Literal["juniper", "orion", "mirror"]
    kind: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_]{0,31}$")
    title: str = Field(min_length=1, max_length=200)
    place: str | None = None
    effects: list[TownEffectV1] = Field(default_factory=list, max_length=16)
    quest: TownQuestSpecV1 | None = None
    source_ref: TownSourceRefV1 | None = None
    requested_by: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def source_contract(self):
        if self.source == "mirror" and self.source_ref is None:
            raise ValueError("mirror source_ref required")
        if self.kind == "quest" and self.quest is None:
            raise ValueError("quest kind requires quest spec")
        return self


class TownSimEventResultV1(Strict):
    correlation_id: str = Field(min_length=1, max_length=100)
    world_id: str = Field(min_length=1, max_length=100)
    accepted: bool
    reason: str = Field(default="", max_length=500)
    event_id: str | None = None


class TownSimSceneResolvedV1(Strict):
    id: str = Field(min_length=1, max_length=200)
    world_id: str = Field(min_length=1, max_length=100)
    scene_id: str = Field(min_length=1, max_length=100)
    participants: list[str]
    purpose: str
    legal_results: list[dict[str, Any]]
    chosen_results: list[str]
    effects_applied: list[TownEffectV1]
    seed: int
    status: Literal["resolved", "stale", "rejected"]
    transcript: list[dict[str, str]] = Field(default_factory=list)


class TownSimPredictionScoreV1(Strict):
    """Brier score of Orion's forecast vs the scene/quest outcome (design §6)."""

    id: str = Field(min_length=1, max_length=200)
    world_id: str = Field(min_length=1, max_length=100)
    target_id: str = Field(min_length=1, max_length=100)
    purpose: str
    probabilities: dict[str, Annotated[float, Field(ge=0, le=1)]]
    outcome: list[str]
    brier: float = Field(ge=0)
    brier_resample: float | None = Field(None, ge=0)
    brier_base_rate: float = Field(ge=0)
    baseline_count: int = Field(ge=0)
    resample_count: int = Field(ge=0, le=3)
    status: str
    signal_status: Literal["unverified", "signal", "no_signal"] = "unverified"


class TownSimStoredV1(Strict):
    """sql-writer ack so embodiment can retire a Convex outbox row."""

    world_id: str
    event_id: str
    record_kind: Literal["town.sim.scene.resolved.v1", "town.sim.prediction.scored.v1"]
