"""Versioned exclusive-run admission contracts; no physical hosts in demands."""

from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

RESOURCE_EVENT_CHANNEL = "orion:durable:resource:event"
RESOURCE_EVENT_KIND = "durable.resource.event.v1"


class ResourceRequirementV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resource: str = "llm.route.agent"
    mode: Literal["exclusive"] = "exclusive"
    # "run": the run holds one GPU seat from grant to end. "call" (chat.orion_turn only): the run holds none, and each
    # model call asks the pool for its own lease, as live chat does, so it can use the gaps between another run's
    # calls. ADDITIVE on a forbid model: deploy orion-cortex-orch and orion-durable-runs before Hub submits it.
    lease_scope: Literal["run", "call"] = "run"
    # "system" (2026-10-02, memory episode redesign): ahead of background holds in the pool's
    # queue and in durable-runs' driver order, below urgent.
    # "interactive" (2026-12-20, durable chat turns Patch 1): Juniper's chat turns, ahead of
    # system and background in both the pool's queue and durable-runs' driver order, below urgent.
    # ADDITIVE on a forbid model: deploy durable-runs before Hub submits chat.orion_turn.
    priority: Literal["background", "system", "interactive", "urgent"] = "background"
    preferred_lane: str = "agent"
    requirements: dict[str, Any] = Field(default_factory=dict)
    deadline_at: datetime | None = None

    @model_validator(mode="after")
    def logical_resource(self):
        # service.route.<lane>: a hold on a non-LLM pool role (gpu_pool.yaml hold_routes).
        if self.resource not in (f"llm.route.{self.preferred_lane}", f"service.route.{self.preferred_lane}"):
            raise ValueError("resource must name the requested preferred logical lane")
        if self.deadline_at is not None and self.deadline_at.tzinfo is None:
            raise ValueError("deadline_at must include a timezone")
        for key, value in self.requirements.items():
            if key.startswith("minimum_") and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0
            ):
                raise ValueError("minimum capability requirements must be finite nonnegative numbers")
        return self


class ResourceEventV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["durable.resource.event.v1"] = RESOURCE_EVENT_KIND
    entry_id: str = Field(default_factory=lambda: uuid4().hex)
    event: str
    run_id: str
    thread_id: str
    correlation_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    detail: dict[str, Any] = Field(default_factory=dict)
