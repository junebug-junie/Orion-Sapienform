"""Rest mode: which of Orion's hosts are powered down on purpose, and since when.

Design: docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md. One Redis key holds one ``RestModeStateV1``. A
host that is resting is not down: no reader may count its silence as a failure. A host with no entry is awake.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

REST_MODE_REDIS_KEY = "orion:mesh:rest_mode"

RestableHost = Literal["circe", "hecate"]  # athena carries the bus, the database and the Hub: it never rests
HostRestStatus = Literal["awake", "resting", "waking"]
MAX_REST_TRANSITIONS = 200


class HostRestV1(BaseModel):
    model_config = ConfigDict(extra="ignore")  # an older reader must survive a newer writer's field

    status: HostRestStatus = "awake"
    since: AwareDatetime
    by: str = Field(min_length=1, max_length=64)  # "juniper" (the Hub button) or "heartbeat" (the host came back)
    reason: str = Field(default="", max_length=300)
    # When the host's heartbeats were first seen to have stopped in this rest. Until then a heartbeat only means the
    # host has not shut down yet; after it, a heartbeat means the host came back.
    quiet_at: Optional[AwareDatetime] = None


class RestTransitionV1(BaseModel):
    model_config = ConfigDict(extra="ignore")

    host: RestableHost
    from_status: HostRestStatus
    to_status: HostRestStatus
    at: AwareDatetime
    by: str = Field(min_length=1, max_length=64)
    reason: str = Field(default="", max_length=300)
    # The cortex trace that made the change (orion/rest_mode/act.py). None: a heartbeat or a timeout made it.
    correlation_id: Optional[str] = Field(default=None, max_length=64)

    @property
    def transition_id(self) -> str:
        return f"{self.host}:{self.to_status}:{self.at.isoformat()}"


class RestModeStateV1(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: Literal["rest_mode.v1"] = "rest_mode.v1"
    hosts: dict[RestableHost, HostRestV1] = Field(default_factory=dict)
    transitions: list[RestTransitionV1] = Field(default_factory=list)  # oldest first, the last MAX_REST_TRANSITIONS
    updated_at: Optional[AwareDatetime] = None
