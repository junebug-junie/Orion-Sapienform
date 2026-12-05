"""Docker door record schemas (safe-sandbox spec A2/A4/D3, 2026-12-03).

Host JSONL files stay the copy of record. These payloads are the Postgres mirror,
the door_fault bus signal, and the hourly host_reach census (D3).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

DOCKER_DOOR_CALL_KIND = "docker.door.call.v1"
DOOR_FAULT_KIND = "docker.door.fault.v1"
HOST_REACH_CENSUS_KIND = "host.reach.census.v1"


class DockerDoorCallV1(BaseModel):
    """One Docker API call through the door, mirrored from the host JSONL row."""

    schema_version: Literal["docker.door.call.v1"] = "docker.door.call.v1"
    call_id: str = Field(default_factory=lambda: str(uuid4()))
    ts: datetime
    method: str = ""
    path: str = ""
    target: str = Field(default="", description="Container name when known.")
    exec_cmd: Optional[Any] = None
    exec_user: str = ""
    decision: Literal["allow", "refuse"]
    reason: str = ""
    caller: str = Field(default="", description="Caller IP (or DNS when known).")
    claimed_turn: str = Field(
        default="",
        description="X-Orion-Turn claim from the client. Orion is root and can forge it.",
    )


class DoorFaultV1(BaseModel):
    """Door could not append a record row; published at most once per minute while > 0."""

    schema_version: Literal["docker.door.fault.v1"] = "docker.door.fault.v1"
    failed_writes: int = Field(..., ge=1)
    since: datetime


class HostReachCensusV1(BaseModel):
    """One row from the door's hourly live host_reach census (safe-sandbox D3).

    A successful run emits one row per host-reaching container, plus a marker row
    (empty container) so an all-clear still stamps ``run_at``. Daemon or list
    failure emits one ``census_failed`` row. A single inspect race emits
    ``inspect_failed`` for that id and the run continues. Hub turns red on
    drift (live reach without a decided registry entry) or when the last good run
    is older than two hours.
    """

    schema_version: Literal["host.reach.census.v1"] = "host.reach.census.v1"
    row_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str = Field(..., description="Shared id for every row from one hourly run.")
    run_at: datetime
    status: Literal["ok", "census_failed", "inspect_failed"]
    error: str = ""
    container: str = Field(default="", description="Container name; empty on marker/failure rows.")
    service: str = Field(default="", description="Compose service label when known.")
    compose_key: str = Field(
        default="",
        description="Registry key shape services/<svc>/docker-compose.yml:<service>.",
    )
    reason: str = Field(default="", description="door.host_reach() reason, or empty on marker.")
    registry_status: str = Field(
        default="",
        description="decided | unreviewed | missing | empty on marker/failure.",
    )
    matched_registry_reason: str = Field(
        default="",
        description="Registry reason key that matched (may be a specialization of live reason).",
    )
    drift: bool = Field(
        default=False,
        description="True when the container reaches the host without a decided entry.",
    )
