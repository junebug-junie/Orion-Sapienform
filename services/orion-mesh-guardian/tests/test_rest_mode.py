"""A resting circe raises no card from the guardian. An awake one that is just as silent still does."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app import service as service_module
from app.gpu_watch import RoleTarget
from app.service import MeshGuardianService
from app.settings import Settings
from app.stability import REMOTE_CENSUS_STALE_SEC
from orion.rest_mode.state import set_status
from orion.schemas.rest_mode import RestModeStateV1

T0 = 1_791_590_000.0


def _guardian(monkeypatch, resting: bool) -> MeshGuardianService:
    state = RestModeStateV1()
    if resting:
        state = set_status(state, "circe", "resting", now=datetime.now(timezone.utc), by="juniper")

    async def get(key):
        return state.model_dump_json()

    async def counts():
        return {"orion-athena-hub@1": 0}

    monkeypatch.setattr(service_module, "_docker_restart_counts", counts)
    guardian = MeshGuardianService(Settings(NODE_NAME="athena", MESH_GUARDIAN_REMOTE_CONTAINER_HOSTS="circe"))
    guardian.bus = SimpleNamespace(redis=SimpleNamespace(get=get))
    guardian.attention = SimpleNamespace(publish_transition=lambda **kw: True)
    guardian._gpu_targets = {"agent-gpu2": RoleTarget("agent-gpu2", "circe", "circe")}
    guardian.latest_snapshot = SimpleNamespace(services=[])
    return guardian


@pytest.mark.parametrize("resting,kinds", [(True, []), (False, ["container_watch_blind"])])
def test_container_census(monkeypatch, resting, kinds) -> None:
    guardian = _guardian(monkeypatch, resting)
    asyncio.run(guardian._check_crash_loops(T0 - REMOTE_CENSUS_STALE_SEC))
    alerts, _ = asyncio.run(guardian._check_crash_loops(T0))
    assert [a.kind for a in alerts] == kinds


@pytest.mark.parametrize("resting,probed", [(True, 0), (False, 1)])
def test_lane_controller_probe(monkeypatch, resting, probed) -> None:
    guardian = _guardian(monkeypatch, resting)
    asked = []

    async def probe(bus, cfg, role, check, wait, source):
        asked.append(role)
        raise RuntimeError("no controller")

    async def config(now):
        return object()

    monkeypatch.setattr(service_module.actuator_probe, "probe", probe)
    guardian._load_gpu_config = config
    asyncio.run(guardian.run_gpu_probes(T0))
    assert len(asked) == probed


@pytest.mark.parametrize("resting,n", [(True, 0), (False, 1)])
def test_refused_swap(monkeypatch, resting, n) -> None:
    guardian = _guardian(monkeypatch, resting)
    event = {"event": "actuate_refused", "role": "agent-gpu2", "reason": "config_unloadable:ValidationError"}
    assert len(asyncio.run(guardian.handle_gpu_pool_event(event, T0))) == n
