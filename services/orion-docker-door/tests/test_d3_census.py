"""D3: hourly host_reach census — fake daemon; privileged without registry is drift."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.census import (  # noqa: E402
    collect_rows,
    compose_key_from_labels,
    match_registry_entry,
    write_and_publish,
)
from app.door import Record, host_reach  # noqa: E402
from orion.schemas.docker_door import HostReachCensusV1  # noqa: E402


def test_host_reach_flags_privileged() -> None:
    assert host_reach({"HostConfig": {"Privileged": True}, "Mounts": []}) == "privileged"


def test_compose_key_from_labels() -> None:
    key, service = compose_key_from_labels({
        "com.docker.compose.service": "hub-app",
        "com.docker.compose.project.config_files":
            "/mnt/scripts/Orion-Sapienform/services/orion-hub/docker-compose.yml",
    })
    assert service == "hub-app"
    assert key == "services/orion-hub/docker-compose.yml:hub-app"


def test_match_registry_decided_vs_missing() -> None:
    registry = {
        "services/orion-docker-door/docker-compose.yml:docker-door": {
            "socket:/var/run/docker.sock": {"status": "decided", "why": "wall"},
        }
    }
    status, key, matched = match_registry_entry(
        registry,
        compose_key="services/orion-docker-door/docker-compose.yml:docker-door",
        service="docker-door",
        reason="socket:/var/run/docker.sock",
    )
    assert status == "decided" and "docker-door" in key
    assert matched == "socket:/var/run/docker.sock"
    status2, _, _ = match_registry_entry(
        registry, compose_key="", service="", reason="privileged",
    )
    assert status2 == "missing"


def test_broader_live_path_is_not_decided() -> None:
    registry = {
        "services/orion-x/docker-compose.yml:x": {
            "bind:/mnt/storage-warm/orion-record:rw": {"status": "decided", "why": "record"},
        }
    }
    status, _, matched = match_registry_entry(
        registry,
        compose_key="services/orion-x/docker-compose.yml:x",
        service="x",
        reason="bind:/mnt/storage-warm",
    )
    assert status == "missing"
    assert matched == ""


def test_hand_started_registry_key() -> None:
    registry = {
        "hand_started:debug-priv": {
            "privileged": {"status": "decided", "why": "juniper one-off"},
        }
    }
    status, key, matched = match_registry_entry(
        registry, compose_key="", service="", reason="privileged", container="debug-priv",
    )
    assert status == "decided"
    assert key == "hand_started:debug-priv"
    assert matched == "privileged"


@pytest.mark.asyncio
async def test_census_privileged_is_drift(tmp_path: Path) -> None:
    async def fake_get(_socket: str, path: str):
        if path == "/info":
            return {"DockerRootDir": "/mnt/docker"}
        if path == "/containers/json":
            return [{"Id": "abc123", "Names": ["/hand-started"], "Labels": {}}]
        if path == "/containers/abc123/json":
            return {
                "Name": "/hand-started",
                "HostConfig": {"Privileged": True},
                "Mounts": [],
                "Config": {"Labels": {}},
            }
        return None

    rows = await collect_rows(
        socket_path="/dev/null",
        registry={},
        get_json=fake_get,
    )
    assert rows[0]["status"] == "ok"
    reaching = [r for r in rows if r["container"]]
    assert len(reaching) == 1
    assert reaching[0]["reason"] == "privileged"
    assert reaching[0]["registry_status"] == "missing"
    assert reaching[0]["drift"] is True

    published: list[tuple] = []
    record = Record(tmp_path, prefix="census", seal=lambda _fd: True)
    n = write_and_publish(
        rows, record=record, channel="orion:record:host_reach_census",
        publish=lambda *a, **k: published.append(a) or True,
    )
    assert n == len(rows)
    assert list(tmp_path.glob("census-*.jsonl"))
    HostReachCensusV1.model_validate(reaching[0])
    assert any(p[1] == "host.reach.census.v1" for p in published)


@pytest.mark.asyncio
async def test_census_daemon_failure_is_loud() -> None:
    async def boom(_socket: str, path: str):
        raise ConnectionError("daemon down")

    rows = await collect_rows(socket_path="/dev/null", registry={}, get_json=boom)
    assert len(rows) == 1
    assert rows[0]["status"] == "census_failed"
    assert "ConnectionError" in rows[0]["error"]


@pytest.mark.asyncio
async def test_one_inspect_race_does_not_blank_run() -> None:
    async def flaky(_socket: str, path: str):
        if path == "/info":
            return {"DockerRootDir": "/mnt/docker"}
        if path == "/containers/json":
            return [
                {"Id": "deadbeef01", "Names": ["/gone"], "Labels": {}},
                {"Id": "alivebeef02", "Names": ["/hand"], "Labels": {}},
            ]
        if path.endswith("/deadbeef01/json"):
            raise ConnectionError("no such container")
        if path.endswith("/alivebeef02/json"):
            return {
                "Name": "/hand",
                "HostConfig": {"Privileged": True},
                "Mounts": [],
                "Config": {"Labels": {}},
            }
        return None

    rows = await collect_rows(socket_path="/dev/null", registry={}, get_json=flaky)
    assert rows[0]["status"] == "ok"
    assert any(r.get("status") == "inspect_failed" for r in rows)
    reaching = [r for r in rows if r.get("status") == "ok" and r.get("container")]
    assert len(reaching) == 1
    assert reaching[0]["reason"] == "privileged"


def test_supervise_lists_census() -> None:
    from app.supervise import CHILDREN, CRITICAL  # noqa: WPS433 -- intentional import under test

    names = [name for name, _cmd in CHILDREN]
    assert "census" in names
    assert "census" not in CRITICAL  # crash-loop must not take the wall down
    census_cmd = dict(CHILDREN)["census"]
    assert census_cmd[-1] == "app.census"


def test_retention_includes_census_prefix() -> None:
    from app.retention import PREFIXES  # noqa: WPS433

    assert "census" in PREFIXES
