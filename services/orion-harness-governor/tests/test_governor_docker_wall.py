"""Spec 2026-12-03, A1+A3 ("the wall and the window"): static checks on the governor's wiring.

A wall means Orion's shell has no way around the Docker door. These tests fail if one comes back:
a runtime socket in the governor, a writable ~/.fcc, a writable sandbox mount anywhere but the
governor, the canary switch, or a harness MCP server that starts containers.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
SOCKET_NAMES = ("docker.sock", "containerd.sock")


class _Loader(yaml.SafeLoader):
    """Compose files use tags like ``!override``; read them as plain values."""


_Loader.add_multi_constructor("!", lambda loader, _suffix, node: (
    loader.construct_sequence(node) if isinstance(node, yaml.SequenceNode)
    else loader.construct_mapping(node) if isinstance(node, yaml.MappingNode)
    else loader.construct_scalar(node)))


def _governor() -> dict:
    return yaml.safe_load((SERVICE / "docker-compose.yml").read_text(encoding="utf-8"))


def _svc() -> dict:
    return _governor()["services"]["harness-governor"]


def _volumes(svc: dict) -> list[str]:
    out = []
    for vol in svc.get("volumes") or []:
        if isinstance(vol, str):
            out.append(vol)
        else:
            out.append(f"{vol.get('source')}:{vol.get('target')}" + (":ro" if vol.get("read_only") else ""))
    return out


def _env(svc: dict) -> dict[str, str]:
    env = svc.get("environment") or {}
    if isinstance(env, dict):
        return {k: str(v) for k, v in env.items()}
    return dict(item.split("=", 1) for item in env if "=" in item)


def test_no_runtime_socket_in_the_governor() -> None:
    for vol in _volumes(_svc()):
        assert not any(name in vol for name in SOCKET_NAMES), f"socket mount is back: {vol}"
        assert not re.search(r"(^|:)/(var/)?run(:|/|$)", vol), f"/run mount is back: {vol}"


def test_docker_host_is_the_door() -> None:
    assert _env(_svc())["DOCKER_HOST"] == "tcp://orion-athena-docker-door:2375"


def test_no_capability_and_not_privileged() -> None:
    svc = _svc()
    assert not svc.get("cap_add") and not svc.get("privileged") and not svc.get("devices")
    assert svc.get("network_mode") in (None, "bridge")


def test_fcc_config_is_read_only() -> None:
    fcc = [v for v in _volumes(_svc()) if ":/root/.fcc" in v]
    assert fcc and all(v.endswith(":ro") for v in fcc), fcc


def test_record_is_mounted_read_only() -> None:
    rec = [v for v in _volumes(_svc()) if ":/mnt/orion-record" in v]
    assert len(rec) == 1 and rec[0].endswith(":ro") and "/mnt/storage-warm/orion-record" in rec[0]


def test_governor_joins_the_door_network_as_external() -> None:
    compose = _governor()
    assert "orion-door-net" in compose["services"]["harness-governor"]["networks"]
    net = compose["networks"]["orion-door-net"]
    assert net["external"] is True and net["name"] == "orion-door-net"


def test_entrypoint_writes_nothing_to_fcc() -> None:
    text = (SERVICE / "entrypoint.sh").read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert ".fcc" not in code, "entrypoint.sh writes ~/.fcc again; it is mounted read-only"


def test_only_the_governor_mounts_the_sandbox_writable() -> None:
    offenders = []
    for compose_path in sorted((REPO / "services").glob("*/docker-compose*.yml")):
        if compose_path.parent.name == "orion-harness-governor":
            continue
        data = yaml.load(compose_path.read_text(encoding="utf-8"), Loader=_Loader) or {}
        for name, svc in (data.get("services") or {}).items():
            for vol in _volumes(svc or {}):
                parts = vol.split(":")
                if len(parts) >= 2 and parts[1].startswith("/mnt/orion-fcc") and not vol.endswith(":ro"):
                    offenders.append(f"{compose_path.relative_to(REPO)}:{name}:{vol}")
    assert offenders == [], f"only the governor may mount the FCC sandbox writable: {offenders}"


def test_hub_shelf_mount_is_not_the_fcc_tree() -> None:
    """Hub writes the shelf. The FCC tree itself stays read-only."""
    compose_path = REPO / "services" / "orion-hub" / "docker-compose.yml"
    data = yaml.load(compose_path.read_text(encoding="utf-8"), Loader=_Loader) or {}
    hub = data["services"]["hub-app"]
    shelf = [v for v in _volumes(hub) if v.endswith(":/var/lib/orion/reference-library")]
    assert len(shelf) == 1, shelf
    source, _, target = shelf[0].rpartition(":")
    assert target == "/var/lib/orion/reference-library"
    assert source.rstrip("/}").endswith("reference-library")
    fcc = [v for v in _volumes(hub) if ":/mnt/orion-fcc" in v]
    assert len(fcc) == 1 and fcc[0].endswith(":ro")


def test_hub_attachment_staging_mount_is_not_the_fcc_tree() -> None:
    """Hub writes staged pictures. The FCC tree itself stays read-only."""
    from orion.harness.attachment_staging import HUB_STAGING_MOUNT

    compose_path = REPO / "services" / "orion-hub" / "docker-compose.yml"
    data = yaml.load(compose_path.read_text(encoding="utf-8"), Loader=_Loader) or {}
    hub = data["services"]["hub-app"]
    mounts = [v for v in _volumes(hub) if v.endswith(":" + HUB_STAGING_MOUNT)]
    assert len(mounts) == 1, mounts
    source, _, target = mounts[0].rpartition(":")
    assert target == HUB_STAGING_MOUNT
    assert not target.startswith("/mnt/orion-fcc")
    fcc = [v for v in _volumes(hub) if ":/mnt/orion-fcc" in v]
    assert len(fcc) == 1 and fcc[0].endswith(":ro")

    def _host_default(volume: str) -> str:
        marker = ":-"
        start = volume.find(marker)
        assert start != -1, volume
        rest = volume[start + len(marker):]
        return rest.split("}", 1)[0]

    # The host path is the sandbox root plus /attachments, not any folder
    # whose name ends in "attachments" (that would allow the git checkout).
    assert _host_default(mounts[0]) == _host_default(fcc[0]) + "/attachments"
    staging_dir = _env(hub)["HUB_ATTACHMENT_STAGING_DIR"].rstrip("}")
    assert staging_dir.endswith(HUB_STAGING_MOUNT)


def test_canary_switch_is_gone() -> None:
    assert not (REPO / "orion/harness/docker_door_canary.py").exists()
    hits = []
    for path in list((REPO / "orion").rglob("*.py")) + list((REPO / "services").rglob("*.py")):
        if path.name == Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "docker_door_canary" in text or "DOCKER_DOOR_CANARY_WINDOWS" in text:
            hits.append(str(path.relative_to(REPO)))
    assert hits == [], hits
    example = (SERVICE / ".env_example").read_text(encoding="utf-8")
    assert "ORION_DOCKER_DOOR_CANARY_WINDOWS" not in example and "ORION_DOCKER_DOOR_URL" not in example


def test_no_harness_mcp_server_starts_a_container() -> None:
    template = json.loads((REPO / "orion/fcc/fcc_claude_mcp.template.json").read_text(encoding="utf-8"))
    for name, server in template["mcpServers"].items():
        argv = [server.get("command", "")] + list(server.get("args") or [])
        assert "docker" not in argv, f"MCP server {name} runs docker"
        assert "docker.sock" not in json.dumps(server), f"MCP server {name} names the socket"
