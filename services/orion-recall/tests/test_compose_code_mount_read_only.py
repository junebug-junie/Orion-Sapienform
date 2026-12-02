"""Recall's container must pass Orion's Docker door (#4149).

Orion's Docker door (services/orion-docker-door) refuses every exec into a container that leads
back to the host. In the 2026-12-01 canary it refused three read-only looks into recall, because
recall's code bind was writable. This test builds recall's mounts and host settings from its compose
file and runs the door's own rule, `host_reach()`, on them, so it checks the rule, not a copy of it.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import yaml

SERVICE_DIR = Path(__file__).resolve().parents[1]
COMPOSE_PATH = SERVICE_DIR / "docker-compose.yml"
DOOR_PATH = SERVICE_DIR.parent / "orion-docker-door" / "app" / "door.py"


def _door():
    spec = importlib.util.spec_from_file_location("orion_docker_door_rule", DOOR_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)  # door.py has dataclasses; they look up their module
    spec.loader.exec_module(module)
    return module


def _resolve(text: str) -> str:
    """${VAR:-default} -> default, ${VAR} -> "" (the door sees the default path on Juniper's host)."""
    return re.sub(r"\$\{[^}:]*(?::-([^}]*))?\}", lambda m: m.group(1) or "", text)


def _mount(volume) -> dict | None:
    """One compose volume as a docker inspect Mounts entry; None for a named or anonymous volume."""
    if isinstance(volume, dict):  # long form
        if volume.get("type", "volume") != "bind":
            return None
        source, target, rw = str(volume["source"]), str(volume["target"]), not volume.get("read_only")
    else:
        parts = _resolve(str(volume)).split(":")
        if len(parts) < 2 or not parts[0].startswith(("/", ".", "~")):
            return None
        source, target = parts[0], parts[1]
        rw = "ro" not in (parts[2].split(",") if len(parts) > 2 else [])
    if source.startswith("."):
        source = str((SERVICE_DIR / source).resolve())
    elif source.startswith("~"):
        source = str(Path(source).expanduser())
    return {"Type": "bind", "Source": source, "Destination": target, "RW": rw}


def _inspect(service: dict) -> dict:
    host = {
        "Privileged": bool(service.get("privileged")),
        "NetworkMode": service.get("network_mode") or "",
        "PidMode": service.get("pid") or "",
        "IpcMode": service.get("ipc") or "",
        "CapAdd": service.get("cap_add") or None,
        "Devices": service.get("devices") or None,
        "SecurityOpt": service.get("security_opt") or None,
    }
    mounts = [m for m in (_mount(v) for v in service.get("volumes", [])) if m]
    return {"HostConfig": host, "Mounts": mounts}


def _recall() -> dict:
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))["services"]["recall"]


def test_door_allows_exec_into_recall() -> None:
    inspect = _inspect(_recall())
    assert any(m["Destination"] == "/app/app" for m in inspect["Mounts"]), "code bind missing from compose"
    reason = _door().host_reach(inspect)
    assert reason is None, f"Orion's Docker door would refuse exec into recall: {reason}"


def test_the_rule_catches_a_writable_code_bind() -> None:
    service = dict(_recall())
    service["volumes"] = [v.replace(":ro", "") if isinstance(v, str) else v for v in service["volumes"]]
    assert _door().host_reach(_inspect(service)).startswith("writable:/mnt/scripts/")


def test_mount_parsing() -> None:
    assert _mount("${ROOT:-/mnt/x}/app:/app/app:ro")["RW"] is False
    assert _mount("${ROOT:-/mnt/x}/app:/app/app:z,ro") == {
        "Type": "bind", "Source": "/mnt/x/app", "Destination": "/app/app", "RW": False}
    assert _mount("/home/a:/b")["RW"] is True
    assert _mount({"type": "bind", "source": "/x", "target": "/y"})["RW"] is True
    assert _mount({"type": "bind", "source": "/x", "target": "/y", "read_only": True})["RW"] is False
    assert _mount("named_vol:/data") is None
    assert _mount("/data") is None
