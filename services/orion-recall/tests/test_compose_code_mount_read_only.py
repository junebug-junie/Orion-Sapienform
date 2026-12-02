"""Recall's container must pass Orion's Docker door (#4149).

Orion's Docker door (services/orion-docker-door) refuses every exec into a container that leads
back to the host. In the 2026-12-01 canary it refused three read-only looks into recall, because
recall's code bind was writable. This test builds recall's mounts and host settings from its compose
file and runs the door's own rule, `host_reach()`, on them, so it checks the rule, not a copy of it.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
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


def _resolve(text: str, env: dict[str, str] | None = None) -> str:
    """${VAR} -> env value, else the compose default. No value and no default fails the test.

    An empty source would make host_reach() skip the mount (``if not src: continue``), so a
    writable bind with no default would pass by accident.
    """
    env = os.environ if env is None else env

    def sub(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        value = env.get(name) or default
        if not value:
            raise ValueError(f"compose variable ${{{name}}} has no value and no default: {text!r}")
        return value

    if re.search(r"\$\{[A-Za-z_][A-Za-z0-9_]*(?:[-?]|:\?)", text):
        raise ValueError(f"unsupported compose interpolation (use ${{VAR:-default}}): {text!r}")
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", sub, text)


def _mount(volume, env: dict[str, str] | None = None) -> dict | None:
    """One compose volume as a docker inspect Mounts entry; None for a named or anonymous volume."""
    if isinstance(volume, dict):  # long form
        if volume.get("type", "volume") != "bind":
            return None
        source, target = _resolve(str(volume["source"]), env), str(volume["target"])
        rw = not volume.get("read_only")
    else:
        parts = _resolve(str(volume), env).split(":")
        if len(parts) < 2 or not parts[0].startswith(("/", ".", "~")):
            return None
        source, target = parts[0], parts[1]
        rw = "ro" not in (parts[2].split(",") if len(parts) > 2 else [])
    if source.startswith("."):
        source = str((SERVICE_DIR / source).resolve())
    elif source.startswith("~"):
        source = str(Path(source).expanduser())
    return {"Type": "bind", "Source": source, "Destination": target, "RW": rw}


def _inspect(service: dict, env: dict[str, str] | None = None) -> dict:
    host = {
        "Privileged": bool(service.get("privileged")),
        "NetworkMode": service.get("network_mode") or "",
        "PidMode": service.get("pid") or "",
        "IpcMode": service.get("ipc") or "",
        "CapAdd": service.get("cap_add") or None,
        "Devices": service.get("devices") or None,
        "SecurityOpt": service.get("security_opt") or None,
        "UsernsMode": service.get("userns_mode") or "",
        "UTSMode": service.get("uts") or "",
        "CgroupnsMode": service.get("cgroup") or "",
        "DeviceCgroupRules": service.get("device_cgroup_rules") or None,
    }
    # volumes_from brings in another container's mounts, which this test cannot see.
    assert not service.get("volumes_from"), "volumes_from is not modelled; the door would judge mounts this test skips"
    mounts = []
    for volume in service.get("volumes", []):
        mount = _mount(volume, env)
        if mount is None:
            name = (volume.get("source") if isinstance(volume, dict) else str(volume).split(":")[0]) or ""
            # Only a named volume (no path) or an anonymous one may produce no bind; anything
            # else is a parse miss, and a missed bind is a bind the door never got to judge.
            assert not name.startswith(("/", ".", "~", "$")), f"volume not parsed: {volume!r}"
            continue
        mounts.append(mount)
    return {"HostConfig": host, "Mounts": mounts}


def _recall() -> dict:
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))["services"]["recall"]


# The compose default, plus repo roots a host could set in ORION_HOST_REPO_ROOT. All are under the
# door's HOST_WRITE_PREFIXES, so a writable bind there is refused and a read-only one passes.
REPO_ROOTS = ["", "/mnt/scripts/Orion-Sapienform", "/home/orion/Orion-Sapienform", "/opt/orion"]


@pytest.mark.parametrize("repo_root", REPO_ROOTS)
def test_door_allows_exec_into_recall(repo_root: str) -> None:
    inspect = _inspect(_recall(), {"ORION_HOST_REPO_ROOT": repo_root} if repo_root else {})
    assert len(inspect["Mounts"]) == len(_recall()["volumes"]), "a recall volume produced no mount"
    assert any(m["Destination"] == "/app/app" for m in inspect["Mounts"]), "code bind missing from compose"
    reason = _door().host_reach(inspect)
    assert reason is None, f"Orion's Docker door would refuse exec into recall: {reason}"


@pytest.mark.parametrize("repo_root", REPO_ROOTS)
def test_the_rule_catches_a_writable_code_bind(repo_root: str) -> None:
    env = {"ORION_HOST_REPO_ROOT": repo_root} if repo_root else {}
    service = dict(_recall())
    service["volumes"] = [v.replace(":ro", "") if isinstance(v, str) else v for v in service["volumes"]]
    expected = repo_root or "/mnt/scripts/Orion-Sapienform"
    assert _door().host_reach(_inspect(service, env)) == f"writable:{expected}/services/orion-recall/app"


def test_a_variable_with_no_default_fails_instead_of_passing() -> None:
    with pytest.raises(ValueError, match="no value and no default"):
        _mount("${UNSET_ROOT}/services/orion-recall/app:/app/app", {})
    assert _mount("${SET_ROOT}/app:/app/app", {"SET_ROOT": "/mnt/scripts/x"})["Source"] == "/mnt/scripts/x/app"


def test_an_unparsed_bind_fails() -> None:
    with pytest.raises(AssertionError, match="volume not parsed"):
        _inspect({"volumes": ["/only/one/part"]}, {})
    assert _inspect({"volumes": ["named_vol:/data"]}, {})["Mounts"] == []


def test_long_form_source_is_resolved() -> None:
    mount = _mount({"type": "bind", "source": "${ROOT:-/mnt/scripts/x}/app", "target": "/app/app"}, {})
    assert mount["Source"] == "/mnt/scripts/x/app"
    assert _door().host_reach({"HostConfig": {}, "Mounts": [mount]}) == "writable:/mnt/scripts/x/app"


def test_other_host_settings_reach_the_door() -> None:
    for key, value, reason in (("userns_mode", "host", "userns_host"), ("uts", "host", "uts_host"),
                               ("cgroup", "host", "cgroupns_host"),
                               ("device_cgroup_rules", ["c 1:3 mr"], "device_cgroup_rules")):
        assert _door().host_reach(_inspect({key: value, "volumes": []}, {})) == reason


def test_unsupported_interpolation_fails_loudly() -> None:
    for text in ("${ROOT-/mnt/x}/app:/app/app", "${ROOT:?missing}/app:/app/app"):
        with pytest.raises(ValueError, match="unsupported compose interpolation"):
            _mount(text, {})


@pytest.mark.skipif(os.environ.get("ORION_DOOR_LIVE_CHECK") != "1",
                    reason="live check: run on the host after deploy with ORION_DOOR_LIVE_CHECK=1")
def test_live_recall_passes_the_door() -> None:
    """Same rule on the running container's real docker inspect (deploy step, not CI)."""
    name = os.environ.get("ORION_DOOR_LIVE_CONTAINER", "orion-athena-recall")
    raw = subprocess.run(["docker", "inspect", name], check=True, capture_output=True, text=True).stdout
    inspect = json.loads(raw)[0]
    reason = _door().host_reach(inspect)
    assert reason is None, f"live {name}: Orion's Docker door refuses exec: {reason}"


def test_mount_parsing() -> None:
    assert _mount("${ROOT:-/mnt/x}/app:/app/app:ro", {})["RW"] is False
    assert _mount("${ROOT:-/mnt/x}/app:/app/app:z,ro", {}) == {
        "Type": "bind", "Source": "/mnt/x/app", "Destination": "/app/app", "RW": False}
    assert _mount("/home/a:/b", {})["RW"] is True
    assert _mount({"type": "bind", "source": "/x", "target": "/y"}, {})["RW"] is True
    assert _mount({"type": "bind", "source": "/x", "target": "/y", "read_only": True}, {})["RW"] is False
    assert _mount("named_vol:/data", {}) is None
    assert _mount("/data", {}) is None
