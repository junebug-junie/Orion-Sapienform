"""Recall's container must pass Orion's Docker door (#4149).

Orion's Docker door (services/orion-docker-door) refuses every exec into a container that leads
back to the host. In the 2026-12-01 canary it refused three read-only looks into recall, because
recall's code bind was writable. This test builds recall's mounts and host settings from its compose
file and runs the door's own rule, `host_reach()`, on them, so it checks the rule, not a copy of it.
"""
from __future__ import annotations

import functools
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
REACH_PATH = SERVICE_DIR.parent / "orion-docker-door" / "app" / "compose_reach.py"


def _door():
    spec = importlib.util.spec_from_file_location("orion_docker_door_rule", DOOR_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)  # door.py has dataclasses; they look up their module
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=1)
def _reach():
    """The compose-to-inspect converter, shared with scripts/check_host_reach.py (safe-sandbox spec D2)."""
    spec = importlib.util.spec_from_file_location("orion_docker_door_compose_reach", REACH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


ComposeReachError = _reach().ComposeReachError


def _mount(volume, env: dict[str, str] | None = None) -> dict | None:
    return _reach().mount(volume, os.environ if env is None else env, str(SERVICE_DIR))


def _inspect(service: dict, env: dict[str, str] | None = None) -> dict:
    return _reach().inspect_service(service, os.environ if env is None else env, str(SERVICE_DIR))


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
    self_mounts = [m for m in inspect["Mounts"] if str(m.get("Source") or "").endswith("/orion-fcc/self")
                   or str(m.get("Destination") or "").endswith("/orion-fcc/self")]
    assert self_mounts, "self-ledger bind missing from compose"
    assert all(m["RW"] is False for m in self_mounts), "self-ledger bind must be read-only"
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
    with pytest.raises(ComposeReachError, match="no value and no default"):
        _mount("${UNSET_ROOT}/services/orion-recall/app:/app/app", {})
    with pytest.raises(ComposeReachError, match="no value and no default"):
        _mount("${UNSET_ROOT:?required}/app:/app/app", {})
    assert _mount("${SET_ROOT}/app:/app/app", {"SET_ROOT": "/mnt/scripts/x"})["Source"] == "/mnt/scripts/x/app"


def test_an_unparsed_bind_fails() -> None:
    with pytest.raises(ComposeReachError, match="volume not parsed"):
        _inspect({"volumes": ["${ONE_PART:-/only/one/part}"]}, {})
    with pytest.raises(ComposeReachError, match="volume not parsed"):
        _inspect({"volumes": ["data/x:/data"]}, {})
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
    for text in ("${ROOT-/mnt/x}/app:/app/app", "$ROOT/app:/app/app"):
        with pytest.raises(ComposeReachError, match="unsupported compose interpolation"):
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
