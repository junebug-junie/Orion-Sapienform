"""Recall's code bind must stay read-only (#4149).

Orion's Docker door (services/orion-docker-door) refuses every exec into a container that has a
writable bind under /mnt/scripts. In the 2026-12-01 canary that blocked three read-only looks into
recall. Recall only reads its code, so the bind is :ro, and this test keeps it that way.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

COMPOSE_PATH = Path(__file__).resolve().parents[1] / "docker-compose.yml"


def _volumes() -> list:
    compose = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    return list(compose["services"]["recall"].get("volumes", []))


def _bind_is_read_only(volume) -> bool | None:
    """True/False for a host bind, None for a named volume."""
    if isinstance(volume, dict):  # long form
        if volume.get("type", "volume") != "bind":
            return None
        return bool(volume.get("read_only"))
    # ${VAR:-default} holds a ":" of its own; blank it out before splitting on ":".
    parts = re.sub(r"\$\{[^}]*\}", "${}", str(volume)).split(":")
    if len(parts) < 2:
        return None  # anonymous volume
    source = parts[0]
    if not source.startswith(("/", ".", "~", "${")):
        return None  # named volume
    modes = parts[2].split(",") if len(parts) > 2 else []
    return "ro" in modes


# Code binds only: the door refuses a writable bind under /mnt/scripts (code the host runs), not a
# writable data folder, so a future data bind should not trip this test (Orion's review, #4169).
CODE_SOURCE_PREFIXES = ("${ORION_HOST_REPO_ROOT", "/mnt/scripts", ".", "~")


def _source(volume) -> str:
    if isinstance(volume, dict):
        return str(volume.get("source") or "")
    return str(volume).split(":/", 1)[0] if ":-" in str(volume) else str(volume).split(":", 1)[0]


def test_every_code_bind_is_read_only() -> None:
    code_binds = [
        v for v in _volumes()
        if _bind_is_read_only(v) is not None and _source(v).startswith(CODE_SOURCE_PREFIXES)
    ]
    assert code_binds, "recall has no code bind; update this test if that changed on purpose"
    for volume in code_binds:
        assert _bind_is_read_only(volume), f"recall code bind must be read-only for the Docker door: {volume}"


def test_data_bind_is_not_this_tests_business() -> None:
    assert not "/mnt/storage-warm/recall:/data".startswith(CODE_SOURCE_PREFIXES)


def test_mode_parsing() -> None:
    assert _bind_is_read_only("${ROOT}/app:/app/app:ro") is True
    assert _bind_is_read_only("${ROOT}/app:/app/app:z,ro") is True
    assert _bind_is_read_only("./app:/app/app") is False
    assert _bind_is_read_only("~/app:/app/app:rw") is False
    assert _bind_is_read_only({"type": "bind", "source": "/x", "target": "/y"}) is False
    assert _bind_is_read_only({"type": "bind", "source": "/x", "target": "/y", "read_only": True}) is True
    assert _bind_is_read_only("${ROOT:-/mnt/x}/app:/app/app") is False
    assert _bind_is_read_only("${ROOT:-/mnt/x}/app:/app/app:ro") is True
    assert _bind_is_read_only("named_vol:/data") is None
