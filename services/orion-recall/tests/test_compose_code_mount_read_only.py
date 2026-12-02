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


def test_every_host_bind_is_read_only() -> None:
    checked = [(v, _bind_is_read_only(v)) for v in _volumes()]
    binds = [(v, ro) for v, ro in checked if ro is not None]
    assert binds, "recall has no host bind; update this test if that changed on purpose"
    for volume, read_only in binds:
        assert read_only, f"recall bind must be read-only for the Docker door: {volume}"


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
