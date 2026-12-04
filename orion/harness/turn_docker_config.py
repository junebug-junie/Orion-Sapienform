"""Per-turn Docker client config that stamps X-Orion-Turn (safe-sandbox A2).

The governor writes DOCKER_CONFIG=<turn dir> so every docker CLI call from the turn
sends the header. The door records it as claimed_turn. Orion is root and can change
the header, so it is a claim, not proof.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

TURN_HEADER = "X-Orion-Turn"


def base_docker_config() -> dict[str, Any]:
    """Copy ~/.docker/config.json when present so auth/creds helpers stay intact."""
    home = Path(os.environ.get("HOME") or "/root")
    path = home / ".docker" / "config.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_turn_docker_config(turn_dir: Path, correlation_id: str,
                             *, base: Optional[Mapping[str, Any]] = None) -> Path:
    """Write config.json with HttpHeaders[X-Orion-Turn]=correlation_id. Returns the dir."""
    turn_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(base if base is not None else base_docker_config())
    headers = dict(cfg.get("HttpHeaders") or {})
    if correlation_id:
        headers[TURN_HEADER] = correlation_id
    else:
        headers.pop(TURN_HEADER, None)
    if headers:
        cfg["HttpHeaders"] = headers
    else:
        cfg.pop("HttpHeaders", None)
    path = turn_dir / "config.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return turn_dir


def docker_config_env(correlation_id: str, state_dir: Path) -> dict[str, str]:
    """Env fragment for CLAUDE_ENV_FILE / process env. Empty corr -> empty dict."""
    if not correlation_id:
        return {}
    turn_dir = write_turn_docker_config(state_dir / f"docker-config-{correlation_id}", correlation_id)
    return {"DOCKER_CONFIG": str(turn_dir)}
