"""Per-turn Docker client config that stamps X-Orion-Turn (safe-sandbox A2).

The governor writes DOCKER_CONFIG=<turn dir> so every docker CLI call from the turn
sends the header. The door records it as claimed_turn. Orion is root and can change
the header, so it is a claim, not proof.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Collection, Mapping, Optional

logger = logging.getLogger("orion.harness.turn_docker_config")

TURN_HEADER = "X-Orion-Turn"
# Per-turn config dirs older than this are removed on the next write.
DOCKER_CONFIG_TTL_SEC = 6 * 60 * 60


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
    raw_headers = cfg.get("HttpHeaders")
    headers = dict(raw_headers) if isinstance(raw_headers, Mapping) else {}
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


def cleanup_stale_docker_configs(state_dir: Path, *, ttl_sec: float = DOCKER_CONFIG_TTL_SEC,
                                 now: Optional[float] = None, pattern: str = "docker-config-*",
                                 keep: Collection[Path] = ()) -> int:
    """Remove dirs matching ``pattern`` older than ``ttl_sec``, except ``keep``. Returns how many removed."""
    now = time.time() if now is None else now
    removed = 0
    if not state_dir.is_dir():
        return 0
    for path in state_dir.glob(pattern):
        if path in keep or not path.is_dir():
            continue
        try:
            age = now - path.stat().st_mtime
        except OSError:
            continue
        if age < ttl_sec:
            continue
        try:
            shutil.rmtree(path)
            removed += 1
        except OSError as exc:
            logger.warning("turn_docker_config_cleanup_failed path=%s error=%r", path, exc)
    return removed


def docker_config_env(correlation_id: str, state_dir: Path) -> dict[str, str]:
    """Env fragment for CLAUDE_ENV_FILE / process env. Empty corr -> empty dict."""
    if not correlation_id:
        return {}
    cleanup_stale_docker_configs(state_dir)
    turn_dir = write_turn_docker_config(state_dir / f"docker-config-{correlation_id}", correlation_id)
    return {"DOCKER_CONFIG": str(turn_dir)}
