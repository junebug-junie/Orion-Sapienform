"""Per-turn DOCKER_CONFIG stamps X-Orion-Turn (safe-sandbox A2)."""
from __future__ import annotations

import json
from pathlib import Path

from orion.harness.fcc_warm_pool import write_turn_env_file
from orion.harness.turn_docker_config import (
    cleanup_stale_docker_configs,
    docker_config_env,
    write_turn_docker_config,
)


def test_write_turn_docker_config_sets_header(tmp_path: Path) -> None:
    turn_dir = write_turn_docker_config(tmp_path / "t1", "corr-9", base={"auths": {}})
    cfg = json.loads((turn_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["HttpHeaders"]["X-Orion-Turn"] == "corr-9"
    assert "auths" in cfg


def test_write_turn_docker_config_preserves_home_docker_config(tmp_path: Path, monkeypatch) -> None:
    """Orion review round 2 Q5: base ~/.docker/config.json settings survive per-turn writes and clears."""
    home = tmp_path / "home"
    (home / ".docker").mkdir(parents=True)
    (home / ".docker" / "config.json").write_text(
        json.dumps({"credsStore": "desktop", "currentContext": "custom", "HttpHeaders": {"X-Keep": "yes"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    turn_dir = write_turn_docker_config(tmp_path / "slot", "corr-10")
    cfg = json.loads((turn_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["credsStore"] == "desktop"
    assert cfg["currentContext"] == "custom"
    assert cfg["HttpHeaders"] == {"X-Keep": "yes", "X-Orion-Turn": "corr-10"}

    write_turn_docker_config(tmp_path / "slot", "")
    cleared = json.loads((turn_dir / "config.json").read_text(encoding="utf-8"))
    assert cleared["credsStore"] == "desktop"
    assert cleared["currentContext"] == "custom"
    assert cleared["HttpHeaders"] == {"X-Keep": "yes"}


def test_docker_config_env_empty_without_corr(tmp_path: Path) -> None:
    assert docker_config_env("", tmp_path) == {}
    env = docker_config_env("c2", tmp_path)
    assert Path(env["DOCKER_CONFIG"]).is_dir()
    cfg = json.loads((Path(env["DOCKER_CONFIG"]) / "config.json").read_text(encoding="utf-8"))
    assert cfg["HttpHeaders"]["X-Orion-Turn"] == "c2"


def test_warm_env_file_unsets_docker_config_across_turns(tmp_path: Path) -> None:
    path = tmp_path / "claude.env"
    write_turn_env_file(path, {"DOCKER_CONFIG": "/tmp/turn-a", "ORION_TURN_BUDGET_SEC": "30"})
    body_a = path.read_text(encoding="utf-8")
    assert "export DOCKER_CONFIG=" in body_a
    write_turn_env_file(path, {"DOCKER_CONFIG": None, "ORION_TURN_BUDGET_SEC": "30"})
    body_b = path.read_text(encoding="utf-8")
    assert "unset DOCKER_CONFIG" in body_b
    assert "export DOCKER_CONFIG=" not in body_b


def test_cleanup_stale_docker_configs(tmp_path: Path) -> None:
    old = tmp_path / "docker-config-old"
    old.mkdir()
    (old / "config.json").write_text("{}", encoding="utf-8")
    import os
    os.utime(old, (1_000_000_000.0, 1_000_000_000.0))
    fresh = write_turn_docker_config(tmp_path / "docker-config-new", "new")
    removed = cleanup_stale_docker_configs(tmp_path, ttl_sec=60, now=1_000_000_000.0 + 120)
    assert removed == 1 and not old.exists() and fresh.exists()
