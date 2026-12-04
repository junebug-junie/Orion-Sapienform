"""Per-turn DOCKER_CONFIG stamps X-Orion-Turn (safe-sandbox A2)."""
from __future__ import annotations

import json
from pathlib import Path

from orion.harness.turn_docker_config import docker_config_env, write_turn_docker_config


def test_write_turn_docker_config_sets_header(tmp_path: Path) -> None:
    turn_dir = write_turn_docker_config(tmp_path / "t1", "corr-9", base={"auths": {}})
    cfg = json.loads((turn_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["HttpHeaders"]["X-Orion-Turn"] == "corr-9"
    assert "auths" in cfg


def test_docker_config_env_empty_without_corr(tmp_path: Path) -> None:
    assert docker_config_env("", tmp_path) == {}
    env = docker_config_env("c2", tmp_path)
    assert Path(env["DOCKER_CONFIG"]).is_dir()
    cfg = json.loads((Path(env["DOCKER_CONFIG"]) / "config.json").read_text(encoding="utf-8"))
    assert cfg["HttpHeaders"]["X-Orion-Turn"] == "c2"
