"""safe_docker_build.sh must not let a Hub-style shell POSTGRES_URI override the
service .env when compose interpolates ${POSTGRES_URI} (live 2026-12-06:
durable-runs got 127.0.0.1:55432 and crash-looped on app-net).
"""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

from tests.scripts.test_safe_docker_build_heartbeat import SCRIPT, _init_primary_repo

HOST_URI = "postgresql://postgres:postgres@127.0.0.1:55432/conjourney"
SERVICE_URI = "postgresql://postgres:postgres@orion-athena-sql-db:5432/conjourney"


def _fake_docker_echoing_postgres(bin_dir: Path) -> None:
    """Compose never runs; we only need the env the wrapper passes to docker."""
    fake = bin_dir / "docker"
    fake.write_text(
        "#!/bin/sh\n"
        "printf 'ENV_POSTGRES_URI=%s\\n' \"${POSTGRES_URI-<unset>}\"\n"
        "echo fake-docker \"$@\"\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)


def _run(tmp_path: Path, *, allow_shell: bool = False) -> subprocess.CompletedProcess:
    primary = _init_primary_repo(tmp_path, "orion-fake-service")
    (primary / "services/orion-fake-service/.env").write_text(
        f"POSTGRES_URI={SERVICE_URI}\n", encoding="utf-8"
    )
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _fake_docker_echoing_postgres(fake_bin)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "ORION_AGENT_BOARD_PATH": str(tmp_path / "board.jsonl"),
        "POSTGRES_URI": HOST_URI,
    }
    if allow_shell:
        env["ORION_ALLOW_SHELL_COMPOSE_ENV"] = "1"
    else:
        env.pop("ORION_ALLOW_SHELL_COMPOSE_ENV", None)
    return subprocess.run(
        ["sh", str(SCRIPT), "orion-fake-service", "config"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_service_env_wins_over_shell_postgres_uri(tmp_path: Path) -> None:
    proc = _run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "ENV_POSTGRES_URI=<unset>" in proc.stdout
    assert HOST_URI not in proc.stdout
    assert "fake-docker" in proc.stdout


def test_allow_shell_compose_env_keeps_host_postgres_uri(tmp_path: Path) -> None:
    proc = _run(tmp_path, allow_shell=True)
    assert proc.returncode == 0, proc.stderr
    assert f"ENV_POSTGRES_URI={HOST_URI}" in proc.stdout
