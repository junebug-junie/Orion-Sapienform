"""safe_docker_build.sh must not let a Hub-style shell POSTGRES_URI override the
service .env when compose interpolates ${POSTGRES_URI} (live 2026-12-06:
durable-runs got 127.0.0.1:55432 and crash-looped on app-net).
"""
from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

from tests.scripts.test_safe_docker_build_heartbeat import SCRIPT, _init_primary_repo

HOST_URI = "postgresql://postgres:postgres@127.0.0.1:55432/conjourney"
SERVICE_URI = "postgresql://postgres:postgres@orion-athena-sql-db:5432/conjourney"
ROOT_URI = "postgresql://postgres:postgres@orion-sql-db:5432/conjourney"


def _fake_docker_echoing_env(bin_dir: Path, *keys: str) -> None:
    """Compose never runs; print whether named keys remain in the wrapper's env."""
    lines = ["#!/bin/sh"]
    for key in keys:
        lines.append(f'printf \'ENV_{key}=%s\\n\' "${{{key}-<unset>}}"')
    lines.append('echo fake-docker "$@"')
    lines.append("exit 0")
    fake = bin_dir / "docker"
    fake.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)


def _run(
    tmp_path: Path,
    *,
    service_env: str | None = f"POSTGRES_URI={SERVICE_URI}\n",
    root_env: str = "",
    shell_env: dict[str, str] | None = None,
    allow_shell: bool = False,
    echo_keys: tuple[str, ...] = ("POSTGRES_URI",),
    service: str = "orion-fake-service",
    delete_service_env: bool = False,
) -> subprocess.CompletedProcess:
    primary = _init_primary_repo(tmp_path, service)
    (primary / ".env").write_text(root_env, encoding="utf-8")
    service_env_path = primary / f"services/{service}/.env"
    if delete_service_env:
        service_env_path.unlink(missing_ok=True)
    elif service_env is not None:
        service_env_path.write_text(service_env, encoding="utf-8")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _fake_docker_echoing_env(fake_bin, *echo_keys)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "ORION_AGENT_BOARD_PATH": str(tmp_path / "board.jsonl"),
    }
    if shell_env:
        env.update(shell_env)
    if allow_shell:
        env["ORION_ALLOW_SHELL_COMPOSE_ENV"] = "1"
    else:
        env.pop("ORION_ALLOW_SHELL_COMPOSE_ENV", None)
    return subprocess.run(
        ["sh", str(SCRIPT), service, "config"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_service_env_wins_over_shell_postgres_uri(tmp_path: Path) -> None:
    proc = _run(tmp_path, shell_env={"POSTGRES_URI": HOST_URI})
    assert proc.returncode == 0, proc.stderr
    assert "ENV_POSTGRES_URI=<unset>" in proc.stdout
    assert HOST_URI not in proc.stdout
    assert "fake-docker" in proc.stdout
    assert re.search(r"dropped \d+ shell key\(s\).*POSTGRES_URI", proc.stderr)


def test_allow_shell_compose_env_keeps_host_postgres_uri(tmp_path: Path) -> None:
    proc = _run(tmp_path, shell_env={"POSTGRES_URI": HOST_URI}, allow_shell=True)
    assert proc.returncode == 0, proc.stderr
    assert f"ENV_POSTGRES_URI={HOST_URI}" in proc.stdout
    assert "ORION_ALLOW_SHELL_COMPOSE_ENV=1" in proc.stderr


def test_root_env_key_also_clears_shell(tmp_path: Path) -> None:
    """Service .env omits POSTGRES_URI; root .env names it — shell must still drop."""
    proc = _run(
        tmp_path,
        service_env="OTHER_KEY=1\n",
        root_env=f"POSTGRES_URI={ROOT_URI}\n",
        shell_env={"POSTGRES_URI": HOST_URI},
    )
    assert proc.returncode == 0, proc.stderr
    assert "ENV_POSTGRES_URI=<unset>" in proc.stdout
    assert "POSTGRES_URI" in proc.stderr


def test_named_empty_key_unsets_shell_value(tmp_path: Path) -> None:
    proc = _run(
        tmp_path,
        service_env="DURABLE_RUNS_ELASTIC_CONTROLLER_TOKEN=\n",
        shell_env={"DURABLE_RUNS_ELASTIC_CONTROLLER_TOKEN": "from-shell"},
        echo_keys=("DURABLE_RUNS_ELASTIC_CONTROLLER_TOKEN",),
    )
    assert proc.returncode == 0, proc.stderr
    assert "ENV_DURABLE_RUNS_ELASTIC_CONTROLLER_TOKEN=<unset>" in proc.stdout


def test_export_and_indented_key_forms(tmp_path: Path) -> None:
    proc = _run(
        tmp_path,
        service_env=(
            f"export POSTGRES_URI={SERVICE_URI}\n"
            "  SHELL_POISON=service\n"
        ),
        shell_env={"POSTGRES_URI": HOST_URI, "SHELL_POISON": "shell"},
        echo_keys=("POSTGRES_URI", "SHELL_POISON"),
    )
    assert proc.returncode == 0, proc.stderr
    assert "ENV_POSTGRES_URI=<unset>" in proc.stdout
    assert "ENV_SHELL_POISON=<unset>" in proc.stdout


def test_no_service_env_still_clears_root_named_keys(tmp_path: Path) -> None:
    proc = _run(
        tmp_path,
        delete_service_env=True,
        root_env=f"POSTGRES_URI={ROOT_URI}\n",
        shell_env={"POSTGRES_URI": HOST_URI},
    )
    assert proc.returncode == 0, proc.stderr
    assert "ENV_POSTGRES_URI=<unset>" in proc.stdout


def test_denylist_keeps_path_and_compose_project_name(tmp_path: Path) -> None:
    proc = _run(
        tmp_path,
        service_env="PATH=/should-not-drop\nCOMPOSE_PROJECT_NAME=evil\nPOSTGRES_URI=x\n",
        shell_env={
            "POSTGRES_URI": HOST_URI,
            "COMPOSE_PROJECT_NAME": "keep-me",
        },
        echo_keys=("POSTGRES_URI", "COMPOSE_PROJECT_NAME", "PATH"),
    )
    assert proc.returncode == 0, proc.stderr
    assert "ENV_POSTGRES_URI=<unset>" in proc.stdout
    assert "ENV_COMPOSE_PROJECT_NAME=keep-me" in proc.stdout
    # PATH still includes our fake-bin prefix from the test harness.
    assert "ENV_PATH=" in proc.stdout
    assert "/should-not-drop" not in proc.stdout.split("ENV_PATH=", 1)[1].split("\n", 1)[0]
    assert "fake-bin" in proc.stdout


def test_refuses_wrapper_owned_service_assignment(tmp_path: Path) -> None:
    proc = _run(
        tmp_path,
        service_env=f"SERVICE=evil\nPOSTGRES_URI={SERVICE_URI}\n",
        shell_env={"POSTGRES_URI": HOST_URI},
    )
    assert proc.returncode == 1
    assert "wrapper-owned SERVICE=" in proc.stderr
    assert "fake-docker" not in proc.stdout


def test_refuses_wrapper_owned_compose_file_name(tmp_path: Path) -> None:
    proc = _run(
        tmp_path,
        root_env="COMPOSE_FILE_NAME=evil.yml\n",
        shell_env={"POSTGRES_URI": HOST_URI},
    )
    assert proc.returncode == 1
    assert "wrapper-owned COMPOSE_FILE_NAME=" in proc.stderr


def test_bareword_line_does_not_unset_shell_key(tmp_path: Path) -> None:
    proc = _run(
        tmp_path,
        service_env=f"BAREWORD\nPOSTGRES_URI={SERVICE_URI}\n",
        shell_env={"POSTGRES_URI": HOST_URI, "BAREWORD": "keep-me"},
        echo_keys=("POSTGRES_URI", "BAREWORD"),
    )
    assert proc.returncode == 0, proc.stderr
    assert "ENV_POSTGRES_URI=<unset>" in proc.stdout
    assert "ENV_BAREWORD=keep-me" in proc.stdout
