"""safe_docker_build.sh must heartbeat the agent board before running a
build, so a concurrent session's `agent_board.py checkin` sees the deploy in
flight. A fake `docker` binary on PATH stands in for the real one so this test
needs neither a daemon nor a real service compose file.
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "safe_docker_build.sh"


def _make_fake_docker(bin_dir: Path) -> None:
    fake_docker = bin_dir / "docker"
    fake_docker.write_text(
        "#!/bin/sh\necho fake-docker \"$@\"\nexit 0\n", encoding="utf-8"
    )
    fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IEXEC)


def _init_primary_repo(tmp_path: Path, service: str) -> Path:
    primary = tmp_path / "primary"
    primary.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=primary, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=primary, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=primary, check=True)
    service_dir = primary / "services" / service
    service_dir.mkdir(parents=True)
    (service_dir / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (primary / ".env").write_text("", encoding="utf-8")
    (service_dir / ".env").write_text("", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=primary, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=primary, check=True)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=primary, check=True)
    subprocess.run(
        ["git", "push", "-qu", "origin", "main"],
        cwd=primary,
        check=True,
    )
    return primary


def test_heartbeats_before_running_docker_compose(tmp_path: Path) -> None:
    primary = _init_primary_repo(tmp_path, "orion-fake-service")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _make_fake_docker(fake_bin)

    board = tmp_path / "agent-board.jsonl"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "ORION_AGENT_BOARD_PATH": str(board),
    }

    proc = subprocess.run(
        ["sh", str(SCRIPT), "orion-fake-service", "up", "-d"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "fake-docker" in proc.stdout

    listed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "agent_board.py"), "list", "--all"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert listed.returncode == 0, listed.stderr
    assert "orion-fake-service" in listed.stdout
    assert "deploy:orion-fake-service" in listed.stdout


def test_heartbeat_tags_claude_session_id_when_set(tmp_path: Path) -> None:
    """The Stop/SessionStart hooks need a session_id-tagged presence row to
    resolve the real worktree despite their own fixed process cwd (see
    resolve_current_identity() in agent_board_lib.py) -- this only works if
    the docker-build heartbeat actually passes $CLAUDE_CODE_SESSION_ID
    through when Claude Code set it for the wrapper's own subprocess."""
    primary = _init_primary_repo(tmp_path, "orion-fake-service")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _make_fake_docker(fake_bin)

    board = tmp_path / "agent-board.jsonl"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "ORION_AGENT_BOARD_PATH": str(board),
        "CLAUDE_CODE_SESSION_ID": "sess-docker-456",
    }

    proc = subprocess.run(
        ["sh", str(SCRIPT), "orion-fake-service", "up", "-d"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr

    raw_events = board.read_text(encoding="utf-8")
    assert '"session_id": "sess-docker-456"' in raw_events


def test_a_preflight_writes_no_board_line(tmp_path: Path) -> None:
    """A board "up" line means a real deploy: check_rebuild_log.py compares it with Juniper's yes."""
    primary = _init_primary_repo(tmp_path, "orion-fake-service")
    board = tmp_path / "agent-board.jsonl"
    proc = subprocess.run(
        ["sh", str(SCRIPT), "orion-fake-service", "up", "-d"],
        cwd=primary, capture_output=True, text=True, timeout=30,
        env={**os.environ, "ORION_AGENT_BOARD_PATH": str(board), "ORION_SAFE_BUILD_PREFLIGHT_ONLY": "1"},
    )
    assert proc.returncode == 0 and "preflight only" in proc.stderr
    assert not board.exists()


def test_never_fails_the_build_when_board_path_is_unwritable(tmp_path: Path) -> None:
    """The heartbeat is advisory-only -- an agent-board failure must never
    block a real deploy."""
    primary = _init_primary_repo(tmp_path, "orion-fake-service")

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _make_fake_docker(fake_bin)

    unwritable_dir = tmp_path / "no-perms"
    unwritable_dir.mkdir(mode=0o500)
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "ORION_AGENT_BOARD_PATH": str(unwritable_dir / "agent-board.jsonl"),
    }

    proc = subprocess.run(
        ["sh", str(SCRIPT), "orion-fake-service", "config"],
        cwd=primary,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "fake-docker" in proc.stdout
