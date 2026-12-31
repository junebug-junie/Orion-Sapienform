"""systemd/install.sh --check must prove the control plane answers GET /health."""

from __future__ import annotations

import http.server
import json
import os
import shutil
import socket
import subprocess
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "orion" / "dev_universe" / "systemd" / "install.sh"


def _stub_bin(tmp_path: Path) -> Path:
    """systemctl, loginctl and ss that say nothing, so --check reads only the health answer."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("systemctl", "loginctl", "ss"):
        p = bin_dir / name
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
    return bin_dir


def _run_check(tmp_path: Path, url: str, repo: Path | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": f"{_stub_bin(tmp_path)}:/usr/bin:/bin", "HOME": str(tmp_path), "USER": "x",
           "DU_CONTROL_URL": url, "DU_REPO": str(repo or tmp_path / "no-repo")}
    return subprocess.run(["bash", str(SCRIPT), "--check"], capture_output=True, text=True, timeout=30, env=env)


@pytest.mark.skipif(shutil.which("python3") is None, reason="needs python3 on PATH")
def test_check_fails_when_the_control_plane_does_not_answer(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    p = _run_check(tmp_path, dead)
    assert p.returncode == 1, p.stdout + p.stderr
    assert f"control plane {dead}/health: not answering" in p.stdout


@pytest.mark.skipif(shutil.which("python3") is None, reason="needs python3 on PATH")
def test_check_passes_when_health_answers(tmp_path):
    ticks = [0]
    commit: list = ["abcdef1234"]

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "flag_ticks": ticks[0], "commit": commit[0]}).encode())

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    repo = tmp_path / "repo"  # a main checkout whose HEAD the running build must match
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "x"], check=True)
    head = subprocess.run(git[:3] + ["rev-parse", "--short=10", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        commit[0] = head
        (tmp_path / "one").mkdir()
        p = _run_check(tmp_path / "one", url + "/", repo)  # answering, but the flagger has not finished a pass
        assert p.returncode == 1 and "has not finished its first pass" in p.stdout, p.stdout + p.stderr
        ticks[0] = 1
        (tmp_path / "two").mkdir()
        p = _run_check(tmp_path / "two", url + "/", repo)
        assert p.returncode == 0, p.stdout + p.stderr
        assert f"control plane {url}/health: ok" in p.stdout
        (tmp_path / "nohead").mkdir()  # no readable main HEAD: unproven, never "ok"
        p = _run_check(tmp_path / "nohead", url + "/")
        assert p.returncode == 1 and "cannot read the main checkout's HEAD" in p.stdout, p.stdout
        commit[0] = "abcdef1234"
        (tmp_path / "three").mkdir()
        p = _run_check(tmp_path / "three", url + "/", repo)
        assert p.returncode == 1 and f"stale: it runs commit abcdef1234, main is at {head}" in p.stdout
        commit[0] = head
        (tmp_path / "four").mkdir()
        assert _run_check(tmp_path / "four", url + "/", repo).returncode == 0
        commit[0] = None  # a build from before /health named its commit
        (tmp_path / "five").mkdir()
        p = _run_check(tmp_path / "five", url + "/", repo)
        assert p.returncode == 1 and "stale: it does not report its commit" in p.stdout
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_install_path_also_checks_health():
    text = SCRIPT.read_text()
    after_restart = text[text.index('systemctl --user restart "$UNIT" "$CONTROL_UNIT"'):]
    assert "control_health" in after_restart and "exit 1" in after_restart
