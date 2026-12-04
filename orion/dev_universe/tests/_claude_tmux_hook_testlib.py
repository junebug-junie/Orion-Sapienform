"""Helpers shared by the real-tmux hook tests and the stub-only hook tests."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _conf(tmp_path: Path) -> Path:
    text = (REPO / "scripts" / "claude_tmux.conf").read_text()
    out = tmp_path / "claude-tmux.conf"
    out.write_text(text.replace("@HOOK@", str(REPO / "scripts" / "claude_tmux_hook.sh")))
    return out


def _wait(pred, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.1)
    return False


def _stub_python(tmp_path: Path) -> Path:
    log = tmp_path / "py.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "python3"
    stub.write_text(
        "#!/bin/sh\n"
        f'printf "PYTHONPATH=%s\\n" "$PYTHONPATH" >> "{log}"\n'
        f'printf "%s\\n" "$*" >> "{log}"\n'
        'prev=""\n'
        'tmux_name=""\n'
        'ended_dir=""\n'
        'for a in "$@"; do\n'
        '  if [ "$prev" = "--tmux" ]; then tmux_name="$a"; fi\n'
        '  if [ "$prev" = "--ended-dir" ]; then ended_dir="$a"; fi\n'
        '  prev="$a"\n'
        "done\n"
        'case " $* " in\n'
        '  *" write-brief "*) printf "brief %s\\n" "$tmux_name" > "$ended_dir/$tmux_name.brief.txt" ;;\n'
        "esac\n"
        "exit 0\n"
    )
    stub.chmod(0o755)
    return log


def _stub_tmux(tmp_path: Path) -> Path:
    log = tmp_path / "tmux.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "tmux"
    stub.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{log}"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return log


def _show_brief(tmp_path: Path, ended: Path, name: str, key: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "ORION_CC_ENDED_DIR": str(ended),
        "HOME": str(tmp_path),
        "TERM": "dumb",
    }
    return subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "show-brief", name],
        input=key,
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )
