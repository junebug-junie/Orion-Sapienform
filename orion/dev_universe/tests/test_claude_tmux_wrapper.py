"""scripts/claude_tmux.bash: which calls go into tmux, and the exact tmux command."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
FN = REPO / "scripts" / "claude_tmux.bash"


def _stub_path(tmp_path: Path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("tmux", "claude"):
        f = bin_dir / tool
        f.write_text(f'#!/bin/sh\necho "{tool} $*" >> "$LOG"\n')
        f.chmod(0o755)
    return f"{bin_dir}:/usr/bin:/bin"


def _call(tmp_path, args: str, env_extra: dict | None = None, tty: bool = True) -> str:
    log = tmp_path / "log"
    log.write_text("")
    # script(1) gives the shell a real terminal so the tty check is exercised.
    inner = f'source "{FN}"; claude {args}'
    env = {"PATH": _stub_path(tmp_path) if not (tmp_path / "bin").exists() else f"{tmp_path / 'bin'}:/usr/bin:/bin",
           "LOG": str(log), "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "cfg"), **(env_extra or {})}
    if tty:
        cmd = ["script", "-qec", f"bash -c '{inner}'", "/dev/null"]
    else:
        cmd = ["bash", "-c", inner]
    subprocess.run(cmd, env=env, cwd=tmp_path, stdin=subprocess.DEVNULL if not tty else None,
                   capture_output=True, text=True, timeout=20)
    return log.read_text()


pytestmark = pytest.mark.skipif(subprocess.run(["which", "script"], capture_output=True).returncode != 0,
                                reason="script(1) not available")


def test_interactive_claude_starts_in_its_own_tmux_server(tmp_path):
    out = _call(tmp_path, "--model opus")
    assert out.startswith("tmux -L cc-"), out
    name = out.split()[2]
    assert f"new-session -s {name} -c {tmp_path} -- claude --model opus" in out


@pytest.mark.parametrize("args", ["-p hi", "--print x", "--version", "mcp list", "agents", "--bg"])
def test_scripted_and_subcommand_calls_run_claude_directly(tmp_path, args):
    assert _call(tmp_path, args).strip() == f"claude {args}"


def test_escape_hatch_and_nested_tmux_run_claude_directly(tmp_path):
    assert _call(tmp_path, "", {"CLAUDE_NO_TMUX": "1"}).strip() == "claude"
    assert _call(tmp_path, "", {"TMUX": "/tmp/x,1,0"}).strip() == "claude"


def test_no_terminal_runs_claude_directly(tmp_path):
    assert _call(tmp_path, "", tty=False).strip() == "claude"


def test_session_name_is_safe_and_names_the_worktree(tmp_path):
    wt = tmp_path / "Orion-Sapienform-my wt;x"
    wt.mkdir()
    env = {"PATH": "/usr/bin:/bin"}
    name = subprocess.run(["bash", "-c", f'source "{FN}"; __orion_cc_name'], cwd=wt, env=env,
                          capture_output=True, text=True).stdout
    import re
    assert re.fullmatch(r"cc-my-wt-x-[0-9a-f]{4}", name), name


def test_installer_round_trip(tmp_path):
    rc = tmp_path / ".bashrc"
    rc.write_text("export KEEP=1\n")
    env = {**os.environ, "BASHRC": str(rc), "XDG_CONFIG_HOME": str(tmp_path / "cfg"), "HOME": str(tmp_path)}
    script = REPO / "scripts" / "install_claude_tmux.sh"
    subprocess.run([str(script)], env=env, check=True, capture_output=True)
    subprocess.run([str(script)], env=env, check=True, capture_output=True)  # idempotent
    text = rc.read_text()
    assert text.count(">>> orion claude-tmux >>>") == 1 and "export KEEP=1" in text and "claude() {" in text
    assert (tmp_path / "cfg" / "orion" / "claude-tmux.conf").exists()
    subprocess.run([str(script), "--uninstall"], env=env, check=True, capture_output=True)
    assert rc.read_text() == "export KEEP=1\n"
