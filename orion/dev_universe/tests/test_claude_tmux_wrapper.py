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
        # The fake tmux has no servers: has-session fails, like a fresh name.
        guard = '[ "$3" = has-session ] && exit 1\n' if tool == "tmux" else ""
        f.write_text(f'#!/bin/sh\n{guard}echo "{tool} $*" >> "$LOG"\n')
        f.chmod(0o755)
    return f"{bin_dir}:/usr/bin:/bin"


def _call(tmp_path, args: str, env_extra: dict | None = None, tty: bool = True) -> str:
    log = tmp_path / "log"
    log.write_text("")
    # script(1) gives the shell a real terminal so the tty check is exercised.
    script_file = tmp_path / "run.sh"
    script_file.write_text(f'source "{FN}"\nclaude {args}\n')
    env = {"PATH": _stub_path(tmp_path) if not (tmp_path / "bin").exists() else f"{tmp_path / 'bin'}:/usr/bin:/bin",
           "LOG": str(log), "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "cfg"), **(env_extra or {})}
    if tty:
        cmd = ["script", "-qec", f"bash {script_file}", "/dev/null"]
    else:
        cmd = ["bash", str(script_file)]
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


@pytest.mark.parametrize("args", ["-p hi", "--print x", "--version", "mcp list", "agents", "--bg", "some-new-subcommand"])
def test_scripted_and_subcommand_calls_run_claude_directly(tmp_path, args):
    assert _call(tmp_path, args).strip() == f"claude {args}"


def test_a_prompt_argument_is_wrapped(tmp_path):
    out = _call(tmp_path, '"fix the bug"')
    assert out.startswith("tmux -L cc-"), out


def test_wrapper_returns_claudes_exit_status_not_tmuxs(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    # The fake tmux "runs" the session and the pane-died hook saved Claude's status 7.
    _stub_path(tmp_path)
    tm = tmp_path / "bin" / "tmux"
    tm.write_text('#!/bin/sh\n[ "$3" = has-session ] && exit 1\n'
                  f'for a; do case "$a" in cc-*) n="$a";; esac; done; printf "status=7\\n" > {ended}/$n.txt\nexit 0\n')
    tm.chmod(0o755)
    script_file = tmp_path / "rc.sh"
    script_file.write_text(f'source "{FN}"\nclaude; echo "rc=$?" > {tmp_path}/rc\n')
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "LOG": str(tmp_path / "log"), "HOME": str(tmp_path),
           "ORION_CC_ENDED_DIR": str(ended)}
    subprocess.run(["script", "-qec", f"bash {script_file}", "/dev/null"], env=env, cwd=tmp_path,
                   capture_output=True, text=True, timeout=20)
    assert (tmp_path / "rc").read_text().strip() == "rc=7"


def test_claude_resume_is_the_same_as_claude_reopen():
    out = subprocess.run(["bash", "-c", f'source "{FN}"; declare -f claude-resume'], capture_output=True, text=True).stdout
    assert "claude-reopen" in out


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
    conf = (tmp_path / "cfg" / "orion" / "claude-tmux.conf").read_text()
    assert "@HOOK@" not in conf and str(tmp_path / "cfg" / "orion" / "claude-tmux-hook.sh") in conf
    assert os.access(tmp_path / "cfg" / "orion" / "claude-tmux-hook.sh", os.X_OK)
    subprocess.run([str(script), "--uninstall"], env=env, check=True, capture_output=True)
    assert rc.read_text() == "export KEEP=1\n"


def _install(tmp_path, rc_text: str | None, *args: str, symlink: bool = False):
    rc = tmp_path / ".bashrc"
    if rc_text is not None:
        if symlink:
            real = tmp_path / "dotfiles-bashrc"
            real.write_text(rc_text)
            rc.symlink_to(real)
        else:
            rc.write_text(rc_text)
    env = {**os.environ, "BASHRC": str(rc), "XDG_CONFIG_HOME": str(tmp_path / "cfg"), "HOME": str(tmp_path)}
    return rc, subprocess.run([str(REPO / "scripts" / "install_claude_tmux.sh"), *args], env=env,
                              capture_output=True, text=True)


def test_installer_handles_missing_final_newline(tmp_path):
    rc, _ = _install(tmp_path, "export KEEP=1")
    assert "export KEEP=1\n# >>> orion claude-tmux >>>" in rc.read_text()
    _install(tmp_path, None, "--uninstall")
    assert rc.read_text().strip() == "export KEEP=1"


def test_installer_refuses_unbalanced_markers(tmp_path):
    text = "a\n# >>> orion claude-tmux >>>\nb\nimportant=1\n"
    rc, proc = _install(tmp_path, text, "--uninstall")
    assert proc.returncode != 0 and "refusing" in proc.stderr
    assert rc.read_text() == text


def test_installer_keeps_a_symlinked_bashrc_a_symlink(tmp_path):
    rc, proc = _install(tmp_path, "export KEEP=1\n", symlink=True)
    assert proc.returncode == 0 and rc.is_symlink()
    assert "claude() {" in (tmp_path / "dotfiles-bashrc").read_text()
    assert list(tmp_path.glob(".bashrc.orion-backup.*"))
