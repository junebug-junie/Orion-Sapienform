"""scripts/claude_tmux.bash: which calls go into tmux, and the exact tmux command."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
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
    assert f"new-session -s {name} -n {name} -c {tmp_path} -- claude --model opus" in out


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
    first = subprocess.run([str(script)], env=env, check=True, capture_output=True, text=True)
    hook_path = tmp_path / "cfg" / "orion" / "claude-tmux-hook.sh"
    with hook_path.open() as running:  # a "track" process keeps reading the script it started with
        before = hook_path.read_text()
        subprocess.run([str(script)], env=env, check=True, capture_output=True)  # idempotent
        assert os.fstat(running.fileno()).st_ino != hook_path.stat().st_ino and running.read() == before
    text = rc.read_text()
    assert text.count(">>> orion claude-tmux >>>") == 1 and "export KEEP=1" in text and "claude() {" in text
    conf = (tmp_path / "cfg" / "orion" / "claude-tmux.conf").read_text()
    assert "@HOOK@" not in conf and str(tmp_path / "cfg" / "orion" / "claude-tmux-hook.sh") in conf
    assert "#{window_name}" in conf
    assert "keeps the conf it loaded at start" in first.stdout
    assert "Enter=leave" in conf and "r=resume" in conf and ".brief.txt" in conf
    assert "bind-key -n r " in conf and "resume" in conf
    hook = (tmp_path / "cfg" / "orion" / "claude-tmux-hook.sh").read_text()
    assert "@REPO@" not in hook and str(REPO) in hook
    assert f"__orion_cc_repo={REPO}" in text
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


def test_reopen_row_prints_helper_lines(tmp_path):
    log = tmp_path / "py.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python3"
    stub.write_text(
        "#!/bin/sh\n"
        f'printf "PYTHONPATH=%s\\n" "$PYTHONPATH" >> "{log}"\n'
        f'printf "%s\\n" "$*" >> "{log}"\n'
        'printf "%s\\n" "ended  Sky map  (cc-main-1 · sky)"\n'
        'printf "%s\\n" "  ship the tests  open PRs: 2"\n'
    )
    stub.chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(
        ["bash", "-c", f'source "{FN}"; __orion_cc_print_choice 1 cc-main-1 ended /work/sky sid-1'],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "  1) ended  Sky map  (cc-main-1 · sky)\n    ship the tests  open PRs: 2\n"
    recorded = log.read_text()
    assert f"PYTHONPATH={REPO}" in recorded
    assert "list-label" in recorded
    assert "--session sid-1" in recorded and "--tmux cc-main-1" in recorded
    assert "--cwd /work/sky" in recorded and "--state ended" in recorded


def test_brief_row_says_the_brief_is_on_screen(tmp_path):
    log = tmp_path / "py.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python3"
    stub.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{log}"\n'
        "exit 1\n"
    )
    stub.chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(
        ["bash", "-c", f'source "{FN}"; __orion_cc_print_choice 2 cc-main-9 brief /work/sky sid-9'],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "  2) ended, brief on screen  cc-main-9  (/work/sky)\n"
    assert "--state ended, brief on screen" in log.read_text()


def test_reopen_row_falls_back_when_the_helper_fails(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python3"
    stub.write_text("#!/bin/sh\nexit 1\n")
    stub.chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(
        ["bash", "-c", f'source "{FN}"; __orion_cc_print_choice 2 cc-main-9 waiting /work/sky ""'],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.stdout == "  2) waiting  cc-main-9  (/work/sky)\n"


def test_resume_flag_starts_claude_resume_in_the_saved_folder(tmp_path):
    ended = tmp_path / "ended"
    work = tmp_path / "work"
    ended.mkdir()
    work.mkdir()
    log = tmp_path / "log"
    _stub_path(tmp_path)
    tm = tmp_path / "bin" / "tmux"
    tm.write_text(
        "#!/bin/sh\n"
        'echo "tmux $*" >> "$LOG"\n'
        'name=""\n'
        'for a in "$@"; do\n'
        '  case "$a" in cc-*) name="$a" ;; esac\n'
        "done\n"
        'case " $* " in\n'
        '  *" has-session "*) exit 1 ;;\n'
        '  *" kill-server "*|*" kill-session "*) exit 0 ;;\n'
        "esac\n"
        'if echo "$*" | grep -q -- "--resume"; then\n'
        '  echo "second $name" >> "$LOG"\n'
        '  printf "status=9\\n" > "$ORION_CC_ENDED_DIR/$name.txt"\n'
        "  exit 0\n"
        "fi\n"
        'echo "first $name" >> "$LOG"\n'
        'printf "resume=1\\nsession=sid-123\\ncwd=%s\\nstatus=7\\n" "$ORION_CC_SAVED" > "$ORION_CC_ENDED_DIR/$name.txt"\n'
        "exit 0\n"
    )
    tm.chmod(0o755)
    script_file = tmp_path / "rc.sh"
    script_file.write_text(f'source "{FN}"\nclaude; echo "rc=$?" > {tmp_path}/rc\n')
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "LOG": str(log),
        "HOME": str(tmp_path),
        "ORION_CC_ENDED_DIR": str(ended),
        "ORION_CC_SAVED": str(work),
    }
    subprocess.run(
        ["script", "-qec", f"bash {script_file}", "/dev/null"],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    recorded = log.read_text()
    assert "--resume sid-123" in recorded, recorded
    assert f"-c {work}" in recorded, recorded
    assert "kill-server" in recorded, recorded
    first = next(line.split()[1] for line in recorded.splitlines() if line.startswith("first "))
    second = next(line.split()[1] for line in recorded.splitlines() if line.startswith("second "))
    assert first != second
    restored = (ended / f"{first}.txt").read_text()
    assert "session=sid-123" in restored
    assert "resume=" not in restored
    assert not (ended / f"{first}.claim").exists()
    assert (ended / f"{second}.txt").read_text() == "status=9\n"
    assert (tmp_path / "rc").read_text().strip() == "rc=9"


def test_resume_flag_without_a_session_id_keeps_claudes_exit_status(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    _stub_path(tmp_path)
    tm = tmp_path / "bin" / "tmux"
    tm.write_text(
        "#!/bin/sh\n"
        '[ "$3" = has-session ] && exit 1\n'
        'for a; do case "$a" in cc-*) n="$a";; esac; done\n'
        f'printf "resume=1\\nstatus=7\\n" > {ended}/$n.txt\n'
        "exit 0\n"
    )
    tm.chmod(0o755)
    script_file = tmp_path / "rc.sh"
    script_file.write_text(f'source "{FN}"\nclaude; echo "rc=$?" > {tmp_path}/rc\n')
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "ORION_CC_ENDED_DIR": str(ended),
    }
    subprocess.run(
        ["script", "-qec", f"bash {script_file}", "/dev/null"],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert (tmp_path / "rc").read_text().strip() == "rc=7"


def _run_reopen(tmp_path: Path, *, attached: str, write_resume: bool, showing: bool = False):
    """One fake cc-* server. Attach either writes resume=1 or exits 6."""
    ended = tmp_path / "ended"
    work = tmp_path / "work"
    ended.mkdir()
    work.mkdir()
    log = tmp_path / "log"
    log.write_text("")
    short = Path(tempfile.mkdtemp(prefix="occr-"))
    name = "cc-reopen-1"
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock_dir = short / f"tmux-{os.getuid()}"
        sock_dir.mkdir(parents=True)
        sock.bind(str(sock_dir / name))
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "tmux").write_text(
            "#!/bin/sh\n"
            'echo "tmux $*" >> "$LOG"\n'
            'name=""; prev=""\n'
            'for a in "$@"; do\n'
            '  if [ "$prev" = "-L" ]; then name="$a"; fi\n'
            '  prev="$a"\n'
            "done\n"
            'case " $* " in\n'
            '  *" display-message "*)\n'
            '    printf "%s\\t%s\\t%s\\n" "0" "$PANE_ATT" "$ORION_CC_SAVED"\n'
            "    exit 0 ;;\n"
            '  *" attach "*)\n'
            '    if [ "$WRITE_RESUME" = 1 ]; then\n'
            '      printf "resume=1\\nsession=sid-reopen\\ncwd=%s\\nstatus=3\\n" '
            '"$ORION_CC_SAVED" > "$ORION_CC_ENDED_DIR/$name.txt"\n'
            "      exit 0\n"
            "    fi\n"
            "    exit 6 ;;\n"
            "esac\n"
            "exit 0\n"
        )
        (bin_dir / "claude").write_text(
            "#!/bin/sh\n"
            'printf "claude %s pwd=%s\\n" "$*" "$(pwd)" >> "$LOG"\n'
            "exit 4\n"
        )
        (bin_dir / "python3").write_text("#!/bin/sh\nexit 1\n")
        for tool in ("tmux", "claude", "python3"):
            (bin_dir / tool).chmod(0o755)
        if showing:
            (ended / "cc-reopen-1.showing").write_text("", encoding="utf-8")
            (ended / "cc-reopen-1.briefed").write_text("", encoding="utf-8")
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "LOG": str(log),
            "ORION_CC_ENDED_DIR": str(ended),
            "ORION_CC_SAVED": str(work),
            "TMUX_TMPDIR": str(short),
            "PANE_ATT": attached,
            "WRITE_RESUME": "1" if write_resume else "0",
        }
        proc = subprocess.run(
            ["bash", "-c", f'source "{FN}"; claude-reopen; echo "rc=$?"'],
            input="1\n",
            capture_output=True,
            text=True,
            env=env,
            timeout=20,
        )
        return proc, log.read_text(), ended
    finally:
        sock.close()
        shutil.rmtree(short, ignore_errors=True)


@pytest.mark.parametrize("attached", ["0", "1"])
def test_reopen_attach_consumes_resume_flag(tmp_path, attached):
    proc, recorded, ended = _run_reopen(tmp_path, attached=attached, write_resume=True)
    assert proc.returncode == 0, proc.stderr
    assert "rc=4" in proc.stdout, (proc.stdout, proc.stderr, recorded)
    assert "claude --resume sid-reopen" in recorded, recorded
    assert f"pwd={tmp_path / 'work'}" in recorded, recorded
    assert "kill-server" in recorded, recorded
    restored = (ended / "cc-reopen-1.txt").read_text()
    assert "session=sid-reopen" in restored
    assert "resume=" not in restored
    assert not (ended / "cc-reopen-1.claim").exists()
    assert list(ended.glob("cc-reopen-1.txt.claim.*")) == []


def test_reopen_brief_attaches_then_consumes_resume(tmp_path):
    proc, recorded, ended = _run_reopen(tmp_path, attached="0", write_resume=True, showing=True)
    assert proc.returncode == 0, proc.stderr
    assert "ended, brief on screen" in proc.stdout
    assert "rc=4" in proc.stdout, (proc.stdout, proc.stderr, recorded)
    assert " attach" in recorded
    assert "claude --resume sid-reopen" in recorded, recorded
    assert not (ended / "cc-reopen-1.briefed").exists()


def test_reopen_attach_without_resume_keeps_attach_status(tmp_path):
    proc, recorded, _ended = _run_reopen(tmp_path, attached="0", write_resume=False)
    assert "rc=6" in proc.stdout, (proc.stdout, proc.stderr, recorded)
    assert "claude --resume" not in recorded, recorded
    assert " attach" in recorded


def test_overlapping_resume_claim_starts_claude_once(tmp_path):
    ended = tmp_path / "ended"
    work = tmp_path / "work"
    ended.mkdir()
    work.mkdir()
    name = "cc-race"
    (ended / f"{name}.txt").write_text(
        f"resume=1\nsession=sid-race\ncwd={work}\nstatus=0\n",
        encoding="utf-8",
    )
    log = tmp_path / "log"
    log.write_text("")
    release = tmp_path / "release"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Hold the winner inside sed until the other process has tried the lock.
    # A fixed sleep lost on CI: the second bash started after the first had
    # already released the lock, so both started Claude.
    (bin_dir / "sed").write_text(
        '#!/bin/bash\n'
        'i=0\n'
        'while [ ! -f "$RELEASE" ] && [ "$i" -lt 400 ]; do\n'
        '  sleep 0.05\n'
        '  i=$((i + 1))\n'
        'done\n'
        'exec /usr/bin/sed "$@"\n'
    )
    (bin_dir / "tmux").write_text('#!/bin/sh\necho "tmux $*" >> "$LOG"\nexit 0\n')
    (bin_dir / "claude").write_text('#!/bin/sh\nprintf "claude %s\\n" "$*" >> "$LOG"\nexit 0\n')
    # The uutils mkdir of Ubuntu 26.04 can succeed in two processes at once, so it must not be the lock.
    (bin_dir / "mkdir").write_text('#!/bin/sh\nexec /usr/bin/mkdir -p "$@"\n')
    for tool in ("sed", "tmux", "claude", "mkdir"):
        (bin_dir / tool).chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LOG": str(log),
        "ORION_CC_ENDED_DIR": str(ended),
        "CLAUDE_NO_TMUX": "1",
        "RELEASE": str(release),
    }
    procs = []
    for i in (1, 2):
        rc_path = tmp_path / f"rc-{i}"
        runner = tmp_path / f"run-{i}.sh"
        runner.write_text(
            f'source "{FN}"\n__orion_cc_consume_resume {name}\necho $? > "{rc_path}"\n'
        )
        procs.append(subprocess.Popen(
            ["bash", str(runner)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ))
    # The loser returns at once. Release the winner only after that.
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and all(proc.poll() is None for proc in procs):
        time.sleep(0.05)
    release.write_text("1", encoding="utf-8")
    for proc in procs:
        _out, err = proc.communicate(timeout=20)
        assert proc.returncode == 0, err
    recorded = log.read_text()
    assert recorded.count("claude --resume sid-race") == 1, recorded
    assert recorded.count("kill-server") == 1, recorded
    codes = sorted((tmp_path / f"rc-{i}").read_text().strip() for i in (1, 2))
    assert codes == ["0", "1"], (codes, recorded)
    restored = (ended / f"{name}.txt").read_text()
    assert "session=sid-race" in restored
    assert "resume=" not in restored
    assert not (ended / f"{name}.claim").exists()
    assert list(ended.glob(f"{name}.txt.claim.*")) == []


def test_failed_consume_resume_leaves_the_ended_row(tmp_path):
    ended = tmp_path / "ended"
    work = tmp_path / "work"
    ended.mkdir()
    work.mkdir()
    name = "cc-fail"
    (ended / f"{name}.txt").write_text(
        f"resume=1\nsession=sid-keep\ncwd={work}\nstatus=2\n",
        encoding="utf-8",
    )
    (ended / f"{name}.resume").write_text("resume=1\n", encoding="utf-8")
    (ended / f"{name}.briefed").write_text("", encoding="utf-8")
    log = tmp_path / "log"
    log.write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tmux").write_text('#!/bin/sh\necho "tmux $*" >> "$LOG"\nexit 0\n')
    (bin_dir / "claude").write_text('#!/bin/sh\nprintf "claude %s\\n" "$*" >> "$LOG"\nexit 1\n')
    for tool in ("tmux", "claude"):
        (bin_dir / tool).chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LOG": str(log),
        "ORION_CC_ENDED_DIR": str(ended),
        "CLAUDE_NO_TMUX": "1",
    }
    proc = subprocess.run(
        ["bash", "-c", f'source "{FN}"; __orion_cc_consume_resume {name}; echo "rc=$?"'],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "rc=1" in proc.stdout
    assert "claude --resume sid-keep" in log.read_text()
    restored = (ended / f"{name}.txt").read_text()
    assert "session=sid-keep" in restored
    assert "status=2" in restored
    assert "resume=" not in restored
    assert not (ended / f"{name}.resume").exists()
    assert not (ended / f"{name}.briefed").exists()
    assert not (ended / f"{name}.claim").exists()


def test_consume_resume_leaves_briefed_when_resume_was_not_claimed(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    name = "cc-stay"
    (ended / f"{name}.txt").write_text("session=sid-stay\nstatus=0\n", encoding="utf-8")
    (ended / f"{name}.briefed").write_text("", encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "ORION_CC_ENDED_DIR": str(ended),
        "CLAUDE_NO_TMUX": "1",
    }
    proc = subprocess.run(
        ["bash", "-c", f'source "{FN}"; __orion_cc_consume_resume {name}; echo "rc=$?"'],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert "rc=1" in proc.stdout, proc.stderr
    assert (ended / f"{name}.briefed").is_file()


def test_resume_file_without_txt_flag_still_resumes(tmp_path):
    ended = tmp_path / "ended"
    work = tmp_path / "work"
    ended.mkdir()
    work.mkdir()
    name = "cc-flag"
    (ended / f"{name}.txt").write_text(
        f"session=sid-flag\ncwd={work}\nstatus=0\n",
        encoding="utf-8",
    )
    (ended / f"{name}.resume").write_text("resume=1\n", encoding="utf-8")
    (ended / f"{name}.briefed").write_text("", encoding="utf-8")
    log = tmp_path / "log"
    log.write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tmux").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "claude").write_text('#!/bin/sh\nprintf "claude %s\\n" "$*" >> "$LOG"\nexit 0\n')
    for tool in ("tmux", "claude"):
        (bin_dir / tool).chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LOG": str(log),
        "ORION_CC_ENDED_DIR": str(ended),
        "CLAUDE_NO_TMUX": "1",
    }
    proc = subprocess.run(
        ["bash", "-c", f'source "{FN}"; __orion_cc_consume_resume {name}; echo "rc=$?"'],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert "rc=0" in proc.stdout, proc.stderr
    assert "claude --resume sid-flag" in log.read_text()
    assert "session=sid-flag" in (ended / f"{name}.txt").read_text()
    assert "resume=" not in (ended / f"{name}.txt").read_text()
    assert not (ended / f"{name}.resume").exists()
    assert not (ended / f"{name}.briefed").exists()


def test_failed_menu_resume_keeps_the_closed_row(tmp_path):
    ended = tmp_path / "ended"
    work = tmp_path / "work"
    ended.mkdir()
    work.mkdir()
    name = "cc-closed-1"
    (ended / f"{name}.txt").write_text(
        f"resume=1\nsession=sid-keep\ncwd={work}\nstatus=0\n",
        encoding="utf-8",
    )
    (ended / f"{name}.resume").write_text("resume=1\n", encoding="utf-8")
    log = tmp_path / "log"
    log.write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tmux").write_text('#!/bin/sh\necho "tmux $*" >> "$LOG"\nexit 0\n')
    (bin_dir / "claude").write_text('#!/bin/sh\nprintf "claude %s pwd=%s\\n" "$*" "$(pwd)" >> "$LOG"\nexit 1\n')
    (bin_dir / "python3").write_text("#!/bin/sh\nexit 1\n")
    for tool in ("tmux", "claude", "python3"):
        (bin_dir / tool).chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LOG": str(log),
        "ORION_CC_ENDED_DIR": str(ended),
        "CLAUDE_NO_TMUX": "1",
    }
    proc = subprocess.run(
        ["bash", "-c", f'source "{FN}"; claude-reopen; echo "rc=$?"'],
        input="1\n",
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "rc=1" in proc.stdout, proc.stdout
    recorded = log.read_text()
    assert "claude --resume sid-keep" in recorded, recorded
    assert f"pwd={work}" in recorded
    restored = (ended / f"{name}.txt").read_text()
    assert "session=sid-keep" in restored
    assert "resume=" not in restored
    assert not (ended / f"{name}.resume").exists()


def test_closed_list_clears_resume_flag_and_a_live_socket_keeps_it(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-stale.txt").write_text("session=sid-stale\ncwd=/work/sky\nstatus=0\n", encoding="utf-8")
    (ended / "cc-stale.resume").write_text("resume=1\n", encoding="utf-8")
    (ended / "cc-stale.showing").write_text("", encoding="utf-8")
    (ended / "cc-stale.briefed").write_text("", encoding="utf-8")
    (ended / "cc-live.txt").write_text("resume=1\nsession=sid-live\ncwd=/work/live\n", encoding="utf-8")
    (ended / "cc-live.resume").write_text("resume=1\n", encoding="utf-8")
    (ended / "cc-live.showing").write_text("", encoding="utf-8")
    (ended / "cc-live.briefed").write_text("", encoding="utf-8")
    short = Path(tempfile.mkdtemp(prefix="occl-"))
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock_dir = short / f"tmux-{os.getuid()}"
        sock_dir.mkdir(parents=True)
        sock.bind(str(sock_dir / "cc-live"))
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "tmux").write_text("#!/bin/sh\nprintf '0\\t0\\t/work/live\\n'\nexit 0\n")
        (bin_dir / "tmux").chmod(0o755)
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "ORION_CC_ENDED_DIR": str(ended),
            "TMUX_TMPDIR": str(short),
        }
        proc = subprocess.run(
            ["bash", "-c", f'source "{FN}"; __orion_cc_list'],
            capture_output=True, text=True, env=env, timeout=20,
        )
    finally:
        sock.close()
        shutil.rmtree(short, ignore_errors=True)
    assert proc.returncode == 0, proc.stderr
    assert "cc-stale\tclosed\t/work/sky\tsid-stale" in proc.stdout
    assert "cc-live\tbrief\t/work/live\tsid-live" in proc.stdout
    assert not (ended / "cc-stale.resume").exists()
    assert not (ended / "cc-stale.showing").exists()
    assert not (ended / "cc-stale.briefed").exists()
    assert (ended / "cc-live.resume").read_text() == "resume=1\n"
    assert (ended / "cc-live.showing").is_file()
    assert (ended / "cc-live.briefed").is_file()


def test_list_brief_from_the_pane_command_and_ssh_counts_it_as_ended(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-old.txt").write_text("session=sid-old\ncwd=/work/old\nstatus=0\n", encoding="utf-8")
    (ended / "cc-flag.txt").write_text("session=sid-flag\ncwd=/work/flag\nstatus=4\n", encoding="utf-8")
    (ended / "cc-flag.showing").write_text("", encoding="utf-8")
    (ended / "cc-pane.txt").write_text("session=sid-pane\ncwd=/work/pane\nstatus=4\n", encoding="utf-8")
    (ended / "cc-dead.txt").write_text("session=sid-dead\ncwd=/work/dead\nstatus=4\n", encoding="utf-8")
    (ended / "cc-dead.showing").write_text("", encoding="utf-8")
    (ended / "cc-dead.briefed").write_text("", encoding="utf-8")
    short = Path(tempfile.mkdtemp(prefix="occb-"))
    socks = []
    try:
        sock_dir = short / f"tmux-{os.getuid()}"
        sock_dir.mkdir(parents=True)
        for name in ("cc-wait", "cc-flag", "cc-pane", "cc-dead"):
            sock = socket.socket(socket.AF_UNIX)
            sock.bind(str(sock_dir / name))
            socks.append(sock)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "tmux").write_text(
            "#!/bin/sh\n"
            'name=""; prev=""\n'
            'for a in "$@"; do\n'
            '  if [ "$prev" = "-L" ]; then name="$a"; fi\n'
            '  prev="$a"\n'
            "done\n"
            'case "$name" in\n'
            '  cc-pane) printf "0\\t0\\t/work/pane\\t/bin/bash hook show-brief cc-pane\\n" ;;\n'
            '  cc-flag) printf "0\\t0\\t/work/flag\\tsleep\\n" ;;\n'
            '  cc-dead) printf "1\\t0\\t/work/dead\\t/bin/bash hook show-brief cc-dead\\n" ;;\n'
            '  *) printf "0\\t0\\t/work/wait\\tsleep\\n" ;;\n'
            "esac\n"
            "exit 0\n",
            encoding="utf-8",
        )
        (bin_dir / "tmux").chmod(0o755)
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "ORION_CC_ENDED_DIR": str(ended),
            "TMUX_TMPDIR": str(short),
            "SSH_CONNECTION": "1.2.3.4 1 5.6.7.8 22",
        }
        script_file = tmp_path / "login.sh"
        script_file.write_text(f'source "{FN}"\n__orion_cc_list\n')
        proc = subprocess.run(
            ["script", "-qec", f"bash {script_file}", "/dev/null"],
            capture_output=True, text=True, env=env, timeout=20,
        )
    finally:
        for sock in socks:
            sock.close()
        shutil.rmtree(short, ignore_errors=True)
    assert proc.returncode == 0, proc.stderr
    text = " ".join(proc.stdout.split())
    assert "cc-wait\twaiting\t/work/wait\t" in proc.stdout
    assert "cc-flag\tbrief\t/work/flag\tsid-flag" in proc.stdout
    assert "cc-pane\tbrief\t/work/pane\tsid-pane" in proc.stdout
    assert "cc-dead\tended\t/work/dead\tsid-dead" in proc.stdout
    assert "cc-dead\tbrief\t" not in proc.stdout
    assert (ended / "cc-dead.showing").is_file()
    assert (ended / "cc-dead.briefed").is_file()
    assert "cc-old\tclosed\t/work/old\tsid-old" in proc.stdout
    assert "Claude: 1 running with no window, 4 ended in the last 3 days." in text


def test_missing_brief_helper_warns_once(tmp_path):
    proc = subprocess.run(
        ["bash", "-c",
         f'source "{FN}"\n'
         '__orion_cc_repo=/no/such/orion-checkout\n'
         '__orion_cc_print_choice 1 cc-a ended /work sid-1\n'
         '__orion_cc_print_choice 2 cc-b ended /work sid-2\n'
         'echo --- >&2\n'
         'unset __orion_cc_brief_warned\n'
         '__orion_cc_print_choice 3 cc-c ended /work sid-3\n'],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ended  cc-a" in proc.stdout
    message = "claude-tmux: session brief helper missing (re-run scripts/install_claude_tmux.sh)"
    assert proc.stderr.splitlines() == [message, "---", message]


def test_installer_keeps_a_symlinked_bashrc_a_symlink(tmp_path):
    rc, proc = _install(tmp_path, "export KEEP=1\n", symlink=True)
    assert proc.returncode == 0 and rc.is_symlink()
    assert "claude() {" in (tmp_path / "dotfiles-bashrc").read_text()
    assert list(tmp_path.glob(".bashrc.orion-backup.*"))


def _left(tmp_path, name: str, *, alive: bool, saved: str | None = None, rc: int = 0,
          cwd: str = "", call: str = "__orion_cc_say_left") -> str:
    bin_dir, ended = tmp_path / "bin", tmp_path / "ended"
    bin_dir.mkdir()
    ended.mkdir()
    (bin_dir / "tmux").write_text(f"#!/bin/sh\nexit {0 if alive else 1}\n")
    (bin_dir / "tmux").chmod(0o755)
    if saved:
        (ended / f"{name}{saved}").write_text(f"status=0\nsession=sid-1\ncwd={cwd}\nresume=1\n")
    return subprocess.run(["bash", "-c", f'source "{FN}"; {call} {name} {rc}'], cwd=tmp_path, capture_output=True,
                          text=True, env={"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path),
                                          "ORION_CC_ENDED_DIR": str(ended)}).stdout


def test_leaving_an_ended_session_names_it_and_how_to_resume(tmp_path):
    # alive: the brief pane keeps the tmux server up after Claude has ended.
    (tmp_path / "a b").mkdir()
    out = _left(tmp_path, "cc-main-1a2b", alive=True, saved=".txt", cwd=str(tmp_path / "a b"))
    assert out == f"Left cc-main-1a2b (ended). Resume: cd {tmp_path}/a\\ b && claude --resume sid-1\n"


@pytest.mark.parametrize("cwd", ["/nowhere/gone", ""])
def test_a_refused_resume_is_not_followed_by_a_resume_line(tmp_path, cwd):
    out = _left(tmp_path, "cc-main-1a2b", alive=True, saved=".txt", cwd=cwd, call="__orion_cc_attach")
    assert "Not resumed: the folder" in out
    assert f"No resume: its folder {cwd or '(not saved)'} is gone. Session id: sid-1" in out
    assert "claude --resume" not in out and str(tmp_path) not in out


def test_leaving_a_running_session_says_it_still_runs(tmp_path):
    assert _left(tmp_path, "cc-main-1a2b", alive=True, saved=".live") == (
        "Left cc-main-1a2b (still running). Back in: cc cc-main-1a2b\n")


@pytest.mark.parametrize("alive", [True, False])
def test_a_failed_attach_or_start_is_not_called_left(tmp_path, alive):
    assert _left(tmp_path, "cc-main-1a2b", alive=alive, rc=1) == ""


def test_a_new_session_never_takes_a_name_with_a_saved_row(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-x-0001.txt").write_text("status=7\nsession=old\n")
    log = tmp_path / "log"
    log.write_text("")
    run = tmp_path / "run.sh"
    run.write_text(f'source "{FN}"\n__orion_cc_name() {{ if [ -e "{tmp_path}/n" ]; then printf cc-x-0002; '
                   f'else : > "{tmp_path}/n"; printf cc-x-0001; fi; }}\nclaude\n')
    env = {"PATH": _stub_path(tmp_path), "LOG": str(log), "HOME": str(tmp_path), "ORION_CC_ENDED_DIR": str(ended)}
    subprocess.run(["script", "-qec", f"bash {run}", "/dev/null"], env=env, cwd=tmp_path, capture_output=True, timeout=20)
    assert "new-session -s cc-x-0002" in log.read_text() and "new-session -s cc-x-0001" not in log.read_text()


def test_installed_cc_replaces_a_hand_written_one_above_it(tmp_path):
    """Juniper's own cc() sat below the old block. A reinstall appends the block, so ours wins."""
    script = REPO / "scripts" / "install_claude_tmux.sh"
    rc = tmp_path / ".bashrc"
    rc.write_text("# >>> orion claude-tmux >>>\nold\n# <<< orion claude-tmux <<<\ncc() { echo MINE; }\n")
    env = {**os.environ, "BASHRC": str(rc), "XDG_CONFIG_HOME": str(tmp_path / "cfg"), "HOME": str(tmp_path)}
    subprocess.run([str(script)], env=env, check=True, capture_output=True)
    out = subprocess.run(["bash", "-c", f'source "{rc}"; declare -f cc'], capture_output=True, text=True, env=env).stdout
    assert "__orion_cc_attach" in out and "MINE" not in out


def test_real_tmux_exit_and_cc_both_name_the_session(tmp_path):
    """The whole path on a real tmux: claude exits, Enter leaves the pane, the shell names it.
    Then cc, by part of the name, on a session that keeps running after the detach."""
    short = Path(tempfile.mkdtemp(prefix="occ-"))
    try:
        bin_dir, ended, work = tmp_path / "bin", tmp_path / "ended", tmp_path / "work"
        for d in (bin_dir, ended, work):
            d.mkdir()
        (bin_dir / "claude").write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / "claude").chmod(0o755)
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "TMUX_TMPDIR": str(short), "TERM": "xterm",
               "ORION_CC_ENDED_DIR": str(ended), "XDG_CONFIG_HOME": str(tmp_path / "cfg")}
        run = tmp_path / "run.sh"
        run.write_text(f'source "{FN}"\nclaude\n'
                       'tmux -L cc-other-9f9f new-session -d -s x "sleep 60"\n'
                       '(sleep 1; tmux -L cc-other-9f9f detach-client -s x) &\n'
                       'cc other\ntmux -L cc-other-9f9f kill-server\n')
        out = subprocess.run(["script", "-qec", f"bash {run}", "/dev/null"], env=env, cwd=work, capture_output=True,
                             text=True, timeout=30).stdout
    finally:
        shutil.rmtree(short, ignore_errors=True)
    import re
    assert re.search(r"Left cc-work-[0-9a-f]{4} \(ended\)\.", out), out
    assert "Left cc-other-9f9f (still running). Back in: cc cc-other-9f9f" in out, out


@pytest.mark.parametrize("cwd", ["gone", ""])
def test_a_session_whose_folder_is_gone_is_not_resumed_somewhere_else(tmp_path, cwd):
    ended = tmp_path / "ended"
    ended.mkdir()
    folder = str(tmp_path / cwd) if cwd else ""
    row = f"session=sid-1\ncwd={folder}\nstatus=0\n"
    _stub_path(tmp_path)
    log = tmp_path / "log"
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path), "ORION_CC_ENDED_DIR": str(ended),
           "TMUX_TMPDIR": str(tmp_path), "LOG": str(log)}
    runs = [("__orion_cc_consume_resume cc-x", "resume=1\n")]
    if cwd:  # with no folder saved, claude-reopen stops earlier, with its own message
        runs.append(("claude-reopen <<< 1", ""))
    for run, resume in runs:
        log.write_text("")
        (ended / "cc-x.txt").write_text(row + resume)
        proc = subprocess.run(["bash", "-c", f'source "{FN}"; {run}; echo "rc=$? did=$__orion_cc_did_resume"'],
                              env=env, cwd=tmp_path, capture_output=True, text=True, timeout=20)
        assert "Not resumed: the folder" in proc.stdout and "sid-1" in proc.stdout, (proc.stdout, proc.stderr)
        assert "rc=1 did=\n" in proc.stdout
        assert "claude" not in log.read_text()
        assert (ended / "cc-x.txt").read_text() == row  # still listed, and not asked to resume again


@pytest.mark.parametrize("call", ["__orion_cc_attach", "claude"])
def test_a_refused_resume_is_an_error_not_the_ended_sessions_status(tmp_path, call):
    out = _left(tmp_path, "cc-main-1a2b", alive=call != "claude", saved=".txt", cwd="/nowhere/gone",
                call=f"__orion_cc_name() {{ echo cc-main-1a2b; }}; __orion_cc_should_wrap() {{ true; }}; trap 'echo rc=$?' EXIT; {call}")
    assert "Not resumed: the folder" in out and out.endswith("rc=1\n")


def _reopen(tmp_path, args: str, repo: str = str(REPO), rows: int = 0) -> str:
    ended = tmp_path / "ended"
    if not ended.exists():
        ended.mkdir()
        saved = {"cc-a-0001": ("s1", "/w/blue"), "cc-b-0002": ("s2", "/w/red"), "cc-c-0003": ("s3", "")}
        saved.update({f"cc-n-{i:04d}": (f"n{i}", "/w/n") for i in range(rows)})
        for name, (sid, cwd) in saved.items():
            (ended / f"{name}.txt").write_text(f"status=0\nsession={sid}\ncwd={cwd}\n")
        snap = tmp_path / ".orion" / "dev-universe"
        snap.mkdir(parents=True)
        (snap / "snapshot.json").write_text(json.dumps({"sessions": [
            {"id": "s1", "title": "Sky\tmap", "last_prompt": "ship it", "last_at": "2026-01-01T00:00:00Z", "cwd": "/w/blue"},
            {"id": "s2", "title": "Slow hub", "last_at": "2026-01-03T00:00:00Z", "cwd": "/w/red"}], "bodies": []}))
    proc = subprocess.run(["bash", "-c", f'source "{FN}"; __orion_cc_repo={repo}; claude-reopen {args}; echo "rc=$?"'],
                          capture_output=True, text=True, cwd=tmp_path, timeout=30,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "ORION_CC_ENDED_DIR": str(ended),
                               "TMUX_TMPDIR": str(tmp_path)})
    return proc.stdout


def test_reopen_shows_the_newest_first_and_finds_words(tmp_path):
    lines = _reopen(tmp_path, "<<< ''").splitlines()
    assert lines[0].startswith("  1) closed  Slow hub") and lines[1].startswith("  2) closed  Sky map")
    assert "cc-c-0003" in lines[3]
    for words in ("sky", "MAP blue", "ship", "cc-a"):  # title, folder, last prompt, name
        out = _reopen(tmp_path, f"{words} <<< ''")
        assert "Sky map" in out and "Slow hub" not in out, words
    assert "No session matches 'sky red'" in _reopen(tmp_path, "sky red <<< ''")


def test_reopen_says_how_many_it_left_out(tmp_path):
    out = _reopen(tmp_path, "<<< ''", rows=30)
    assert "  20) " in out and "  21) " not in out and "The 20 newest of 33." in out


def test_reopen_picks_the_row_it_showed_also_with_an_empty_folder(tmp_path):
    assert "folder /w/blue of this session no longer exists (the worktree was probably removed). Session id: s1" in _reopen(tmp_path, "sky <<< 1")
    assert "folder (not saved) of this session no longer exists (the worktree was probably removed). Session id: s3" in _reopen(tmp_path, "cc-c <<< 1")


def test_reopen_without_the_helper_still_filters_by_name_and_folder(tmp_path):
    out = _reopen(tmp_path, "BLUE <<< ''", repo="/no/such/checkout")
    assert "cc-a-0001" in out and "cc-b-0002" not in out
