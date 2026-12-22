"""Hook and installer checks that stub tmux or python. No real tmux server.

These stay out of test_claude_tmux_hook.py so a missing tmux binary does not
skip the race-guard tests.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import uuid
from pathlib import Path

from orion.dev_universe.control.log import EventLog
from orion.dev_universe.tests._claude_tmux_hook_testlib import (
    REPO,
    _show_brief,
    _stub_python,
    _stub_tmux,
)


def test_enter_leaves_and_r_marks_resume():
    conf_text = (REPO / "scripts" / "claude_tmux.conf").read_text()
    assert "bind-key -n Enter if-shell -F '#{pane_dead}' 'kill-session' 'send-keys Enter'" in conf_text
    assert "set -g remain-on-exit on" in conf_text
    assert "bind-key -n r if-shell -F '#{pane_dead}'" in conf_text
    assert '@HOOK@ resume #{session_name}' in conf_text
    assert "kill-session" in conf_text.split("bind-key -n r", 1)[1]
    assert "Enter=leave" in conf_text and "r=resume" in conf_text
    assert "remain-on-exit-format" in conf_text
    assert "#{window_name}.brief.txt" in conf_text
    assert "#{session_name}.brief.txt" not in conf_text  # empty on a dead pane (tmux 3.4)
    assert "fallback" in conf_text


def test_ended_hook_writes_brief_and_keeps_a_resume_flag(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-fast.txt").write_text("resume=1\n", encoding="utf-8")
    (ended / "cc-fast.live").write_text("session=sid-1\ncwd=/work/here\n", encoding="utf-8")
    log = _stub_python(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "ORION_CC_ENDED_DIR": str(ended),
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "ended", "cc-fast", "%1", "4"],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    saved = (ended / "cc-fast.txt").read_text()
    assert "status=4" in saved and "session=sid-1" in saved and "cwd=/work/here" in saved
    assert "resume=1" in saved
    assert not (ended / "cc-fast.live").exists()
    recorded = log.read_text()
    assert f"PYTHONPATH={REPO}" in recorded
    assert "write-brief" in recorded and "--tmux cc-fast" in recorded
    assert (ended / "cc-fast.brief.txt").read_text() == "brief cc-fast\n"


def test_resume_verb_writes_resume_file(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-fast.txt").write_text("session=sid-1\nstatus=0\n", encoding="utf-8")
    env = {**os.environ, "ORION_CC_ENDED_DIR": str(ended), "HOME": str(tmp_path)}
    subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "resume", "cc-fast"],
        check=True, env=env, timeout=20,
    )
    assert (ended / "cc-fast.txt").read_text() == "session=sid-1\nstatus=0\n"
    assert (ended / "cc-fast.resume").read_text() == "resume=1\n"
    assert not (ended / "cc-fast.resume.tmp").exists()
    subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "resume", "../cc-fast"],
        check=True, env=env, timeout=20,
    )
    assert (ended / "cc-fast.txt").read_text() == "session=sid-1\nstatus=0\n"
    assert (ended / "cc-fast.resume").read_text() == "resume=1\n"
    subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "resume", "cc-new"],
        check=True, env=env, timeout=20,
    )
    assert (ended / "cc-new.resume").read_text() == "resume=1\n"
    assert not (ended / "cc-new.txt").exists()


def test_ended_keeps_resume_from_the_resume_file(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-fast.resume").write_text("resume=1\n", encoding="utf-8")
    (ended / "cc-fast.live").write_text("session=sid-1\ncwd=/work/here\n", encoding="utf-8")
    log = _stub_python(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "ORION_CC_ENDED_DIR": str(ended),
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "ended", "cc-fast", "%1", "4"],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    saved = (ended / "cc-fast.txt").read_text()
    assert "status=4" in saved and "session=sid-1" in saved and "resume=1" in saved
    assert "write-brief" in log.read_text()


def test_resume_file_appearing_during_ended_rewrite_is_kept(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-fast.live").write_text("session=sid-1\ncwd=/work/here\n", encoding="utf-8")
    hook = tmp_path / "race.sh"
    hook.write_text(
        "#!/bin/sh\n"
        f'printf "resume=1\\n" > "{ended}/cc-fast.resume.tmp"\n'
        f'mv "{ended}/cc-fast.resume.tmp" "{ended}/cc-fast.resume"\n'
    )
    hook.chmod(0o755)
    log = _stub_python(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "ORION_CC_ENDED_DIR": str(ended),
        "HOME": str(tmp_path),
        "ORION_CC_ENDED_RACE_HOOK": str(hook),
    }
    proc = subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "ended", "cc-fast", "%1", "4"],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    saved = (ended / "cc-fast.txt").read_text()
    assert "resume=1" in saved
    assert "session=sid-1" in saved and "status=4" in saved
    assert (ended / "cc-fast.resume").read_text() == "resume=1\n"
    assert "write-brief" in log.read_text()


def test_hook_warns_when_the_checkout_is_missing(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-fast.live").write_text("session=sid-1\ncwd=/work/here\n", encoding="utf-8")
    hook = tmp_path / "hook.sh"
    text = (REPO / "scripts" / "claude_tmux_hook.sh").read_text().replace(
        "@REPO@", str(tmp_path / "gone"),
    )
    hook.write_text(text)
    hook.chmod(0o755)
    env = {**os.environ, "ORION_CC_ENDED_DIR": str(ended), "HOME": str(tmp_path)}
    proc = subprocess.run(
        ["bash", str(hook), "ended", "cc-fast", "%1", "0"],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "session brief helper missing" in proc.stderr
    assert "scripts/install_claude_tmux.sh" in proc.stderr
    assert "session=sid-1" in (ended / "cc-fast.txt").read_text()


def test_show_brief_prints_text_and_leave_or_resume(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    name = f"cc-brief-{uuid.uuid4().hex[:6]}"
    (ended / f"{name}.txt").write_text("status=4\n", encoding="utf-8")
    (ended / f"{name}.brief.txt").write_text("alpha line\nbeta line\n", encoding="utf-8")
    (ended / f"{name}.showing").write_text("", encoding="utf-8")
    left = _show_brief(tmp_path, ended, name, "\n")
    assert left.returncode == 0, left.stderr
    assert "Claude ended (exit 4)." in left.stdout
    assert "alpha line" in left.stdout and "beta line" in left.stdout
    assert "Enter=leave  r=resume" in left.stdout
    assert str(ended / f"{name}.brief.txt") in left.stdout
    assert not (ended / f"{name}.showing").exists()
    assert not (ended / f"{name}.resume").exists()
    assert not (ended / f"{name}.resume.tmp").exists()

    (ended / f"{name}.showing").write_text("", encoding="utf-8")
    resumed = _show_brief(tmp_path, ended, name, "R")
    assert resumed.returncode == 0, resumed.stderr
    assert (ended / f"{name}.resume").read_text() == "resume=1\n"
    assert not (ended / f"{name}.showing").exists()
    assert not (ended / f"{name}.resume.tmp").exists()
    assert "claude --resume" not in resumed.stdout

    (ended / f"{name}.resume").unlink()
    carriage = _show_brief(tmp_path, ended, name, "\r")
    assert carriage.returncode == 0, carriage.stderr
    assert not (ended / f"{name}.resume").exists()

    (ended / f"{name}.brief.txt").unlink()
    missing = _show_brief(tmp_path, ended, name, "\n")
    assert missing.returncode == 0, missing.stderr
    assert "No brief text." in missing.stdout
    assert "Enter=leave  r=resume" in missing.stdout


def test_show_brief_marks_a_truncated_brief(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    name = f"cc-brief-{uuid.uuid4().hex[:6]}"
    (ended / f"{name}.txt").write_text("status=4\n", encoding="utf-8")
    (ended / f"{name}.brief.txt").write_text("".join(f"line {i}\n" for i in range(1, 11)), encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tput = bin_dir / "tput"
    # 12 rows: cap is lines-5, so 7 lines of the 10-line brief.
    tput.write_text("#!/bin/sh\nprintf '12\\n'\n", encoding="utf-8")
    tput.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "ORION_CC_ENDED_DIR": str(ended),
        "HOME": str(tmp_path),
        "TERM": "dumb",
    }
    proc = subprocess.run(
        ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "show-brief", name],
        input="\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout
    assert "line 7" in text and "line 8" not in text
    marker = "(showing 7 of 10 lines)"
    assert marker in text
    assert text.index(marker) < text.index("Enter=leave  r=resume")
    assert str(ended / f"{name}.brief.txt") in text


def test_ended_respawns_show_brief_once(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-fast.live").write_text("session=sid-1\ncwd=/work/here\n", encoding="utf-8")
    _stub_python(tmp_path)
    log = _stub_tmux(tmp_path)
    hook = str(REPO / "scripts" / "claude_tmux_hook.sh")
    # respawn-pane fires pane-died again before it returns. Flags must already
    # be down, or this second ended rewrites status and respawns in a loop.
    (tmp_path / "bin" / "tmux").write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{log}"\n'
        'case " $* " in\n'
        '  *" respawn-pane "*)\n'
        f'    bash "{hook}" ended cc-fast %7 0\n'
        "    ;;\n"
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (tmp_path / "bin" / "tmux").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "ORION_CC_ENDED_DIR": str(ended),
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(
        ["bash", hook, "ended", "cc-fast", "%7", "4"],
        capture_output=True, text=True, env=env, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    recorded = log.read_text()
    assert "rename-window -t %7 cc-fast" in recorded
    assert recorded.index("rename-window") < recorded.index("respawn-pane")
    assert recorded.count("respawn-pane") == 1
    assert "respawn-pane -k -t %7 --" in recorded
    assert "show-brief cc-fast" in recorded
    # The death during respawn hit .briefed, cleared .showing, and left status.
    assert not (ended / "cc-fast.showing").exists()
    assert (ended / "cc-fast.briefed").is_file()
    assert (ended / "cc-fast.brief.txt").read_text() == "brief cc-fast\n"
    saved = (ended / "cc-fast.txt").read_text()
    assert "status=4" in saved
    assert "status=0" not in saved
    before = recorded
    # Later deaths are show-brief and kill-session. Their status
    # must not replace Claude's, and they must not respawn again.
    for later in ("0", "1"):
        again = subprocess.run(
            ["bash", hook, "ended", "cc-fast", "%7", later],
            capture_output=True, text=True, env=env, timeout=20,
        )
        assert again.returncode == 0, again.stderr
    assert log.read_text() == before
    assert (ended / "cc-fast.txt").read_text() == saved
    assert not (ended / "cc-fast.showing").exists()
    assert (ended / "cc-fast.briefed").is_file()


def test_ended_respawn_failure_leaves_no_brief_flags(tmp_path):
    ended = tmp_path / "ended"
    ended.mkdir()
    (ended / "cc-fast.live").write_text("session=sid-1\ncwd=/work/here\n", encoding="utf-8")
    (ended / "cc-fast.showing").write_text("", encoding="utf-8")
    _stub_python(tmp_path)
    log = tmp_path / "tmux.log"
    tmux = tmp_path / "bin" / "tmux"
    tmux.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{log}"\n'
        'case " $* " in\n'
        '  *" respawn-pane "*) exit 1 ;;\n'
        "esac\n"
        'case " $* " in\n'
        '  *display-message*) printf "1\\t0\\t/work/here\\tshow-brief cc-fast\\n" ;;\n'
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    tmux.chmod(0o755)
    short = Path(tempfile.mkdtemp(prefix="occf-"))
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock_dir = short / f"tmux-{os.getuid()}"
        sock_dir.mkdir(parents=True)
        sock.bind(str(sock_dir / "cc-fast"))
        env = {
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
            "ORION_CC_ENDED_DIR": str(ended),
            "HOME": str(tmp_path),
            "TMUX_TMPDIR": str(short),
        }
        proc = subprocess.run(
            ["bash", str(REPO / "scripts" / "claude_tmux_hook.sh"), "ended", "cc-fast", "%7", "4"],
            capture_output=True, text=True, env=env, timeout=20,
        )
        assert proc.returncode == 0, proc.stderr
        recorded = log.read_text()
        assert "rename-window -t %7 cc-fast" in recorded
        assert "respawn-pane" in recorded
        assert "status=4" in (ended / "cc-fast.txt").read_text()
        assert not (ended / "cc-fast.showing").exists()
        assert not (ended / "cc-fast.briefed").exists()
        listing = subprocess.run(
            ["bash", "-c", f'source "{REPO}/scripts/claude_tmux.bash"; __orion_cc_list'],
            capture_output=True, text=True, env=env, timeout=20,
        )
        assert listing.returncode == 0, listing.stderr
        assert "cc-fast\tended\t/work/here\tsid-1" in listing.stdout
        assert "cc-fast\tbrief\t" not in listing.stdout
    finally:
        sock.close()
        shutil.rmtree(short, ignore_errors=True)


def _installer_copy(tmp_path: Path, conf_text: str) -> Path:
    dest = tmp_path / "scripts"
    dest.mkdir()
    script = dest / "install_claude_tmux.sh"
    script.write_text((REPO / "scripts" / "install_claude_tmux.sh").read_text())
    script.chmod(0o755)
    (dest / "claude_tmux.conf").write_text(conf_text)
    return script


def _fake_tmux(bin_dir: Path, version_line: str) -> None:
    bin_dir.mkdir()
    tmux = bin_dir / "tmux"
    tmux.write_text(f"#!/bin/sh\nprintf '%s\\n' '{version_line}'\n", encoding="utf-8")
    tmux.chmod(0o755)
    python3 = bin_dir / "python3"
    python3.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python3.chmod(0o755)


def _refuse_install(tmp_path: Path, conf_text: str, version_line: str) -> tuple[str, subprocess.CompletedProcess[str]]:
    rc = tmp_path / ".bashrc"
    original = "export KEEP=1\n# >>> orion claude-tmux >>>\nkeep-me\n# <<< orion claude-tmux <<<\n"
    rc.write_text(original)
    script = _installer_copy(tmp_path, conf_text)
    bin_dir = tmp_path / "bin"
    _fake_tmux(bin_dir, version_line)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "BASHRC": str(rc),
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
    }
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=20)
    assert rc.read_text() == original
    assert not (tmp_path / "cfg" / "orion" / "claude-tmux.conf").exists()
    assert not (tmp_path / "cfg" / "orion" / "claude-tmux-hook.sh").exists()
    return original, proc


def test_installer_refuses_source_conf_without_window_name(tmp_path):
    _, proc = _refuse_install(tmp_path, "set -g remain-on-exit on\n", "tmux 3.4")
    assert proc.returncode != 0, proc.stdout
    assert "#{window_name}" in proc.stderr
    assert "source conf" in proc.stderr


def test_installer_refuses_tmux_older_than_3_4(tmp_path):
    conf = (REPO / "scripts" / "claude_tmux.conf").read_text()
    _, proc = _refuse_install(tmp_path, conf, "tmux 3.3a")
    assert proc.returncode != 0, proc.stdout
    assert "3.4" in proc.stderr
    assert "3.3a" in proc.stderr


def test_installer_accepts_tmux_3_4(tmp_path):
    dest = tmp_path / "scripts"
    dest.mkdir()
    for name in ("install_claude_tmux.sh", "claude_tmux.conf", "claude_tmux_hook.sh", "claude_tmux.bash"):
        text = (REPO / "scripts" / name).read_text()
        (dest / name).write_text(text)
    script = dest / "install_claude_tmux.sh"
    script.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tmux = bin_dir / "tmux"
    tmux.write_text("#!/bin/sh\nprintf '%s\\n' 'tmux 3.4'\n", encoding="utf-8")
    tmux.chmod(0o755)
    rc = tmp_path / ".bashrc"
    rc.write_text("export KEEP=1\n")
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "BASHRC": str(rc),
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
    }
    proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    written = (tmp_path / "cfg" / "orion" / "claude-tmux.conf").read_text()
    assert "#{window_name}" in written
    assert "export KEEP=1" in rc.read_text()
    assert "# >>> orion claude-tmux >>>" in rc.read_text()


def _decoy_checkout(tmp_path: Path) -> Path:
    """A folder like an older worktree: it has its own orion/ package without the helper's code."""
    old = tmp_path / "old-worktree"
    pkg = old / "orion" / "dev_universe"
    pkg.mkdir(parents=True)
    for init in (old / "orion" / "__init__.py", pkg / "__init__.py"):
        init.write_text("", encoding="utf-8")
    (pkg / "session_brief.py").write_text("print('DECOY')\n", encoding="utf-8")
    return old


def test_helpers_use_the_installed_checkout_not_the_current_folders_orion(tmp_path):
    old = _decoy_checkout(tmp_path)
    ended, state = tmp_path / "ended", tmp_path / "state"
    ended.mkdir()
    log = EventLog(state)
    log.append("spawned", actor="session:a", authority_class="coordinate", spawn_id="sp", tmux="cc-gone-x", folder="/w")
    log.append("handoff", actor="session:a", authority_class="coordinate", spawn_id="sp", from_session="a")
    (ended / "cc-old.live").write_text("session=a\ncwd=/w\n", encoding="utf-8")
    _stub_tmux(tmp_path)
    (tmp_path / "bin" / "tmux").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "ORION_CC_ENDED_DIR": str(ended),
           "ORION_DEV_UNIVERSE_STATE": str(state), "HOME": str(tmp_path)}
    hook = str(REPO / "scripts" / "claude_tmux_hook.sh")
    want = "next session: cc-gone-x (closed; its session id was not logged)"
    subprocess.run(["bash", hook, "ended", "cc-old", "%1", "0"], cwd=old, env=env, check=True, timeout=20)
    assert (ended / "cc-old.brief.txt").read_text().startswith(want)
    got = subprocess.run(["bash", hook, "next", "cc-old"], cwd=old, env=env, capture_output=True, text=True, timeout=20)
    assert got.stdout == want + "\n"
    fn = REPO / "scripts" / "claude_tmux.bash"
    row = subprocess.run(
        ["bash", "-c", f'source "{fn}"; __orion_cc_print_choice 1 cc-old ended /w a'],
        cwd=old, env=env, capture_output=True, text=True, timeout=20,
    )
    assert "cc-old" in row.stdout and "DECOY" not in row.stdout
