"""scripts/claude_tmux_hook.sh + the remain-on-exit settings in claude_tmux.conf, in real tmux:
an ended Claude session keeps its pane, its session id is saved, and claude-reopen lists it."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")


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


def test_ended_session_keeps_its_pane_and_saves_its_session_id(tmp_path):
    ended, sessions = tmp_path / "ended", tmp_path / "sessions"
    sessions.mkdir()
    name = f"cc-hook-{uuid.uuid4().hex[:6]}"
    # Stands in for Claude: writes its own ~/.claude/sessions/<pid>.json, runs a moment, exits 3.
    prog = (f'printf \'{{"pid":%s,"sessionId":"sid-123","cwd":"/work/here"}}\' $$ > {sessions}/$$.json; '
            f'sleep 6; rm -f {sessions}/$$.json; exit 3')
    env = {**os.environ, "ORION_CC_ENDED_DIR": str(ended), "CLAUDE_SESSIONS_DIR": str(sessions)}
    env.pop("TMUX", None)
    subprocess.run(["tmux", "-L", name, "-f", str(_conf(tmp_path)), "new-session", "-d", "-s", name, "--", "sh", "-c", prog],
                   check=True, env=env)
    try:
        assert _wait(lambda: (ended / f"{name}.live").exists()), "track never saved the running session id"
        assert _wait(lambda: (ended / f"{name}.txt").exists(), timeout=12), "pane-died hook never ran"
        saved = (ended / f"{name}.txt").read_text()
        assert "status=3" in saved and "session=sid-123" in saved and "cwd=/work/here" in saved
        assert _wait(lambda: not (ended / f"{name}.live").exists()), "track file was not cleared"
        # Respawn is expected to succeed. Wait until the live pane is `brief`.
        assert _wait(lambda: subprocess.run(
            ["tmux", "-L", name, "has-session", "-t", name], capture_output=True,
        ).returncode == 0), "the ended session must stay, not vanish"

        def listed() -> str:
            return subprocess.run(
                ["bash", "-c", f'source "{REPO}/scripts/claude_tmux.bash"; __orion_cc_list'],
                capture_output=True, text=True, env=env,
            ).stdout

        brief = f"{name}\tbrief\t/work/here\tsid-123"
        assert _wait(lambda: brief in listed(), timeout=12), listed()
        listing = listed()
        assert brief in listing
        assert f"{name}\tended\t" not in listing
        assert f"{name}\twaiting\t" not in listing
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
        listing = subprocess.run(["bash", "-c", f'source "{REPO}/scripts/claude_tmux.bash"; __orion_cc_list'],
                                 capture_output=True, text=True, env=env).stdout
        assert f"{name}\tclosed\t/work/here\tsid-123" in listing, "a closed session stays resumable"
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)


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


def test_dead_pane_brief_path_uses_window_name(tmp_path):
    """#{session_name} is blank in remain-on-exit-format; the wrap names the window instead."""
    name = f"cc-briefpath-{uuid.uuid4().hex[:6]}"
    conf = tmp_path / "tmux.conf"
    conf.write_text(
        'set -g remain-on-exit on\n'
        'set -g remain-on-exit-format '
        '"Brief: ~/.orion/dev-universe/ended/#{window_name}.brief.txt"\n',
        encoding="utf-8",
    )
    env = {**os.environ}
    env.pop("TMUX", None)
    subprocess.run(
        ["tmux", "-L", name, "-f", str(conf), "new-session", "-d", "-s", name, "-n", name, "--", "sh", "-c", "exit 0"],
        check=True, env=env,
    )
    try:
        for _ in range(20):
            dead = subprocess.run(
                ["tmux", "-L", name, "display-message", "-p", "#{pane_dead}"],
                capture_output=True, text=True, env=env,
            ).stdout.strip()
            if dead == "1":
                break
            time.sleep(0.05)
        text = subprocess.run(
            ["tmux", "-L", name, "capture-pane", "-p"],
            check=True, capture_output=True, text=True, env=env,
        ).stdout
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
    assert f"ended/{name}.brief.txt" in text
    assert "ended/.brief.txt" not in text


def test_root_keys_bind_enter_and_r(tmp_path):
    name = f"cc-keys-{uuid.uuid4().hex[:6]}"
    env = {**os.environ}
    env.pop("TMUX", None)
    subprocess.run(
        ["tmux", "-L", name, "-f", str(_conf(tmp_path)), "new-session", "-d", "-s", name, "--", "sleep", "30"],
        check=True, env=env,
    )
    try:
        keys = subprocess.run(
            ["tmux", "-L", name, "list-keys", "-T", "root"],
            check=True, capture_output=True, text=True,
        ).stdout
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
    assert "Enter" in keys and "kill-session" in keys
    resume_lines = [line for line in keys.splitlines() if "resume" in line]
    assert resume_lines and all("kill-session" in line and "{" in line for line in resume_lines)
    enter_lines = [line for line in keys.splitlines() if "Enter" in line]
    assert enter_lines and all("resume" not in line for line in enter_lines)
    assert any("kill-session" in line for line in enter_lines)


def _stub_python(tmp_path: Path) -> Path:
    log = tmp_path / "py.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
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


def test_ended_pane_shows_brief_text(tmp_path):
    """A pane that exits immediately is respawned onto the brief, not only a path."""
    ended = tmp_path / "ended"
    ended.mkdir()
    name = f"cc-show-{uuid.uuid4().hex[:6]}"
    _stub_python(tmp_path)
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "ORION_CC_ENDED_DIR": str(ended),
        "HOME": str(tmp_path),
        "TERM": "xterm",
    }
    env.pop("TMUX", None)
    subprocess.run(
        [
            "tmux", "-L", name, "-f", str(_conf(tmp_path)),
            "new-session", "-d", "-s", name, "-n", name, "--", "sh", "-c", "exit 0",
        ],
        check=True, env=env,
    )
    try:
        def shown() -> bool:
            text = subprocess.run(
                ["tmux", "-L", name, "capture-pane", "-p"],
                capture_output=True, text=True, env=env,
            ).stdout
            # The remain-on-exit line also contains "Enter=leave". Wait for the
            # brief body, which only show-brief prints.
            return f"brief {name}" in text

        assert _wait(shown, timeout=12), "brief never appeared on the pane"
        text = subprocess.run(
            ["tmux", "-L", name, "capture-pane", "-p"],
            check=True, capture_output=True, text=True, env=env,
        ).stdout
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
    assert f"brief {name}" in text
    assert "Enter=leave" in text
    assert "ended/.brief.txt" not in text
    assert (ended / f"{name}.brief.txt").read_text() == f"brief {name}\n"
