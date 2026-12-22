"""scripts/claude_tmux_hook.sh + the remain-on-exit settings in claude_tmux.conf, in real tmux:
an ended Claude session keeps its pane, its session id is saved, and claude-reopen lists it.

Tests that only stub tmux or python live in test_claude_tmux_hook_stubs.py and run
when tmux is not installed.
"""

from __future__ import annotations

import os
import pty
import select
import shutil
import subprocess
import time
import uuid

import pytest

from orion.dev_universe.control.log import EventLog
from orion.dev_universe.tests._claude_tmux_hook_testlib import REPO, _conf, _stub_python, _wait

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")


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


@pytest.mark.parametrize("key, printed", [(b"\r", True), (b"r", False)])
def test_leaving_prints_the_next_session_in_the_terminal_underneath(tmp_path, key, printed):
    """A plain "tmux attach" client, on a real pty: after Enter the brief is gone, and the
    session this one handed off to is still on screen. r resumes, so it prints nothing."""
    ended = tmp_path / "ended"
    ended.mkdir()
    name, nxt = f"cc-leave-{uuid.uuid4().hex[:6]}", f"cc-next-{uuid.uuid4().hex[:6]}"
    log = EventLog(tmp_path / "state")
    log.append("spawned", actor="session:sid-a", authority_class="coordinate", spawn_id="sp-1", tmux=nxt, folder="/w")
    log.append("handoff", actor="session:sid-a", authority_class="coordinate", spawn_id="sp-1", from_session="sid-a")
    (ended / f"{name}.txt").write_text("session=sid-a\ncwd=/w\nstatus=0\n")
    (ended / f"{name}.brief.txt").write_text("the brief body\n")
    env = {**os.environ, "ORION_CC_ENDED_DIR": str(ended), "ORION_DEV_UNIVERSE_STATE": str(tmp_path / "state"),
           "TERM": "xterm"}
    env.pop("TMUX", None)
    hook = str(REPO / "scripts" / "claude_tmux_hook.sh")
    client = None
    master, slave = pty.openpty()
    try:
        subprocess.run(["tmux", "-L", nxt, "-f", "/dev/null", "new-session", "-d", "-s", nxt, "--", "sleep", "60"],
                       check=True, env=env)
        subprocess.run(["tmux", "-L", name, "-f", str(_conf(tmp_path)), "new-session", "-d", "-s", name, "-n", name,
                        "--", hook, "show-brief", name], check=True, env=env)
        client = subprocess.Popen(["tmux", "-L", name, "attach"], stdin=slave, stdout=slave, stderr=slave, env=env,
                                  start_new_session=True)
        os.close(slave)
        out = b""

        def read_until(pred, timeout=10.0) -> bool:
            nonlocal out
            end = time.monotonic() + timeout
            while time.monotonic() < end and not pred():
                if select.select([master], [], [], 0.1)[0]:
                    try:
                        out += os.read(master, 65536)
                    except OSError:  # the terminal closed: the client has left
                        break
            return pred()

        assert read_until(lambda: b"the brief body" in out), out
        out = b""
        os.write(master, key)
        read_until(lambda: False)
        client.wait(timeout=10)
        assert (f"next session: {nxt} (running)".encode() in out) is printed, out
        assert (f"tmux -L {nxt} attach".encode() in out) is printed, out
        assert (ended / f"{name}.resume").exists() is not printed
        assert subprocess.run(["tmux", "-L", name, "has-session"], capture_output=True).returncode != 0
    finally:
        for n in (name, nxt):
            subprocess.run(["tmux", "-L", n, "kill-server"], capture_output=True)
        if client is not None and client.poll() is None:
            client.kill()
        os.close(master)
