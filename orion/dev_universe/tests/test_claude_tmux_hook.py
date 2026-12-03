"""scripts/claude_tmux_hook.sh + the remain-on-exit settings in claude_tmux.conf, in real tmux:
an ended Claude session keeps its pane, its session id is saved, and claude-reopen lists it."""

from __future__ import annotations

import os
import shutil
import subprocess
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
        assert not (ended / f"{name}.live").exists()
        dead = subprocess.run(["tmux", "-L", name, "display-message", "-p", "#{pane_dead}"],
                              capture_output=True, text=True).stdout.strip()
        assert dead == "1", "the ended session must stay, not vanish"
        listing = subprocess.run(["bash", "-c", f'source "{REPO}/scripts/claude_tmux.bash"; __orion_cc_list'],
                                 capture_output=True, text=True, env=env).stdout
        assert f"{name}\tended\t/work/here\tsid-123" in listing
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
        listing = subprocess.run(["bash", "-c", f'source "{REPO}/scripts/claude_tmux.bash"; __orion_cc_list'],
                                 capture_output=True, text=True, env=env).stdout
        assert f"{name}\tclosed\t/work/here\tsid-123" in listing, "a closed session stays resumable"
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)


def test_enter_closes_only_an_ended_pane():
    conf_text = (REPO / "scripts" / "claude_tmux.conf").read_text()
    assert "bind-key -n Enter if-shell -F '#{pane_dead}' 'kill-session' 'send-keys Enter'" in conf_text
    assert "set -g remain-on-exit on" in conf_text
