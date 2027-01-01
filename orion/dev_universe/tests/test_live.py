"""live.py: claude agents --json joined to cc-* tmux panes."""

from __future__ import annotations

import json
import subprocess
import time

from orion.dev_universe import live


def _runner(agents, panes_by_socket, broken=()):
    def run(cmd):
        if cmd[:2] == ["claude", "agents"]:
            return json.dumps(agents)
        if cmd[0] == "tmux" and cmd[3] == "list-panes":
            if cmd[2] in broken:
                raise RuntimeError("no server running")
            return panes_by_socket.get(cmd[2], "")
        if cmd[0] == "tmux" and cmd[3] == "has-session":
            if cmd[2] in panes_by_socket:
                return ""
            raise RuntimeError("no server")
        raise AssertionError(cmd)
    return run


def test_interactive_in_tmux_is_openable_others_say_why(tmp_path):
    for name in ("cc-sky-0001", "cc-dead-0002", "not-ours"):
        (tmp_path / name).touch()
    agents = [
        {"pid": 11, "kind": "interactive", "sessionId": "s-tmux", "name": "orion-a", "status": "busy", "cwd": "/x"},
        {"pid": 12, "kind": "interactive", "sessionId": "s-ssh", "name": "orion-b", "status": "idle"},
        {"id": "bg1", "kind": "background", "sessionId": "s-bg", "state": "blocked"},
        {"kind": "interactive"},  # no session id: skipped
    ]
    run = _runner(agents, {"cc-sky-0001": "11\t1\n"}, broken={"cc-dead-0002"})
    out = live.live_sessions(run, socket_dir=tmp_path)
    by = {s["session_id"]: s for s in out["sessions"]}
    assert out["status"] == "ok" and set(by) == {"s-tmux", "s-ssh", "s-bg"}
    assert by["s-tmux"]["open"] == {"tmux": "cc-sky-0001", "attached": 1} and by["s-tmux"]["status"] == "busy"
    assert by["s-ssh"]["open"] is None and "outside tmux" in by["s-ssh"]["why_not"]
    assert by["s-bg"]["open"] is None and by["s-bg"]["status"] == "blocked"


def test_a_server_that_did_not_answer_changes_why_a_session_cannot_be_opened(tmp_path):
    (tmp_path / "cc-hung-0003").touch()
    base = _runner([{"pid": 12, "kind": "interactive", "sessionId": "s"}], {})

    def run(cmd):
        if "cc-hung-0003" in cmd:
            raise subprocess.TimeoutExpired(cmd, 15)
        return base(cmd)

    out = live.live_sessions(run, socket_dir=tmp_path)
    assert out["not_answering"] == {"cc-hung-0003": "timed out"}
    why = out["sessions"][0]["why_not"]
    assert "1 tmux servers did not answer" in why and "outside tmux" not in why


def test_unavailable_live_list_is_reported_not_empty_success(tmp_path):
    def run(cmd):
        raise RuntimeError("claude: command not found")
    out = live.live_sessions(run, socket_dir=tmp_path)
    assert out["status"] == "unavailable" and "not found" in out["error"] and out["sessions"] == []


def test_tmux_resumed_reads_many_sockets_without_waiting_on_each_one(tmp_path):
    # athena had 1899 cc-* sockets on 2026-12-31. A serial scan took 7.6 s, and
    # /sessions.json then missed Hub's 8 s wait. Each fake read here sleeps 0.1 s.
    names = [f"cc-scan-{i:04d}" for i in range(32)]
    for name in names:
        (tmp_path / name).touch()
    resume_id = "11111111-2222-3333-4444-555555555555"

    def run(cmd):
        time.sleep(0.1)
        if cmd[2] == "cc-scan-0007":
            return f"0\t1\tclaude --resume {resume_id}\n"
        return "0\t0\tclaude\n"

    started = time.monotonic()
    got = live.tmux_resumed(run=run, socket_dir=tmp_path)
    elapsed = time.monotonic() - started
    assert got == {resume_id: {"tmux": "cc-scan-0007", "attached": 1, "dead": False}}
    assert elapsed < 1.5, elapsed


def test_tmux_exists_refuses_names_outside_the_cc_namespace():
    calls = []

    def run(cmd):
        calls.append(cmd)
        return ""
    assert live.tmux_exists("cc-ok-1", run) is True
    assert live.tmux_exists("main", run) is False
    assert live.tmux_exists("cc-x; rm -rf /", run) is False
    assert calls == [["tmux", "-L", "cc-ok-1", "has-session"]]
