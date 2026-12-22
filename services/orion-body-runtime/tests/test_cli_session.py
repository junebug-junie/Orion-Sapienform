"""attended_session.sh / "app.cli session": arm, end and label an Orion session (Phase 6 spec 6.1, 6.4)."""

from __future__ import annotations

import json
import os
import socket
import threading
from pathlib import Path

import pytest

from app import cli

SERVICE = Path(__file__).resolve().parents[1]


class FakeDaemon:
    """Answers control-socket requests from a script: one reply per connection."""

    def __init__(self, path: str, replies: list[dict]) -> None:
        self.requests: list[dict] = []
        self.replies = list(replies)
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(path)
        self.srv.listen(4)
        self.th = threading.Thread(target=self._serve, daemon=True)
        self.th.start()

    def _serve(self) -> None:
        while self.replies:
            c, _ = self.srv.accept()
            self.requests.append(json.loads(c.makefile().readline()))
            c.sendall((json.dumps(self.replies.pop(0)) + "\n").encode())
            c.close()

    def close(self) -> None:
        self.th.join(2)
        self.srv.close()


@pytest.fixture
def sock(tmp_path, monkeypatch):
    path = str(tmp_path / "c.sock")
    monkeypatch.setenv("ORION_BODY_CONTROL_SOCKET", path)
    monkeypatch.setenv("ORION_BODY_OPERATOR", "juniper")
    return path


def _state(status: str, ended_reason=None) -> dict:
    return {"status": "ok", "state": {"orion_session": {"lease_id": "session:juniper:abc", "status": status,
                                                         "ended_reason": ended_reason, "moves_max": 10,
                                                         "expires_at": "2026-12-09T20:00:00Z"}}}


def test_arm_refuses_without_i_am_present_and_sends_nothing(sock, capsys):
    assert cli.main(["session", "--minutes", "15", "--moves", "10"]) == 2
    assert "i-am-present" in capsys.readouterr().err
    assert not os.path.exists(sock), "nothing listened and nothing was sent"


def test_arm_sends_the_op_then_waits_for_the_rc_proof(sock, capsys):
    d = FakeDaemon(sock, [{"status": "ok", "lease_id": "session:juniper:abc", "rc_proof_window_s": 60.0},
                          _state("pending_rc_proof"), _state("live")])
    code = cli.main(["session", "--i-am-present", "--minutes", "12", "--moves", "7", "--poll-s", "0.01"])
    d.close()
    assert code == 0
    assert d.requests[0] == {"op": "arm", "who": "juniper", "i_am_present": True, "minutes": 12, "moves": 7}
    assert [r["op"] for r in d.requests[1:]] == ["status", "status"]
    err = capsys.readouterr().err
    assert "Move the RC sticks once" in err and "session live" in err


def test_arm_defaults_are_15_minutes_and_10_moves(sock):
    d = FakeDaemon(sock, [{"status": "ok", "lease_id": "session:juniper:abc"}])
    assert cli.main(["session", "--i-am-present", "--no-wait"]) == 0
    d.close()
    assert (d.requests[0]["minutes"], d.requests[0]["moves"]) == (15, 10) and len(d.requests) == 1


def test_arm_exits_1_when_the_proof_never_came(sock, capsys):
    d = FakeDaemon(sock, [{"status": "ok", "lease_id": "session:juniper:abc", "rc_proof_window_s": 60.0},
                          _state("ended", "rc_proof_missing")])
    assert cli.main(["session", "--i-am-present", "--poll-s", "0.01"]) == 1
    d.close()
    assert "session ended: rc_proof_missing" in capsys.readouterr().err


def test_arm_refused_by_the_daemon_exits_1(sock, capsys):
    d = FakeDaemon(sock, [{"status": "rejected", "reason": "orion_command_disabled"}])
    assert cli.main(["session", "--i-am-present"]) == 1
    d.close()
    assert "orion_command_disabled" in capsys.readouterr().out and len(d.requests) == 1


def test_end_and_label_ops(sock):
    d = FakeDaemon(sock, [{"status": "ok"}, {"status": "ok"}, {"status": "rejected", "reason": "no_session"}])
    assert cli.main(["session", "--end"]) == 0
    assert cli.main(["session", "--label", "confounder:lamp"]) == 0
    assert cli.main(["session", "--end"]) == 1
    d.close()
    assert d.requests == [{"op": "end", "who": "juniper"},
                          {"op": "label", "label": "confounder:lamp", "who": "juniper"},
                          {"op": "end", "who": "juniper"}]


def test_bad_label_and_mixed_flags_are_refused_before_the_socket(sock, capsys):
    assert cli.main(["session", "--label", "fast"]) == 2
    assert cli.main(["session", "--end", "--label", "moved"]) == 2
    assert not os.path.exists(sock)
    assert "moved, not_moved, wheels_up" in capsys.readouterr().err


def test_daemon_down_exits_3(sock):
    assert cli.main(["session", "--end"]) == 3


def test_attended_session_script_runs_the_session_command_in_the_daemon_container():
    script = SERVICE / "attended_session.sh"
    nudge = SERVICE / "attended_nudge.sh"
    assert os.access(script, os.X_OK), "attended_session.sh must be executable, like attended_nudge.sh"
    text = script.read_text()
    assert "orion-orion-body-runtime python -m app.cli session" in text and '"$@"' in text
    assert "orion-orion-body-runtime python -m app.cli nudge" in nudge.read_text(), "same container, same pattern"
    for flag in ("--i-am-present", "--end", "--label"):
        assert flag in text
