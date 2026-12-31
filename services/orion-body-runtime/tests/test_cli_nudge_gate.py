import json
import socket
import threading

from app import cli


def test_nudge_refuses_without_i_am_present(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_BODY_DRIVE_LOG", str(tmp_path / "drive.jsonl"))
    code = cli.main(["nudge", "--left", "10", "--right", "10", "--ttl-ms", "200"])
    assert code == 2
    err = capsys.readouterr().err
    assert "i-am-present" in err
    assert not (tmp_path / "drive.jsonl").exists()


def test_nudge_sends_to_daemon_and_logs(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "drive.jsonl"
    sock_path = str(tmp_path / "c.sock")
    monkeypatch.setenv("ORION_BODY_DRIVE_LOG", str(log_path))
    monkeypatch.setenv("ORION_BODY_CONTROL_SOCKET", sock_path)
    monkeypatch.setenv("USER", "tester")
    got = {}
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(1)

    def serve():
        c, _ = srv.accept()
        got["req"] = json.loads(c.makefile().readline())
        c.sendall(b'{"status": "completed", "reason": "ok"}\n')
        c.close()

    th = threading.Thread(target=serve)
    th.start()
    code = cli.main(["nudge", "--left", "11", "--right", "12", "--ttl-ms", "200",
                     "--i-am-present", "--correlation-id", "corr-1"])
    th.join(2)
    srv.close()
    assert code == 0
    assert got["req"]["op"] == "nudge" and got["req"]["i_am_present"] is True
    assert got["req"]["left"] == 11 and got["req"]["who"] == "tester"
    row = json.loads(log_path.read_text().strip())
    assert row["correlation_id"] == "corr-1" and row["action_id"] == got["req"]["action_id"]
    assert row["verdict"] == "completed"


def test_nudge_daemon_down_exit_3(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_BODY_DRIVE_LOG", str(tmp_path / "drive.jsonl"))
    monkeypatch.setenv("ORION_BODY_CONTROL_SOCKET", str(tmp_path / "missing.sock"))
    assert cli.main(["nudge", "--i-am-present"]) == 3
    row = json.loads((tmp_path / "drive.jsonl").read_text().strip())
    assert row["verdict"] == "daemon_unreachable"
