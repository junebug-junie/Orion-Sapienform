import json

import pytest

from app import cli


def test_nudge_refuses_without_i_am_present(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_BODY_DRIVE_LOG", str(tmp_path / "drive.jsonl"))
    code = cli.main(["nudge", "--left", "10", "--right", "10", "--ttl-ms", "200"])
    assert code == 2
    err = capsys.readouterr().err
    assert "i-am-present" in err
    assert not (tmp_path / "drive.jsonl").exists()


def test_nudge_writes_drive_log_when_present(tmp_path, monkeypatch):
    log_path = tmp_path / "drive.jsonl"
    monkeypatch.setenv("ORION_BODY_DRIVE_LOG", str(log_path))
    monkeypatch.setenv("USER", "tester")

    def fake_open_port(path: str, baud: int) -> int:
        raise RuntimeError("stop before serial")

    monkeypatch.setattr(cli, "open_port", fake_open_port)
    with pytest.raises(RuntimeError, match="stop before serial"):
        cli.main(
            [
                "nudge",
                "--left",
                "11",
                "--right",
                "12",
                "--ttl-ms",
                "200",
                "--i-am-present",
                "--correlation-id",
                "corr-1",
            ]
        )
    row = json.loads(log_path.read_text().strip())
    assert row["kind"] == "body_drive_nudge"
    assert row["who"] == "tester"
    assert row["left"] == 11
    assert row["right"] == 12
    assert row["ttl_ms"] == 200
    assert row["correlation_id"] == "corr-1"
    assert row["i_am_present"] is True
