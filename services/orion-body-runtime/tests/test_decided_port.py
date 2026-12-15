import pytest

from app import cli


def test_require_decided_port_ok():
    cli.require_decided_port("/dev/ttyUSB0")


def test_require_decided_port_refuses_other():
    with pytest.raises(SystemExit, match="refusing port"):
        cli.require_decided_port("/dev/ttyUSB1")


def test_listen_refuses_via_system_exit():
    with pytest.raises(SystemExit, match="refusing port"):
        cli.main(["--port", "/dev/ttyACM0", "listen", "--seconds", "0.1"])


def test_nudge_refuses_non_decided_port(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_BODY_DRIVE_LOG", str(tmp_path / "drive.jsonl"))
    with pytest.raises(SystemExit, match="refusing port"):
        cli.main(
            [
                "--port",
                "/dev/ttyUSB9",
                "nudge",
                "--i-am-present",
                "--left",
                "1",
                "--right",
                "1",
            ]
        )
    assert not (tmp_path / "drive.jsonl").exists()
