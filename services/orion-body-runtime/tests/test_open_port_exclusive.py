import errno
import os

import pytest

from app import cli


def test_open_port_takes_exclusive_lock(monkeypatch):
    calls: list[tuple[int, int]] = []

    def fake_open(path: str, flags: int) -> int:
        assert path == "/dev/null"
        return 77

    def fake_ioctl(fd: int, op: int, *args):
        calls.append((fd, op))
        return 0

    def fake_tcgetattr(fd: int):
        # iflag, oflag, cflag, lflag, ispeed, ospeed, cc
        return [0, 0, 0, 0, 0, 0, [0] * 32]

    def fake_tcsetattr(fd: int, when: int, attrs):
        return None

    monkeypatch.setattr(cli.os, "open", fake_open)
    monkeypatch.setattr(cli.fcntl, "ioctl", fake_ioctl)
    monkeypatch.setattr(cli.termios, "tcgetattr", fake_tcgetattr)
    monkeypatch.setattr(cli.termios, "tcsetattr", fake_tcsetattr)

    fd = cli.open_port("/dev/null", 115200)
    assert fd == 77
    assert calls == [(77, cli.termios.TIOCEXCL)]


def test_open_port_busy_exits(monkeypatch):
    closed: list[int] = []

    def fake_open(path: str, flags: int) -> int:
        return 88

    def fake_ioctl(fd: int, op: int, *args):
        raise OSError(errno.EBUSY, "Device or resource busy")

    def fake_close(fd: int) -> None:
        closed.append(fd)

    monkeypatch.setattr(cli.os, "open", fake_open)
    monkeypatch.setattr(cli.os, "close", fake_close)
    monkeypatch.setattr(cli.fcntl, "ioctl", fake_ioctl)

    with pytest.raises(SystemExit, match="serial busy"):
        cli.open_port("/dev/ttyUSB0", 115200)
    assert closed == [88]
