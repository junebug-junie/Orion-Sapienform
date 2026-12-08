"""Serial transport for the runtime (real port). Tests use a sim transport
that runs the real firmware core (firmware/orion-body-uno/tests/obp_sim.cpp)."""

from __future__ import annotations

import os
import select
import termios
from typing import Protocol


class Transport(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    def write(self, data: bytes) -> None: ...
    def read_lines(self, timeout_s: float) -> list[str]: ...


class SerialTransport:
    def __init__(self, path: str, baud: int) -> None:
        self.path = path
        self.baud = baud
        self.fd: int | None = None
        self._buf = b""

    def open(self) -> None:
        from app.cli import open_port, require_decided_port

        require_decided_port(self.path)
        try:
            self.fd = open_port(self.path, self.baud)
        except SystemExit as exc:  # open_port raises SystemExit with a message
            raise OSError(str(exc)) from exc
        except termios.error as exc:  # not an OSError subclass; device vanished mid-open
            raise OSError(f"serial setup failed: {exc}") from exc
        try:
            termios.tcflush(self.fd, termios.TCIOFLUSH)
        except termios.error as exc:
            self.close()
            raise OSError(f"serial flush failed: {exc}") from exc
        self._buf = b""

    def close(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            finally:
                self.fd = None

    def write(self, data: bytes) -> None:
        if self.fd is None:
            raise OSError("serial closed")
        os.write(self.fd, data)

    def read_lines(self, timeout_s: float) -> list[str]:
        if self.fd is None:
            raise OSError("serial closed")
        ready, _, _ = select.select([self.fd], [], [], timeout_s)
        if not ready:
            return []
        chunk = os.read(self.fd, 4096)
        if not chunk:
            # select said readable but nothing came: the device went away.
            raise OSError("serial EOF (device unplugged?)")
        self._buf += chunk
        lines = []
        while b"\n" in self._buf:
            raw, self._buf = self._buf.split(b"\n", 1)
            text = raw.decode("utf-8", errors="replace").strip()
            if text:
                lines.append(text)
        if len(self._buf) > 4096:
            self._buf = b""
        return lines
