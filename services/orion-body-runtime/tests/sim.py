"""Test transport that runs the REAL firmware core (orion_body_proto.h).

firmware/orion-body-uno/tests/obp_sim.cpp is compiled once per session with
g++. Every runtime test therefore talks to the same C++ rules the Uno runs:
session check, seq replay refusal, range refusal, TTL expiry, RC priority,
E_STOP rotation. A missing compiler fails the tests (no silent skip).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SIM_SRC = REPO / "firmware" / "orion-body-uno" / "tests" / "obp_sim.cpp"


def build_sim(out_dir: Path) -> Path:
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ is required to build the firmware sim (no skip: these are safety proofs)")
    exe = out_dir / "obp_sim"
    subprocess.run([gxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(SIM_SRC)], check=True)
    return exe


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def mono(self) -> float:
        return self.t

    def wall(self) -> float:
        return 1_800_000_000.0 + self.t

    def advance(self, s: float) -> None:
        self.t += s


class SimTransport:
    """Looks like a serial port. Each read runs one firmware control step."""

    def __init__(self, exe: Path, clock: Clock, *, fitted: bool = False) -> None:
        self.exe = exe
        self.clock = clock
        self.fitted = fitted
        self.proc: subprocess.Popen | None = None
        self.plugged = True
        self.boots = 0
        self.sensing = False
        self.raw_written: list[str] = []
        self.rc = "lost"
        self.estop = False

    # --- Transport protocol -------------------------------------------
    def open(self) -> None:
        if not self.plugged:
            raise OSError("serial missing: /dev/ttyUSB0 (sim unplugged)")
        if self.proc is None:
            self.proc = subprocess.Popen(
                [str(self.exe)] + (["fitted"] if self.fitted else []),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            )
            self._send_raw(f"#rc {self.rc}")
            if self.estop:
                self._send_raw("#estop 1")
        else:
            # Opening the port resets the Uno (DTR): new session, boot line.
            self.boots += 1
            self._send_raw(f"#reboot {0x52000000 + self.boots:08x}")
            self._send_raw(f"#rc {self.rc}")

    def close(self) -> None:
        pass  # the Uno keeps running while the port is closed

    def write(self, data: bytes) -> None:
        if not self.plugged:
            raise OSError("write: device gone")
        for line in data.decode().splitlines():
            self.raw_written.append(line)
            self._send_raw(f"@{self._ms()}")
            self._send_raw(line)

    def read_lines(self, timeout_s: float) -> list[str]:
        if not self.plugged:
            raise OSError("serial EOF (device unplugged?)")
        self._send_raw(f"@{self._ms()}")
        self._send_raw("#tick")
        out = []
        while True:
            line = self.proc.stdout.readline().strip()
            if not line:
                continue
            out.append(line)
            # The car prints telemetry first, then its sensor line.
            if line.startswith("s " if self.sensing else "t "):
                return out

    # --- test hooks ----------------------------------------------------
    def set_rc(self, steer: int | None, throttle: int = 0) -> None:
        self.rc = "lost" if steer is None else f"{steer} {throttle}"
        if self.proc:
            self._send_raw(f"#rc {self.rc}")

    def set_estop(self, latched: bool) -> None:
        self.estop = latched
        if self.proc:
            self._send_raw(f"#estop {1 if latched else 0}")

    def unplug(self) -> None:
        self.plugged = False

    def replug(self) -> None:
        self.plugged = True

    def inject(self, line: str) -> list[str]:
        """Write a raw line as if a buggy/replaying host sent it; return replies."""
        self._send_raw(f"@{self._ms()}")
        self._send_raw(line)
        return self.read_lines(0)

    def kill(self) -> None:
        if self.proc:
            self.proc.kill()
            self.proc.wait()

    def _ms(self) -> int:
        return int(self.clock.mono() * 1000)

    def _send_raw(self, line: str) -> None:
        assert self.proc and self.proc.stdin
        self.sensing = self.sensing or line.startswith("#sense ")
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()


class FakePublisher:
    def __init__(self, up: bool = True) -> None:
        self.up = up
        self.sent: list[tuple[str, str]] = []

    @property
    def enabled(self) -> bool:
        return True

    def ping(self) -> bool:
        return self.up

    def publish(self, channel: str, body: str) -> bool:
        if not self.up:
            return False
        self.sent.append((channel, body))
        return True
