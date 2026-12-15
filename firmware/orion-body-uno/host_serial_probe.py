#!/usr/bin/env python3
"""Lab flash helper only — NOT the canonical client.

Prefer services/orion-body-runtime (app.cli + serial_protocol, CI-tested).
This script is untested duplicate logic for Hermes smoke after a flash.

Examples:
  python3 host_serial_probe.py listen
  python3 host_serial_probe.py stop
  python3 host_serial_probe.py nudge --left 40 --right 40 --ttl 200
"""
from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time

DEFAULT_PATH = "/dev/ttyUSB0"
BAUD = termios.B115200


def open_port(path: str) -> int:
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = BAUD
    attrs[5] = BAUD
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    return fd


def read_seconds(fd: int, seconds: float) -> list[str]:
    deadline = time.time() + seconds
    buf = b""
    lines: list[str] = []
    while time.time() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            continue
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            chunk = b""
        if not chunk:
            continue
        buf += chunk
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                lines.append(line)
    return lines


def cmd_listen(fd: int, seconds: float) -> int:
    lines = read_seconds(fd, seconds)
    for line in lines:
        print(line)
    print(f"# lines={len(lines)}", file=sys.stderr)
    return 0


def cmd_stop(fd: int) -> int:
    os.write(fd, b"stop\n")
    for line in read_seconds(fd, 0.8):
        print(line)
    return 0


def cmd_nudge(fd: int, left: int, right: int, ttl: int) -> int:
    payload = f"m {left} {right} {ttl}\n".encode("ascii")
    os.write(fd, payload)
    for line in read_seconds(fd, max(0.5, ttl / 1000.0 + 0.3)):
        print(line)
    os.write(fd, b"stop\n")
    for line in read_seconds(fd, 0.5):
        print(line)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=DEFAULT_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_listen = sub.add_parser("listen")
    p_listen.add_argument("--seconds", type=float, default=3.0)

    sub.add_parser("stop")

    p_nudge = sub.add_parser("nudge")
    p_nudge.add_argument("--left", type=int, default=40)
    p_nudge.add_argument("--right", type=int, default=40)
    p_nudge.add_argument("--ttl", type=int, default=200)

    args = ap.parse_args()
    fd = open_port(args.port)
    try:
        termios.tcflush(fd, termios.TCIOFLUSH)
        if args.cmd == "listen":
            return cmd_listen(fd, args.seconds)
        if args.cmd == "stop":
            return cmd_stop(fd)
        if args.cmd == "nudge":
            return cmd_nudge(fd, args.left, args.right, args.ttl)
        return 2
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
