#!/usr/bin/env python3
"""Local serial CLI for Hermes body bring-up."""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time

from app.serial_protocol import format_motor, format_stop, parse_line

BAUD_MAP = {
    9600: termios.B9600,
    115200: termios.B115200,
}


def open_port(path: str, baud: int) -> int:
    if baud not in BAUD_MAP:
        raise SystemExit(f"unsupported baud {baud}")
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = BAUD_MAP[baud]
    attrs[5] = BAUD_MAP[baud]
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


def cmd_listen(args: argparse.Namespace) -> int:
    fd = open_port(args.port, args.baud)
    try:
        termios.tcflush(fd, termios.TCIOFLUSH)
        for line in read_seconds(fd, args.seconds):
            parsed = parse_line(line)
            print(f"{line}  # {parsed!r}")
    finally:
        os.close(fd)
    return 0


def cmd_nudge(args: argparse.Namespace) -> int:
    try:
        payload = format_motor(args.left, args.right, args.ttl_ms)
    except ValueError as exc:
        print(f"err m range: {exc}", file=sys.stderr)
        return 2
    fd = open_port(args.port, args.baud)
    try:
        termios.tcflush(fd, termios.TCIOFLUSH)
        os.write(fd, payload)
        for line in read_seconds(fd, max(0.5, args.ttl_ms / 1000.0 + 0.3)):
            print(line)
        os.write(fd, format_stop())
        for line in read_seconds(fd, 0.4):
            print(line)
    finally:
        os.close(fd)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=os.environ.get("ORION_BODY_SERIAL_PORT", "/dev/ttyUSB0"))
    ap.add_argument("--baud", type=int, default=int(os.environ.get("ORION_BODY_SERIAL_BAUD", "115200")))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_listen = sub.add_parser("listen")
    p_listen.add_argument("--seconds", type=float, default=3.0)

    p_nudge = sub.add_parser("nudge")
    p_nudge.add_argument("--left", type=int, default=40)
    p_nudge.add_argument("--right", type=int, default=40)
    p_nudge.add_argument("--ttl-ms", type=int, default=200)

    args = ap.parse_args(argv)
    if args.cmd == "listen":
        return cmd_listen(args)
    if args.cmd == "nudge":
        return cmd_nudge(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
