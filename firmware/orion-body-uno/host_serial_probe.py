#!/usr/bin/env python3
"""Lab flash helper only — NOT the canonical client.

Prefer services/orion-body-runtime (app.cli + serial_protocol, CI-tested).
This script is untested duplicate logic for Hermes smoke after a flash.

Examples:
  python3 host_serial_probe.py listen
  python3 host_serial_probe.py stop
  python3 host_serial_probe.py nudge --left 40 --right 40 --ttl 200
  python3 host_serial_probe.py senses --spot "wall 30 cm" --seconds 5

senses reads only: it sends no motor line. The body runtime must be stopped, it owns the port.
"""
from __future__ import annotations

import argparse
import os
import re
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


def read_seconds(fd: int, seconds: float, tail: bytearray | None = None) -> list[str]:
    """The whole lines that arrive in this time. A read can stop in the middle of a line: pass the same `tail` to
    the next read and that line comes out whole there. Without it the next read loses the line."""
    deadline = time.time() + seconds
    buf = bytes(tail or b"")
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
    if tail is not None:
        tail[:] = buf
    return lines


def cmd_listen(fd: int, seconds: float) -> int:
    lines = read_seconds(fd, seconds)
    for line in lines:
        print(line)
    print(f"# lines={len(lines)}", file=sys.stderr)
    return 0


SENSES = re.compile(r"^s dist=(\S+) line=(\S+) acc=(\S+) gyr=(\S+) volt=(\d+) up=\d+ x=([0-9a-f]{2})$")
SENSE_NAMES = ("dist_cm", "line_left", "line_middle", "line_right", "acc_x", "acc_y", "acc_z", "turn_x", "turn_y",
               "turn_z", "volt_raw")


def sense_values(line: str) -> dict | None:
    """One "s" line as {name: number, "far" or None (not read)}, or None when it is another line."""
    m = SENSES.match(line)
    if not m:
        return None
    dist, floor, acc, gyr, volt, told = m.groups()
    xor = 0
    for byte in line[:m.start(6) - 3].encode():
        xor ^= byte
    if xor != int(told, 16):
        return None   # damaged on the wire
    out: list = [None if dist == "nf" else dist if dist == "far" else int(dist)]
    out += [None if v == "-1" else int(v) for v in floor.split(",")]
    for word in (acc, gyr):
        out += [None] * 3 if word == "nf" else [int(v) for v in word.split(",")]
    return dict(zip(SENSE_NAMES, [*out, int(volt)]))


def sense_summary(rows: list[dict]) -> list[str]:
    """For each sensor: lowest, middle and highest reading, and how many were not read or far."""
    out = []
    for name in SENSE_NAMES:
        got = [r[name] for r in rows]
        nums = sorted(v for v in got if isinstance(v, int))
        text = f"min={nums[0]} mid={nums[len(nums) // 2]} max={nums[-1]}" if nums else "no number"
        out.append(f"{name:12} {text} not_read={got.count(None)} far={got.count('far')} of {len(got)}")
    return out


def loop_ms(lines: list[str]) -> str:
    """How long one firmware loop took, from the Uno's own clock: the steps between "up=" on sensor lines in a row."""
    ups = [int(line.rsplit(" up=", 1)[1].split(" ")[0]) for line in lines if sense_values(line)]
    steps = sorted(b - a for a, b in zip(ups, ups[1:]) if b > a)
    return f"loop_ms      min={steps[0]} mid={steps[len(steps) // 2]} max={steps[-1]} of {len(steps)}" if steps else "loop_ms      no number"


def cmd_senses(fd: int, spot: str, seconds: float) -> int:
    """Print what the car's own sensors read at one spot. Opening the port resets the Uno, so the clock starts
    at its first reading."""
    lines: list[str] = []
    rows: list[dict] = []
    tail = bytearray()
    wait_until = time.time() + 6.0
    while not rows and time.time() < wait_until:
        lines = read_seconds(fd, 0.5, tail)
        rows = [v for v in map(sense_values, lines) if v]
    if rows:   # what an unplugged sensor says in its first 0.3 s is worth seeing
        print("first distances: " + " ".join(str(v["dist_cm"]) for v in rows[:10]), flush=True)
    if not rows:
        print("no sensor line in 6 s: is firmware v2.2 on the car?", file=sys.stderr)
        return 1
    end = time.time() + seconds
    while time.time() < end:
        got = read_seconds(fd, 0.5, tail)
        lines += got
        new = [v for v in map(sense_values, got) if v]
        rows += new
        if new:
            print(" ".join(f"{k}={v}" for k, v in new[-1].items()), flush=True)
    print(f"# spot: {spot}")
    for line in [*sense_summary(rows), loop_ms(lines)]:
        print(f"# {line}")
    return 0


def cmd_stop(fd: int) -> int:
    os.write(fd, b"stop\n")
    for line in read_seconds(fd, 0.8):
        print(line)
    return 0


def cmd_nudge(fd: int, left: int, right: int, ttl: int) -> int:
    payload = f"m {left} {right} {ttl}\n".encode("ascii")
    os.write(fd, payload)
    tail = bytearray()
    for line in read_seconds(fd, max(0.5, ttl / 1000.0 + 0.3), tail):
        print(line)
    os.write(fd, b"stop\n")
    for line in read_seconds(fd, 0.5, tail):
        print(line)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=DEFAULT_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_listen = sub.add_parser("listen")
    p_listen.add_argument("--seconds", type=float, default=3.0)

    p_senses = sub.add_parser("senses")
    p_senses.add_argument("--spot", required=True, help="where the car stands, for example 'wall 30 cm'")
    p_senses.add_argument("--seconds", type=float, default=5.0)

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
        if args.cmd == "senses":
            return cmd_senses(fd, args.spot, args.seconds)
        if args.cmd == "stop":
            return cmd_stop(fd)
        if args.cmd == "nudge":
            return cmd_nudge(fd, args.left, args.right, args.ttl)
        return 2
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
