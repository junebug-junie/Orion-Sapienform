#!/usr/bin/env python3
"""Local serial CLI for Hermes body bring-up."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import select
import sys
import termios
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.serial_protocol import format_motor, format_stop, parse_line

BAUD_MAP = {
    9600: termios.B9600,
    115200: termios.B115200,
}

DEFAULT_DRIVE_LOG = os.path.expanduser("~/.orion/body_drive_log.jsonl")
# Decided host_reach device (issue #4485). Compose mounts this path literally.
DECIDED_SERIAL_PORT = "/dev/ttyUSB0"


def require_decided_port(path: str) -> None:
    if path != DECIDED_SERIAL_PORT:
        raise SystemExit(
            f"refusing port {path}: decided host_reach device is {DECIDED_SERIAL_PORT} "
            "(issue #4485). Change compose devices + a new decided entry to use another path."
        )


def open_port(path: str, baud: int) -> int:
    """Open serial for exclusive use (TIOCEXCL). Second opener fails loudly.

    Container listen and host CLI must not share the port: stop the compose
    service before host `nudge`, then start it again.
    """
    if baud not in BAUD_MAP:
        raise SystemExit(f"unsupported baud {baud}")
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except FileNotFoundError as exc:
        raise SystemExit(f"serial missing: {path}: {exc}") from exc
    try:
        fcntl.ioctl(fd, termios.TIOCEXCL)
    except OSError as exc:
        os.close(fd)
        raise SystemExit(
            f"serial busy (exclusive lock): {path}: {exc}. "
            "Stop orion-body-runtime before host CLI nudge/listen."
        ) from exc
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


class SerialLinkDown(Exception):
    """The serial fd was readable and then vanished. Not a quiet port."""


def iter_lines(fd: int, seconds: float, on_idle=None):
    """Yield serial lines as they arrive. seconds <= 0 means until killed.

    ``on_idle`` runs when the port is quiet so freshness can age without a
    new line. It must not write motor bytes.
    """
    deadline = None if seconds <= 0 else time.time() + seconds
    buf = b""
    while deadline is None or time.time() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            if on_idle is not None:
                on_idle()
            continue
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            if on_idle is not None:
                on_idle()
            continue
        except OSError as exc:
            raise SerialLinkDown(str(exc)) from exc
        if not chunk:
            # select said the fd was ready and read returned nothing: the
            # device is gone. Do not spin, and do not keep the last line
            # looking live.
            raise SerialLinkDown("empty read")
        buf += chunk
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                yield line


def read_seconds(fd: int, seconds: float) -> list[str]:
    return list(iter_lines(fd, seconds))


def append_drive_log(record: dict) -> Path:
    path = Path(os.environ.get("ORION_BODY_DRIVE_LOG", DEFAULT_DRIVE_LOG))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return path


def cmd_listen(args: argparse.Namespace) -> int:
    require_decided_port(args.port)
    fd = open_port(args.port, args.baud)
    # Print only after open succeeds so journal "opened" means the port is held.
    print(
        f"body-runtime listen opened port={args.port} decided={DECIDED_SERIAL_PORT} "
        f"host={os.uname().nodename}",
        flush=True,
    )
    # Import lazily so `nudge` does not need the state stack.
    from app.session import BodySession

    session = None
    try:
        session = BodySession.from_env()
        termios.tcflush(fd, termios.TCIOFLUSH)
        for line in iter_lines(fd, args.seconds, on_idle=session.poll):
            parsed = parse_line(line)
            print(f"{line}  # {parsed!r}", flush=True)
            session.observe(parsed)
    except SerialLinkDown as exc:
        print(f"body-runtime serial link down: {exc}", file=sys.stderr, flush=True)
        if session is not None:
            session.mark_link_dead()
        return 1
    finally:
        if session is not None:
            session.on_serial_closed()
        os.close(fd)
    return 0


def cmd_nudge(args: argparse.Namespace) -> int:
    if not args.i_am_present:
        print(
            "refusing nudge: pass --i-am-present (attended operator required until E_STOP)",
            file=sys.stderr,
        )
        return 2
    require_decided_port(args.port)
    try:
        payload = format_motor(args.left, args.right, args.ttl_ms)
    except ValueError as exc:
        print(f"err m range: {exc}", file=sys.stderr)
        return 2

    correlation_id = args.correlation_id or str(uuid.uuid4())
    record = {
        "kind": "body_drive_nudge",
        "who": os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown",
        "when": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "port": args.port,
        "left": args.left,
        "right": args.right,
        "ttl_ms": args.ttl_ms,
        "correlation_id": correlation_id,
        "i_am_present": True,
    }
    log_path = append_drive_log(record)
    print(f"drive_log={log_path} correlation_id={correlation_id}", file=sys.stderr)

    fd = open_port(args.port, args.baud)
    try:
        termios.tcflush(fd, termios.TCIOFLUSH)
        os.write(fd, payload)
        for line in iter_lines(fd, max(0.5, args.ttl_ms / 1000.0 + 0.3)):
            print(line, flush=True)
        os.write(fd, format_stop())
        for line in iter_lines(fd, 0.4):
            print(line, flush=True)
    finally:
        os.close(fd)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=os.environ.get("ORION_BODY_SERIAL_PORT", "/dev/ttyUSB0"))
    ap.add_argument("--baud", type=int, default=int(os.environ.get("ORION_BODY_SERIAL_BAUD", "115200")))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_listen = sub.add_parser("listen")
    p_listen.add_argument(
        "--seconds",
        type=float,
        default=3.0,
        help="How long to read. <=0 means until killed (compose long-lived listen).",
    )

    p_nudge = sub.add_parser("nudge")
    p_nudge.add_argument("--left", type=int, default=40)
    p_nudge.add_argument("--right", type=int, default=40)
    p_nudge.add_argument("--ttl-ms", type=int, default=200)
    p_nudge.add_argument(
        "--i-am-present",
        action="store_true",
        help="Required. Attended operator confirmation until E_STOP is fitted.",
    )
    p_nudge.add_argument(
        "--correlation-id",
        default="",
        help="Optional id written to the local drive log.",
    )

    args = ap.parse_args(argv)
    if args.cmd == "listen":
        return cmd_listen(args)
    if args.cmd == "nudge":
        return cmd_nudge(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
