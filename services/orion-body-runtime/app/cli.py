#!/usr/bin/env python3
"""orion-body-runtime CLI: run (daemon), status, nudge (attended), listen (debug)."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import select
import signal
import socket
import sys
import threading
import termios
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.serial_protocol import parse_line

BAUD_MAP = {
    9600: termios.B9600,
    115200: termios.B115200,
}

DEFAULT_DRIVE_LOG = os.path.expanduser("~/.orion/body_drive_log.jsonl")
# Decided host_reach device (issue #4485). Compose mounts this path literally.
DECIDED_SERIAL_PORT = "/dev/ttyUSB0"
DEFAULT_CONTROL_SOCKET = "/run/orion-body/control.sock"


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
    try:
        attrs = termios.tcgetattr(fd)
    except termios.error:
        os.close(fd)
        raise
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[4] = BAUD_MAP[baud]
    attrs[5] = BAUD_MAP[baud]
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    try:
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except termios.error:
        os.close(fd)
        raise
    return fd


def iter_lines(fd: int, seconds: float):
    """Yield serial lines as they arrive. seconds <= 0 means until killed."""
    deadline = None if seconds <= 0 else time.time() + seconds
    buf = b""
    while deadline is None or time.time() < deadline:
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
                yield line


def read_seconds(fd: int, seconds: float) -> list[str]:
    return list(iter_lines(fd, seconds))


def append_drive_log(record: dict) -> Path:
    path = Path(os.environ.get("ORION_BODY_DRIVE_LOG", DEFAULT_DRIVE_LOG))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return path


def camera_enabled() -> bool:
    """ORION_BODY_CAMERA_ENABLED (default 1). 0 = camera off by policy: leaf expected_offline,
    witness policy_off, no call to Retina."""
    return os.environ.get("ORION_BODY_CAMERA_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


def require_durable_ack() -> bool:
    """ORION_BODY_REQUIRE_DURABLE_ACK (default 1). 0 = Phase 2 publish-only marking."""
    return os.environ.get("ORION_BODY_REQUIRE_DURABLE_ACK", "1").strip().lower() not in ("0", "false", "no", "off")


def cmd_listen(args: argparse.Namespace) -> int:
    require_decided_port(args.port)
    fd = open_port(args.port, args.baud)
    # Print only after open succeeds so journal "opened" means the port is held.
    print(
        f"body-runtime listen opened port={args.port} decided={DECIDED_SERIAL_PORT} "
        f"host={os.uname().nodename}",
        flush=True,
    )
    try:
        termios.tcflush(fd, termios.TCIOFLUSH)
        for line in iter_lines(fd, args.seconds):
            parsed = parse_line(line)
            print(f"{line}  # {parsed!r}", flush=True)
    finally:
        os.close(fd)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Long-lived daemon: owns the port, publishes body state, serves the control socket."""
    from app.bus import AckListener, BusPublisher
    from app.retina_link import RetinaLink
    from app.runtime import Runtime, log
    from app.store import BodyStore
    from app.transport import SerialTransport

    require_decided_port(args.port)
    store = BodyStore(os.environ.get("ORION_BODY_STORE_PATH", "/data/body.sqlite"))
    bus_url = os.environ.get("ORION_BUS_URL", "")
    rt = Runtime(
        transport=SerialTransport(args.port, args.baud),
        store=store,
        publisher=BusPublisher(bus_url),
        port=args.port,
        require_durable_ack=require_durable_ack(),
        # Phase 3: Retina's local ring on Hermes (camera leaf + motion witness), and
        # the C920 mic from /proc/asound (compose mounts the host's copy; Docker masks
        # the container's own /proc/asound).
        retina=RetinaLink(os.environ.get("ORION_BODY_RETINA_URL", "http://orion-body-retina:8000"),
                          camera_enabled=camera_enabled()),
        proc_asound_root=os.environ.get("ORION_BODY_PROC_ASOUND", "/proc/asound"),
    )
    rt.ack_listener = AckListener(bus_url, rt.on_stored_ack, log=log)
    rt.open_control_socket(os.environ.get("ORION_BODY_CONTROL_SOCKET", DEFAULT_CONTROL_SOCKET))
    # PID 1 in a container ignores SIGTERM unless a handler exists; without
    # this, docker stop waits 10 s and SIGKILLs (seen live 2026-12-08).
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    rt.run_forever(stop)
    return 0


def cmd_nudge(args: argparse.Namespace) -> int:
    """Attended operator nudge, sent to the running daemon (which owns the port)."""
    if not args.i_am_present:
        print(
            "refusing nudge: pass --i-am-present (attended operator required until E_STOP)",
            file=sys.stderr,
        )
        return 2
    require_decided_port(args.port)
    correlation_id = args.correlation_id or str(uuid.uuid4())
    action_id = f"attended-{uuid.uuid4().hex}"
    who = os.environ.get("ORION_BODY_OPERATOR") or os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"
    record = {
        "kind": "body_drive_nudge",
        "who": who,
        "when": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "left": args.left,
        "right": args.right,
        "ttl_ms": args.ttl_ms,
        "correlation_id": correlation_id,
        "action_id": action_id,
        "i_am_present": True,
    }
    req = dict(record, op="nudge")
    sock_path = os.environ.get("ORION_BODY_CONTROL_SOCKET", DEFAULT_CONTROL_SOCKET)
    buf = b""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(sock_path)
            s.sendall((json.dumps(req) + "\n").encode())
            while b"\n" not in buf:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
    except OSError as exc:
        # The log line carries the verdict, so a nudge that never reached the
        # daemon is recorded as exactly that, not as a drive.
        append_drive_log(dict(record, verdict="daemon_unreachable", verdict_reason=str(exc)))
        print(f"daemon not reachable at {sock_path}: {exc}", file=sys.stderr)
        return 3
    try:
        res = json.loads(buf)
    except ValueError:
        append_drive_log(dict(record, verdict="no_reply"))
        return 3
    log_path = append_drive_log(dict(record, verdict=res.get("status"), verdict_reason=res.get("reason")))
    print(f"drive_log={log_path} action_id={action_id} correlation_id={correlation_id}", file=sys.stderr)
    print(buf.decode().strip())
    return 0 if res.get("status") == "completed" else 1


def cmd_status(args: argparse.Namespace) -> int:
    sock_path = os.environ.get("ORION_BODY_CONTROL_SOCKET", DEFAULT_CONTROL_SOCKET)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(sock_path)
            s.sendall(b'{"op": "status"}\n')
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except OSError as exc:
        print(f"daemon not reachable at {sock_path}: {exc}", file=sys.stderr)
        return 3
    res = json.loads(buf)
    print(json.dumps(res, indent=2, sort_keys=True))
    if res.get("require_durable_ack"):
        print(f"durable_lag_s={res.get('durable_lag_s')} unacked={res.get('outbox_unacked')}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=os.environ.get("ORION_BODY_SERIAL_PORT", "/dev/ttyUSB0"))
    ap.add_argument("--baud", type=int, default=int(os.environ.get("ORION_BODY_SERIAL_BAUD", "115200")))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_listen = sub.add_parser("listen", help="Debug: print raw serial lines (daemon must be stopped).")
    p_listen.add_argument(
        "--seconds",
        type=float,
        default=3.0,
        help="How long to read. <=0 means until killed.",
    )

    sub.add_parser("run", help="Daemon: own the port, publish body state, serve the control socket.")
    sub.add_parser("status", help="Ask the running daemon for its current body state.")

    p_nudge = sub.add_parser("nudge", help="Attended nudge through the running daemon.")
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
        help="Optional id written to the local drive log and the outcome event.",
    )

    args = ap.parse_args(argv)
    if args.cmd == "listen":
        return cmd_listen(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "nudge":
        return cmd_nudge(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
