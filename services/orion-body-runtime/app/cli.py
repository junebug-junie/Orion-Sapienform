#!/usr/bin/env python3
"""orion-body-runtime CLI: run (daemon), status, nudge (attended), session (arm / end / label an
Orion session at the car), window / roam / roam-status (free roam, on the Pi), listen (debug)."""

from __future__ import annotations

import argparse
import asyncio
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
    from app.bus import AckListener, BusPublisher, RequestListener
    from app.retina_link import RetinaLink
    from app.roam import OPERATOR_REQUEST_CHANNEL, ROAM_REQUEST_CHANNEL, RoamConfig
    from app.runtime import Runtime, log
    from app.session import SessionConfig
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
        # Phase 6: session caps and the arm kill switch (ORION_BODY_ORION_COMMAND_ENABLED=0 refuses arm).
        session_config=SessionConfig.from_env(log=log),
        # Free roam: ORION_BODY_ROAM_ENABLED=0 refuses the window and the roam.
        roam_config=RoamConfig.from_env(),
    )
    rt.ack_listener = AckListener(bus_url, rt.on_stored_ack, log=log)
    # Phase 6: Orion's move requests. The listener thread only queues; the control loop decides.
    rt.request_listener = RequestListener(bus_url, rt.enqueue_action_request, log=log)
    # Free roam: Juniper's panel requests and roam requests. Same pattern: the listener thread only queues.
    rt.roam_listeners = [
        RequestListener(bus_url, lambda raw: rt.roam.inbox.put("operator", raw), channel=OPERATOR_REQUEST_CHANNEL,
                        log=log),
        RequestListener(bus_url, lambda raw: rt.roam.inbox.put("roam", raw), channel=ROAM_REQUEST_CHANNEL, log=log),
    ]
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
    who = operator_name()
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


def operator_name() -> str:
    """Who is at the car. Self-declared, never verified (issue #4511)."""
    return os.environ.get("ORION_BODY_OPERATOR") or os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"


def control_call(req: dict, timeout: float = 5.0) -> dict:
    """One request to the running daemon over the control socket. Raises OSError when it is not reachable,
    ValueError when the reply is not JSON."""
    sock_path = os.environ.get("ORION_BODY_CONTROL_SOCKET", DEFAULT_CONTROL_SOCKET)
    buf = b""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(sock_path)
        s.sendall((json.dumps(req) + "\n").encode())
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    res = json.loads(buf)
    if not isinstance(res, dict):
        raise ValueError("daemon reply was not an object")
    return res


def cmd_session(args: argparse.Namespace) -> int:
    """Arm, end or label an Orion session at the car (Phase 6 spec 6.1, 6.4).

    Arm: the daemon mints a lease in pending_rc_proof. This command then waits for the RC proof (move the
    sticks once, let go) and exits 0 when the lease is live, 1 when it ended (rc_proof_missing after 60 s)."""
    from orion.schemas.physical_body import valid_human_label

    who = operator_name()
    if args.end and args.label is not None:
        print("refusing: pass --end or --label, not both", file=sys.stderr)
        return 2
    if args.end:
        req = {"op": "end", "who": who}
    elif args.label is not None:
        if not valid_human_label(args.label):
            print("refusing label: use moved, not_moved, wheels_up or confounder:<word>", file=sys.stderr)
            return 2
        req = {"op": "label", "label": args.label, "who": who}
    else:
        if not args.i_am_present:
            print("refusing arm: pass --i-am-present (Juniper at the car, RC transmitter in hand)", file=sys.stderr)
            return 2
        req = {"op": "arm", "who": who, "i_am_present": True, "minutes": args.minutes, "moves": args.moves}
    try:
        res = control_call(req)
    except (OSError, ValueError) as exc:
        print(f"daemon not reachable: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(res, sort_keys=True))
    if res.get("status") != "ok":
        return 1
    if req["op"] != "arm" or args.no_wait:
        return 0
    lease_id = res.get("lease_id")
    window = float(res.get("rc_proof_window_s") or 60.0)
    print(f"armed {lease_id}. Move the RC sticks once, then let go ({window:.0f} s).", file=sys.stderr)
    deadline = time.monotonic() + window + 5.0
    while time.monotonic() < deadline:
        time.sleep(args.poll_s)
        try:
            sess = (control_call({"op": "status"}).get("state") or {}).get("orion_session") or {}
        except (OSError, ValueError) as exc:
            print(f"daemon not reachable: {exc}", file=sys.stderr)
            return 3
        if sess.get("lease_id") != lease_id:
            continue
        if sess.get("status") == "live":
            print(f"session live until {sess.get('expires_at')}: {sess.get('moves_max')} moves", file=sys.stderr)
            return 0
        if sess.get("status") == "ended":
            print(f"session ended: {sess.get('ended_reason')}", file=sys.stderr)
            return 1
    print("session did not go live (no answer from the daemon in time)", file=sys.stderr)
    return 1


def cmd_roam(args: argparse.Namespace) -> int:
    """Free roam from the Pi (spec 2026-12-25), through the daemon's control socket. The Hub panel sends
    the same things over the bus; this is the way in when Hub is not there.

    window open|close, roam start|stop|forget, roam-status. Exit 0 when the daemon said ok."""
    who = operator_name()
    if args.cmd == "roam-status":
        req = {"op": "roam", "do": "status"}
    elif args.cmd == "window":
        if args.action == "open":
            req = {"op": "roam", "do": "window_open", "who": who, "minutes": args.minutes,
                   "speed_ceiling": args.ceiling}
        else:
            req = {"op": "roam", "do": "window_close", "who": who}
    elif args.action == "start":
        req = {"op": "roam", "do": "start", "who": who, "intent": args.intent, "why": args.why,
               "max_seconds": args.seconds}
    else:
        req = {"op": "roam", "do": args.action, "who": who}
        if args.action == "forget" and args.pace:
            req["pace"] = args.pace
    try:
        res = control_call(req)
    except (OSError, ValueError) as exc:
        print(f"daemon not reachable: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(res, indent=2 if args.cmd == "roam-status" else None, sort_keys=True))
    return 0 if res.get("status") == "ok" else 1


def _session_from_daemon() -> dict:
    """The daemon's current orion_session dict ({} if none)."""
    try:
        return (control_call({"op": "status"}).get("state") or {}).get("orion_session") or {}
    except (OSError, ValueError):
        return {}


def read_talk_key(stdin, *, stop_check, timeout: float = 0.2) -> str | None:
    """One key, or None on timeout. "" means stop or EOF.

    A terminal does not report key-up, so Enter is a press, not a hold.
    select returns on the timeout so a session end is not stuck in read(1).
    """
    if stop_check():
        return ""
    readable, _, _ = select.select([stdin], [], [], timeout)
    if stop_check():
        return ""
    if not readable:
        return None
    chunk = stdin.read(1)
    return chunk if chunk else ""


def finish_arecord(proc) -> str | None:
    """Stop arecord and return base64 wav, or None when the bytes are not a wav.

    stderr is kept. "no soundcards found" is printed. A terminate that still
    leaves a RIFF header of at least 100 bytes is a clip. Anything else is not.
    """
    import base64
    import subprocess

    global LAST_CAPTURE_ENDED
    LAST_CAPTURE_ENDED = time.monotonic()
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        stdout, stderr = proc.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate(timeout=2)
    err = (stderr or b"").decode("utf-8", errors="replace").strip()
    if not stdout or not stdout.startswith(b"RIFF") or len(stdout) < 100:
        if err:
            print(err, file=sys.stderr)
        elif proc.returncode not in (0, None, -15):
            print(f"arecord exit {proc.returncode}", file=sys.stderr)
        return None
    return base64.b64encode(stdout).decode("ascii")


def capture_held_clip(
    max_sec: float = 30.0,
    *,
    stop_check=None,
    read_key=None,
    spawn=None,
    clock=None,
) -> str | None:
    """Press Enter to start, press Enter again to send.

    The mic stays closed until the first Enter. A terminal cannot see a key
    release, so this is two presses, not a hold. stop_check ends the wait
    without a clip. arecord's stderr is printed when the clip is not a wav.
    """
    stop_check = stop_check or (lambda: False)
    clock = clock or time.monotonic
    spawn = spawn or _spawn_arecord
    if read_key is None:
        print("Press ENTER to talk, ENTER again to send. Ctrl-C ends talk.", file=sys.stderr)
        try:
            tty = __import__("tty")
            with tty.setcbreak(sys.stdin.fileno()):
                return _capture_loop(
                    max_sec,
                    stop_check=stop_check,
                    read_key=lambda: read_talk_key(sys.stdin, stop_check=stop_check),
                    spawn=spawn,
                    clock=clock,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"capture aborted: {exc}", file=sys.stderr)
            return None
    return _capture_loop(
        max_sec, stop_check=stop_check, read_key=read_key, spawn=spawn, clock=clock,
    )


def _resolve_capture_card(card: str, env: dict) -> str:
    """Check the configured mic card number against the host's USB capture cards.

    Review round 2 (PR #5093): the play path refuses a moved card number but
    the mic path trusted a bare enumeration default (plughw:1,0), and nothing
    stamped what captured. Same rule both ways now: ORION_BODY_AUDIO_MIC is a
    card number, checked against the same /host/proc/asound/card*/stream0 read
    senses.py uses; only USB-Audio cards have stream0, capture cards carry a
    "Capture:" section there. Unset, absent, or a number that names the Pi
    jack / HDMI (which cannot capture) raises before arecord starts -- a turn
    against a dead mic is a failed turn, not silence.

    Returns "cardN (name)" so the log stamps what captured.
    """
    from app.senses import _usb_stream_cards  # same package; no new deps
    from pathlib import Path

    root = Path(env.get("ORION_BODY_PROC_ASOUND", "/host/proc/asound"))
    if not root.is_dir():
        raise RuntimeError(f"cannot verify mic card {card}: {root} unreadable (not a directory)")
    try:
        capture, _ = _usb_stream_cards(root)
    except Exception as exc:  # noqa: BLE001 -- an unreadable check is a failure
        raise RuntimeError(f"cannot verify mic card {card}: {root} unreadable ({exc})") from exc
    for row in capture:
        if row.get("card") == f"card{card}":
            return f"card{card} ({row.get('name', '?')})"
    seen = ", ".join(f"{r.get('card')}={r.get('name')}" for r in capture) or "none"
    # Review round 3 (Q5): the value format of ORION_BODY_AUDIO_MIC changed
    # meaning. Before this PR the code defaulted it to a plughw STRING; a
    # Hermes .env that still carries "plughw:1,0" now reads as a card number
    # and fails with a message that does not say why. Name the fix in the
    # error so the deploy step is self-explanatory on an old .env.
    if ":" in card or card.startswith(("plughw", "hw:", "hw,")):
        raise RuntimeError(
            f"ORION_BODY_AUDIO_MIC={card!r} looks like an ALSA device string: "
            "this key now takes the bare CARD NUMBER (e.g. 1 for the C920), "
            f"not a plughw string; capture cards seen under {root}: {seen}"
        )
    raise RuntimeError(
        f"mic card {card} is not a USB capture card under {root}; capture cards seen: {seen}"
    )


# The device string resolved by the most recent _spawn_arecord (None until a
# capture starts). Process-local by design: one talk process, one mic path.
LAST_CAPTURE_DEVICE: str | None = None
# time.monotonic() when the most recent recording was stopped: the end of her speech, as near as the car knows it.
LAST_CAPTURE_ENDED: float | None = None


def _capture_meta() -> dict | None:
    """client_audio_meta for a clip upload: which card captured it.

    Hub allowlists meta keys (voice_stt_errors.ALLOWED_CLIENT_AUDIO_META_KEYS)
    -- capture_device is on the list -- and writes one durable
    capture_device_reported tick row per car clip (review round 3, Q4)."""
    if not LAST_CAPTURE_DEVICE:
        return None
    return {"capture_device": LAST_CAPTURE_DEVICE}


def _spawn_arecord():
    """Start arecord on the measured USB mic, refusing a moved card number.

    ORION_BODY_AUDIO_MIC names a CARD NUMBER (not a plughw string): a ride and
    a USB replug move enumeration order (docs/hardware/orion-body-wiring.md),
    and the old hardcoded plughw:1,0 default would happily record from a jack
    or an HDMI device that has no microphone. The resolved device string is
    logged once per spawn so every clip's origin is stamped in the Pi log.
    """
    import subprocess

    mic = os.environ.get("ORION_BODY_AUDIO_MIC", "").strip()
    if not mic:
        raise RuntimeError(
            "ORION_BODY_AUDIO_MIC is unset: refusing to record from ALSA's "
            "default, which may be a device with no microphone"
        )
    device = _resolve_capture_card(mic, dict(os.environ))
    # Review round 3 (Q4): the stamp must survive this process's stderr. The
    # resolved string is kept so the clip upload can carry it to Hub as
    # client_audio_meta.capture_device; Hub writes a capture_device_reported
    # row. (The clock-only lane never opens the mic, so the README's old
    # "the Pi log carries it" only ever held in the hand-run terminal.)
    global LAST_CAPTURE_DEVICE
    LAST_CAPTURE_DEVICE = device
    print(f"capture device: {device}", file=sys.stderr)
    return subprocess.Popen(
        ["arecord", "-q", "-t", "wav", "-D", f"plughw:{mic},0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _capture_loop(max_sec, *, stop_check, read_key, spawn, clock) -> str | None:
    from app.talk_client import mic_open

    while True:
        key = read_key()
        if key == "":
            return None
        if key == "\n":
            break
    mic_open.open_quietly()
    try:
        try:
            proc = spawn()
        except OSError as exc:
            print(f"capture failed to start: {exc}", file=sys.stderr)
            return None
        start = clock()
        try:
            while clock() - start < max_sec:
                key = read_key()
                if key == "" or key == "\n":
                    break
        except Exception as exc:  # noqa: BLE001
            print(f"capture aborted: {exc}", file=sys.stderr)
            try:
                proc.kill()
            except Exception:
                pass
            return None
        return finish_arecord(proc)
    finally:
        mic_open.clear()


def _live_lease_id(sess: dict) -> str | None:
    """The lease id to claim with, or None when no session is live.

    Review round 2 (PR #5093): supervised clock-only mode must follow the
    lease across sessions -- Hub registers the car socket's lease at hello, so
    a process that started before the session armed would stamp every playback
    row with a stale or empty lease. None means "re-hello": the caller
    reconnects and sends the current lease."""
    if sess.get("status") == "live" and sess.get("lease_id"):
        return str(sess["lease_id"])
    return None


def cmd_talk(args: argparse.Namespace) -> int:
    """Explore-talk at the car (spec 2026-12-11): hold-to-talk into Hub /ws,
    hear Orion from the car speaker. Requires the live session lease and BOTH
    switches on (ORION_BODY_TALK_ENABLED here, HUB_EXPLORE_TALK_ENABLED on
    Hub). Ending the session stops this: the loop exits when the lease is no
    longer live. Speech never moves the car and never keeps the lease alive
    -- Hub refreshes neither last_activity_mono nor last_rc_mono.

    Review round 2 (PR #5093): ``--clock-only`` is the supervised launch story.
    Hold-to-talk needs a TTY (two Enters), so it stays hand-run; but Hub's
    quiet clock can arm a line at the car on its own, and with nothing behind
    the socket that meant a dead talk process while the clock still thought
    the car was listening. ``--clock-only`` never records (no mic, no TTY),
    idles through switch-off and unarmed sessions, and re-hellos when the live
    lease changes -- so one boot-started process under systemd
    (deploy/systemd/orion-body-talk.service, Restart=always) is what answers
    the clock. A dead process is visible from Hub's side as a socket drop:
    the clock detaches, and every in-flight line gets a
    playback_line_unresolved row."""
    from app.talk_client import TalkClient, talk_enabled

    clock_only = bool(getattr(args, "clock_only", False))
    if not talk_enabled():
        if not clock_only:
            print("refusing: set ORION_BODY_TALK_ENABLED=true (Hub's "
                  "HUB_EXPLORE_TALK_ENABLED must be on too)", file=sys.stderr)
            return 2
        # Supervised: the switch may come on later; run_forever idles until it does.
    if not clock_only:
        sess = _session_from_daemon()
        if sess.get("status") != "live":
            print("refusing: no live Orion session at the car (arm it first)", file=sys.stderr)
            return 2

    async def _main() -> int:
        stop = asyncio.Event()
        capture_stop = threading.Event()
        loop = asyncio.get_running_loop()

        def _stop_all() -> None:
            capture_stop.set()
            stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _stop_all)
            except NotImplementedError:
                pass

        if clock_only:
            # Never record; follow the live lease. Hub arms its quiet clock on
            # the hello's lease, so a lease change re-hellos (reconnect).
            claimed = {"lease": None}

            def lease_provider() -> str | None:
                lid = _live_lease_id(_session_from_daemon())
                claimed["lease"] = lid
                return lid

            client = TalkClient(
                lease_id_provider=lease_provider,
                capture_fn=lambda: None,  # clock-only: the mic never opens
            )
            run_task = asyncio.create_task(client.run_forever(stop))
            while not stop.is_set():
                await asyncio.sleep(2.0)
                if _live_lease_id(_session_from_daemon()) != claimed["lease"]:
                    # Lease armed, ended, or swapped: reconnect so Hub's car
                    # socket carries the current lease (or none).
                    run_task.cancel()
                    try:
                        await run_task
                    except (asyncio.CancelledError, Exception):  # noqa: BLE001
                        pass
                    if stop.is_set():
                        break
                    run_task = asyncio.create_task(client.run_forever(stop))
            capture_stop.set()
            run_task.cancel()
            return 0

        sess = _session_from_daemon()
        lease_id = sess.get("lease_id")

        def lease_provider() -> str | None:
            return lease_id

        client = TalkClient(
            lease_id_provider=lease_provider,
            capture_fn=lambda: capture_held_clip(stop_check=capture_stop.is_set),
            capture_meta_fn=_capture_meta,
            capture_ended_fn=lambda: LAST_CAPTURE_ENDED,
        )
        run_task = asyncio.create_task(client.run_forever(stop))
        # Ending the session stops the mic and the speaker path: poll the
        # daemon, and stop when this lease is no longer live.
        while not stop.is_set():
            await asyncio.sleep(2.0)
            current = _session_from_daemon()
            if current.get("lease_id") != lease_id or current.get("status") != "live":
                print("session ended: talk stopped", file=sys.stderr)
                capture_stop.set()
                stop.set()
        capture_stop.set()
        run_task.cancel()
        return 0

    return asyncio.run(_main())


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
    # 110 is the table's "low" (orion/embodiment/body_motion_table.py). 40 showed nothing on 2026-12-25.
    p_nudge.add_argument("--left", type=int, default=110)
    p_nudge.add_argument("--right", type=int, default=110)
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

    p_sess = sub.add_parser("session", help="Arm, end or label an Orion session at the car (Phase 6).")
    p_sess.add_argument("--i-am-present", action="store_true",
                        help="Required to arm. Juniper is at the car with the RC transmitter.")
    p_sess.add_argument("--minutes", type=int, default=15, help="Session length (max ORION_BODY_SESSION_MAX_MIN).")
    p_sess.add_argument("--moves", type=int, default=10, help="Orion move budget (max ORION_BODY_SESSION_MAX_MOVES).")
    p_sess.add_argument("--end", action="store_true", help="End the session now.")
    p_sess.add_argument("--label", default=None,
                        help="Label the next RC drive or nudge: moved | not_moved | wheels_up | confounder:<word>.")
    p_sess.add_argument("--no-wait", action="store_true", help="Arm and return; do not wait for the RC proof.")
    p_sess.add_argument("--poll-s", type=float, default=0.5, help=argparse.SUPPRESS)

    sub.add_parser("roam-status", help="Free roam: the window, the roam, the pace speeds and the camera reflex.")
    p_win = sub.add_parser("window", help="Free roam: open or close a roam window (no RC proof; Juniper's "
                                          "waiver of 2026-12-25).")
    p_win.add_argument("action", choices=["open", "close"])
    p_win.add_argument("--minutes", type=int, default=30, help="Window length, 1 to 240.")
    p_win.add_argument("--ceiling", type=int, default=None,
                       help="No speed above this while the window is open (default 200, or the firmware cap).")
    p_roam = sub.add_parser("roam", help="Free roam: start or stop a roam in the open window, or forget the "
                                         "learned pace speeds.")
    p_roam.add_argument("action", choices=["start", "stop", "forget"])
    p_roam.add_argument("--pace", choices=["slow", "cruise", "fast"], default=None,
                        help="With forget: only this pace. Without it, all of them.")
    p_roam.add_argument("--intent", default="look around", help="What the roam is for, in words.")
    p_roam.add_argument("--why", default="started at the Pi", help="Why now, in words.")
    p_roam.add_argument("--seconds", type=int, default=None, help="Roam length, 10 to 3600 (default 600).")

    p_talk = sub.add_parser(
        "talk",
        help="Explore-talk at the car (spec 2026-12-11): hold-to-talk into Hub /ws, "
             "hear Orion on the car speaker. Needs a live session and both switches on.",
    )
    p_talk.add_argument(
        "--clock-only",
        action="store_true",
        help="Supervised mode for boot (deploy/systemd/orion-body-talk.service): "
             "wait through switch-off and unarmed sessions, speak only the quiet-clock "
             "lines, never record (hold-to-talk needs a TTY and stays hand-run).",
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
    if args.cmd == "session":
        return cmd_session(args)
    if args.cmd == "talk":
        return cmd_talk(args)
    if args.cmd in ("roam-status", "window", "roam"):
        return cmd_roam(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
