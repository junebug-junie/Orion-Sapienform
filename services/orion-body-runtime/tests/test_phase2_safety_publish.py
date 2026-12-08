"""Phase 2 safety and honest state. No serial port. No live bus."""

from __future__ import annotations

import json
import socket
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.bus_publish import PHYSICAL_BODY_STATE_CHANNEL, publish_message
from app.cli import SerialLinkDown, main as cli_main
from app.dedupe import MAX_COMMAND_IDS, DedupeStore
from app.freshness import classify_age
from app.outbox import MAX_LOCAL_ROWS, Outbox
from app.safety import (
    SerialMotionGuard,
    e_stop_latch_fitted,
    exploration_without_telemetry_allowed,
)
from app.serial_protocol import format_motor, format_stop, parse_line
from app.session import BodySession
from app.state_mirror import accept_state_payload
from orion.body_atlas.physical_body_declared import declared_parts_by_role
from orion.schemas.physical_body import PhysicalBodyCommandV1

REPO = Path(__file__).resolve().parents[3]
STOP_LINE = "mode=stop steer=0 throttle=0 left=0 right=0"
RC_LINE = "mode=rc steer=12 throttle=0 left=12 right=-12"
PI_LINE = "mode=pi steer=0 throttle=0 left=40 right=40"


class Clock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


def _session(tmp_path: Path, clock: Clock | None = None, **kwargs) -> BodySession:
    clock = clock or Clock()
    return BodySession(
        clock=clock,
        outbox=Outbox(tmp_path / "outbox.jsonl"),
        dedupe=DedupeStore(tmp_path / "dedupe.json"),
        mirror_path=tmp_path / "state.json",
        bus_url=kwargs.get("bus_url", ""),
        publish_enabled=kwargs.get("publish_enabled", False),
    )


def _command(command_id: str = "cmd-1", *, issued_at: datetime, ttl_ms: int = 200) -> PhysicalBodyCommandV1:
    return PhysicalBodyCommandV1(
        action_id="act-1",
        command_id=command_id,
        correlation_id="corr-1",
        left_speed=40,
        right_speed=40,
        ttl_ms=ttl_ms,
        issued_at=issued_at,
    )


def test_freshness_cuts():
    assert classify_age(None) == "unknown"
    assert classify_age(-1) == "unknown"
    assert classify_age(0.1) == "observed"
    assert classify_age(0.5) == "observed"
    assert classify_age(0.51) == "stale"
    assert classify_age(3.0) == "stale"
    assert classify_age(3.01) == "unreachable"


def test_silence_is_not_observed_and_fitted_facts_stay_honest(tmp_path):
    clock = Clock()
    session = _session(tmp_path, clock)
    session.poll()
    state = accept_state_payload(json.loads((tmp_path / "state.json").read_text()))
    assert state.serial.availability == "unknown"
    assert state.e_stop.availability == "not_fitted"
    assert state.battery.availability == "not_fitted"
    assert state.audio is not None and state.audio.availability == "not_fitted"
    assert state.control_mode == "SAFE_IDLE"
    assert state.command_owner == "none"
    assert state.control_mode != "E_STOP"
    assert "not_fitted" in json.dumps(state.model_dump(mode="json"))


def test_fresh_stop_and_rc_and_pi_do_not_invent_an_orion_lease(tmp_path):
    clock = Clock()
    session = _session(tmp_path, clock)
    session.observe(parse_line("boot orion-body-uno v1.2"))
    session.observe(parse_line(STOP_LINE))
    state = accept_state_payload(json.loads((tmp_path / "state.json").read_text()))
    assert state.serial.availability == "observed"
    assert state.provenance["boot_banner"] == "v1.2"
    assert state.command_owner == "none"
    assert state.control_mode == "SAFE_IDLE"

    session.observe(parse_line(RC_LINE))
    state = accept_state_payload(json.loads((tmp_path / "state.json").read_text()))
    assert state.control_mode == "RC_CONTROL"
    assert state.command_owner == "physical_rc"

    session.observe(parse_line(PI_LINE))
    state = accept_state_payload(json.loads((tmp_path / "state.json").read_text()))
    assert state.provenance["firmware_mode"] == "pi"
    assert state.command_owner == "none"
    assert state.control_mode == "SAFE_IDLE"
    assert state.motor_driver.value["left"] == 40
    assert state.e_stop.availability == "not_fitted"


def test_quiet_port_ages_to_stale_then_unreachable(tmp_path):
    clock = Clock()
    session = _session(tmp_path, clock)
    session.observe(parse_line(STOP_LINE))
    clock.t += 0.2
    session.observe(parse_line(STOP_LINE))
    # Same snapshot must not grow the outbox. One pending state is enough.
    assert len(session.outbox.pending_bus()) == 1
    clock.t += 1.0
    session.poll()
    state = accept_state_payload(json.loads((tmp_path / "state.json").read_text()))
    assert state.serial.availability == "stale"
    assert len(session.outbox.pending_bus()) == 1
    clock.t += 3.0
    session.poll()
    state = accept_state_payload(json.loads((tmp_path / "state.json").read_text()))
    assert state.serial.availability == "unreachable"
    assert state.serial.observed_at is not None
    assert len(session.outbox.pending_bus()) == 1


def test_atlas_latch_and_exploration_flags_stay_closed():
    assert e_stop_latch_fitted() is False
    assert declared_parts_by_role()["e_stop"].facts["fitted"] == "false"
    assert exploration_without_telemetry_allowed() is False
    assert (
        declared_parts_by_role()["battery_telemetry"].facts["exploration_without_telemetry_default"]
        == "false"
    )


def test_orion_motion_refused_while_latch_not_fitted(tmp_path):
    clock = Clock()
    session = _session(tmp_path, clock)
    session.observe(parse_line(STOP_LINE))
    issued = datetime.fromtimestamp(clock.t, tz=timezone.utc)
    decision = session.admit(_command(issued_at=issued), network_up=True)
    assert decision.status == "rejected"
    assert decision.reason == "e_stop_not_fitted"
    assert decision.serial_bytes == b""
    assert len(session.dedupe) == 0


def test_replay_expiry_disconnect_and_empty_dedupe_cannot_move(tmp_path, monkeypatch):
    # Simulated fitted latch, in this test process only. Atlas on disk stays false.
    monkeypatch.setattr("app.safety.e_stop_latch_fitted", lambda: True)
    clock = Clock()
    session = _session(tmp_path, clock)
    session.observe(parse_line(STOP_LINE))
    issued = datetime.fromtimestamp(clock.t, tz=timezone.utc)
    command = _command(issued_at=issued)

    # Simulated fitted latch: the only way the accept branch returns bytes.
    # Atlas itself stays fitted=false (see the test above).
    first = session.admit(command, network_up=True)
    assert first.status == "accepted"
    assert first.serial_bytes == format_motor(40, 40, 200)
    assert "cmd-1" in session.dedupe

    replay = session.admit(command, network_up=True)
    assert replay.reason == "replayed_command_id"
    assert replay.serial_bytes == b""

    expired = session.admit(
        _command("cmd-old", issued_at=issued - timedelta(seconds=5)),
        network_up=True,
    )
    assert expired.status == "timeout"
    assert expired.reason == "command_expired"
    assert expired.serial_bytes == b""

    auto = session.admit(
        _command("cmd-auto", issued_at=issued),
        network_up=True,
        autonomous=True,
    )
    assert auto.reason == "exploration_without_telemetry"
    assert auto.serial_bytes == b""

    session.observe(parse_line(RC_LINE))
    rc = session.admit(
        _command("cmd-rc", issued_at=datetime.fromtimestamp(clock.t, tz=timezone.utc)),
        network_up=True,
    )
    assert rc.reason == "rc_owns_motors"
    assert rc.serial_bytes == b""

    remembered = tmp_path / "remembered"
    remembered.mkdir()
    down = _session(remembered, clock)
    down.dedupe.add("already-sent")
    down.observe(parse_line(STOP_LINE))
    down_decision = down.admit(
        _command("cmd-down", issued_at=datetime.fromtimestamp(clock.t, tz=timezone.utc)),
        network_up=False,
    )
    # Something was already remembered, and the bus is down: still no new motion.
    assert down_decision.reason == "no_network"
    assert down_decision.serial_bytes == b""

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty = _session(empty_dir, clock)
    empty.observe(parse_line(STOP_LINE))
    empty_decision = empty.admit(
        _command("cmd-empty", issued_at=datetime.fromtimestamp(clock.t, tz=timezone.utc)),
        network_up=False,
    )
    assert empty_decision.reason == "no_network_empty_dedupe"
    assert empty_decision.serial_bytes == b""

    session.on_serial_closed()
    dropped = session.admit(
        _command("cmd-drop", issued_at=datetime.fromtimestamp(clock.t, tz=timezone.utc)),
        network_up=True,
    )
    assert dropped.reason == "serial_closed"
    assert dropped.serial_bytes == b""


def test_reconnect_drops_last_motor_line_and_local_stop_still_works():
    guard = SerialMotionGuard()
    sent = format_motor(40, 40, 200)
    guard.note_sent(sent, deadline_s=100.0)
    assert guard.bytes_after_reconnect() == b""
    assert guard.bytes_while_rc(sent, "rc") == b""
    assert guard.local_stop() == format_stop()

    guard.note_sent(sent, deadline_s=100.0)
    assert guard.take_expiry_stop(50.0) == b""
    assert guard.take_expiry_stop(100.0) == format_stop()
    assert guard.take_expiry_stop(101.0) == b""
    # The expired line is gone. A reconnect must not write it again.
    assert guard.bytes_after_reconnect() == b""
    assert sent.startswith(b"m ")


def test_stale_serial_refuses_motion_before_any_bytes(tmp_path):
    clock = Clock()
    session = _session(tmp_path, clock)
    session.observe(parse_line(STOP_LINE))
    clock.t += 1.0
    session.poll()
    decision = session.admit(
        _command(issued_at=datetime.fromtimestamp(clock.t, tz=timezone.utc)),
        network_up=True,
    )
    assert decision.reason == "serial_stale"
    assert decision.serial_bytes == b""
    clock.t += 3.0
    session.poll()
    later = session.admit(
        _command("cmd-later", issued_at=datetime.fromtimestamp(clock.t, tz=timezone.utc)),
        network_up=True,
    )
    assert later.reason == "serial_unreachable"
    assert later.serial_bytes == b""


def test_closed_link_refuses_and_listen_marks_unreachable(tmp_path, monkeypatch):
    clock = Clock()
    session = _session(tmp_path, clock)
    session.observe(parse_line(STOP_LINE))
    session.on_serial_closed()
    closed = session.admit(
        _command(issued_at=datetime.fromtimestamp(clock.t, tz=timezone.utc)),
        network_up=True,
    )
    assert closed.reason == "serial_closed"
    assert closed.serial_bytes == b""

    monkeypatch.setattr("app.cli.open_port", lambda path, baud: 42)
    monkeypatch.setattr("app.cli.termios.tcflush", lambda *a, **k: None)
    monkeypatch.setattr("app.cli.os.close", lambda fd: None)

    def fake_iter(fd, seconds, on_idle=None):
        yield STOP_LINE
        raise SerialLinkDown("empty read")

    monkeypatch.setattr("app.cli.iter_lines", fake_iter)
    code = cli_main(["listen", "--seconds", "0"])
    assert code == 1
    state = accept_state_payload(json.loads((tmp_path / "state.json").read_text()))
    assert state.serial.availability == "unreachable"
    assert state.e_stop.availability == "not_fitted"


def test_publish_round_trip_and_failed_bus_keeps_the_outbox(tmp_path):
    payload_box: dict = {}

    def serve(sock: socket.socket) -> None:
        conn, _addr = sock.accept()
        try:
            buf = b""
            conn.settimeout(2)
            while b"not_fitted" not in buf and len(buf) < 200_000:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
            payload_box["buf"] = buf
            conn.sendall(b":1\r\n")
        finally:
            conn.close()

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    thread = threading.Thread(target=serve, args=(server,), daemon=True)
    thread.start()
    try:
        clock = Clock()
        session = _session(
            tmp_path,
            clock,
            bus_url=f"redis://127.0.0.1:{port}/0",
            publish_enabled=True,
        )
        session.observe(parse_line(STOP_LINE))
        thread.join(timeout=2)
        buf = payload_box["buf"]
        assert PHYSICAL_BODY_STATE_CHANNEL.encode() in buf
        assert b"not_fitted" in buf
        assert b"PUBLISH" in buf
        pending = session.outbox.pending_bus()
        assert pending == []
    finally:
        server.close()

    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    closed_port = closed.getsockname()[1]
    closed.close()
    clock = Clock()
    off_dir = tmp_path / "off"
    off_dir.mkdir()
    offline = _session(
        off_dir,
        clock,
        bus_url=f"redis://127.0.0.1:{closed_port}/0",
        publish_enabled=True,
    )
    offline.observe(parse_line(STOP_LINE))
    assert len(offline.outbox.pending_bus()) == 1
    assert publish_message("redis://127.0.0.1:1/0", PHYSICAL_BODY_STATE_CHANNEL, "{}") is False
    assert publish_message("rediss://127.0.0.1:1/0", PHYSICAL_BODY_STATE_CHANNEL, "{}") is False


def test_listen_path_does_not_call_orion_admit():
    text = (REPO / "services" / "orion-body-runtime" / "app" / "cli.py").read_text(encoding="utf-8")
    assert "admit_orion_motion" not in text
    assert "session.admit" not in text
    assert "latch_fitted" not in text


def test_firmware_ttl_clears_pi_command_in_repo():
    ino = (REPO / "firmware" / "orion-body-uno" / "orion_body_uno_rc_pi_v1.ino").read_text(
        encoding="utf-8"
    )
    assert "boot orion-body-uno v1.2" in ino
    assert "clearPiCommand()" in ino
    assert "piDeadlineMs" in ino
    # Expiry path neutrals the Pi command instead of keeping it for later.
    assert "if (!piLive && piDeadlineMs != 0)" in ino
    assert "digitalWrite(PIN_Motor_STBY, HIGH)" in ino


def test_dedupe_drops_oldest_id(tmp_path):
    store = DedupeStore(tmp_path / "dedupe.json")
    for i in range(MAX_COMMAND_IDS + 5):
        store.add(f"cmd-{i}")
    assert len(store) == MAX_COMMAND_IDS
    assert "cmd-0" not in store
    assert f"cmd-{MAX_COMMAND_IDS + 4}" in store
    reloaded = DedupeStore(tmp_path / "dedupe.json")
    assert len(reloaded) == MAX_COMMAND_IDS
    assert "cmd-0" not in reloaded


def test_outbox_keeps_newest_local_rows_and_the_bus_snapshot(tmp_path):
    box = Outbox(tmp_path / "outbox.jsonl")
    box.upsert_pending_bus({"deliver": "bus", "published": False, "event_id": "state-1"})
    for i in range(MAX_LOCAL_ROWS + 5):
        box.append({"deliver": "local", "event_id": f"out-{i}"})
    rows = box.rows()
    local = [row for row in rows if row.get("deliver") == "local"]
    assert len(local) == MAX_LOCAL_ROWS
    assert local[0]["event_id"] == "out-5"
    assert local[-1]["event_id"] == f"out-{MAX_LOCAL_ROWS + 4}"
    assert box.pending_bus()[0]["event_id"] == "state-1"
