#!/usr/bin/env python3
"""Replay a short serial transcript through the body session.

Proves, without a Uno or a bus:
- a fresh stop line is observed, and battery / E_STOP stay not_fitted
- a quiet port becomes unreachable
- a repeated command and a dropped link do not yield motor bytes
- local stop still returns a stop line

Exit 0 prints one ok line. This does not publish to Redis.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SERVICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SERVICE))

from app.safety import SerialMotionGuard  # noqa: E402
from app.serial_protocol import format_motor, format_stop, parse_line  # noqa: E402
from app.session import BodySession  # noqa: E402
from orion.schemas.physical_body import PhysicalBodyCommandV1  # noqa: E402


class Clock:
    def __init__(self) -> None:
        self.t = 1_700_000_000.0

    def __call__(self) -> float:
        return self.t


def main() -> int:
    os.environ["ORION_BUS_URL"] = ""
    os.environ["ORION_BODY_PUBLISH"] = "0"
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        os.environ["ORION_BODY_OUTBOX"] = str(root / "outbox.jsonl")
        os.environ["ORION_BODY_DEDUPE"] = str(root / "dedupe.json")
        os.environ["ORION_BODY_STATE_MIRROR"] = str(root / "state.json")
        clock = Clock()
        session = BodySession.from_env(clock=clock)
        session.observe(parse_line("boot orion-body-uno v1.2"))
        session.observe(parse_line("mode=stop steer=0 throttle=0 left=0 right=0"))
        state = json.loads((root / "state.json").read_text(encoding="utf-8"))
        if state["serial"]["availability"] != "observed":
            raise SystemExit(f"expected observed serial, got {state['serial']}")
        if state["e_stop"]["availability"] != "not_fitted":
            raise SystemExit(f"e_stop must stay not_fitted, got {state['e_stop']}")
        if state["battery"]["availability"] != "not_fitted":
            raise SystemExit(f"battery must stay not_fitted, got {state['battery']}")
        if state["command_owner"] != "none" or state["control_mode"] != "SAFE_IDLE":
            raise SystemExit(f"stop line invented an owner: {state['control_mode']} {state['command_owner']}")

        issued = datetime.fromtimestamp(clock.t, tz=timezone.utc)
        command = PhysicalBodyCommandV1(
            action_id="eval-act",
            command_id="eval-cmd",
            correlation_id="eval-corr",
            left_speed=40,
            right_speed=40,
            ttl_ms=200,
            issued_at=issued,
        )
        import app.safety as safety

        real_latch = safety.e_stop_latch_fitted
        safety.e_stop_latch_fitted = lambda: True
        try:
            first = session.admit(command, network_up=True)
            if first.serial_bytes != format_motor(40, 40, 200):
                raise SystemExit(f"simulated latch did not admit once: {first.reason}")
            again = session.admit(command, network_up=True)
            if again.reason != "replayed_command_id" or again.serial_bytes:
                raise SystemExit(f"replay was not refused: {again.reason} {again.serial_bytes!r}")
        finally:
            safety.e_stop_latch_fitted = real_latch

        session.on_serial_closed()
        dropped = session.admit(
            PhysicalBodyCommandV1(
                action_id="eval-act",
                command_id="eval-drop",
                correlation_id="eval-corr",
                left_speed=40,
                right_speed=40,
                ttl_ms=200,
                issued_at=issued,
            ),
            network_up=True,
        )
        if dropped.serial_bytes or dropped.reason != "serial_closed":
            raise SystemExit(f"closed link did not refuse: {dropped.reason}")

        clock.t += 4.0
        # A new session still ages a quiet port. The closed one no longer polls.
        session2 = BodySession.from_env(clock=clock)
        session2.observe(parse_line("mode=stop steer=0 throttle=0 left=0 right=0"))
        clock.t += 4.0
        session2.poll()
        aged = json.loads((root / "state.json").read_text(encoding="utf-8"))
        if aged["serial"]["availability"] != "unreachable":
            raise SystemExit(f"quiet port should be unreachable, got {aged['serial']['availability']}")
        if aged["e_stop"]["availability"] != "not_fitted":
            raise SystemExit("aged snapshot claimed an E_STOP latch")

        guard = SerialMotionGuard()
        sent = format_motor(40, 40, 200)
        guard.note_sent(sent, deadline_s=clock.t + 1)
        guard.disconnect()
        if guard.bytes_after_reconnect() != b"":
            raise SystemExit("reconnect replayed a motor line")
        if guard.local_stop() != format_stop():
            raise SystemExit("local stop was blocked")

    print("replay_safety_eval ok: not_fitted held, quiet port unreachable, replay/disconnect produced no motion")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
