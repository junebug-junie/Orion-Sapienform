"""Listen-loop owner: freshness, mirror file, outbox, optional bus publish.

Orion motion is not started here. ``admit`` exists so a later Cortex path has
one door, and tests prove that door does not replay. ``listen`` only observes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.bus_publish import PHYSICAL_BODY_STATE_CHANNEL, publish_message
from app.dedupe import DedupeStore
from app.outbox import Outbox
from app.safety import AdmitDecision, SerialMotionGuard, admit_orion_motion
from app.serial_protocol import BootBanner, Telemetry
from app.state_build import build_body_state
from app.state_mirror import write_mirror
from orion.schemas.physical_body import PhysicalBodyCommandV1, PhysicalBodyOutcomeV1

_EMIT_INTERVAL_S = 1.0


class BodySession:
    def __init__(
        self,
        *,
        clock,
        outbox: Outbox,
        dedupe: DedupeStore,
        mirror_path: Path,
        bus_url: str,
        publish_enabled: bool,
    ) -> None:
        self.clock = clock
        self.outbox = outbox
        self.dedupe = dedupe
        self.mirror_path = mirror_path
        self.bus_url = bus_url
        self.publish_enabled = publish_enabled
        self.supervisor = SerialMotionGuard()
        self.telemetry: Telemetry | None = None
        self.telemetry_at: datetime | None = None
        self.boot_version: str | None = None
        self.session_id = "no-boot"
        self.seq = 0
        self.firmware_fault = False
        self._last_sig: tuple | None = None
        self._last_emit_s = 0.0
        self._announced = False
        self.link_open = True

    @classmethod
    def from_env(cls, clock=time.time) -> BodySession:
        home = Path.home() / ".orion"

        def pick(name: str, default: Path) -> Path:
            raw = os.environ.get(name, "").strip()
            return Path(raw).expanduser() if raw else default

        publish_flag = os.environ.get("ORION_BODY_PUBLISH", "1").strip()
        return cls(
            clock=clock,
            outbox=Outbox(pick("ORION_BODY_OUTBOX", home / "body_outbox.jsonl")),
            dedupe=DedupeStore(pick("ORION_BODY_DEDUPE", home / "body_command_dedupe.json")),
            mirror_path=pick("ORION_BODY_STATE_MIRROR", home / "physical_body_state.json"),
            bus_url=os.environ.get("ORION_BUS_URL", "").strip(),
            publish_enabled=publish_flag != "0",
        )

    def now(self) -> datetime:
        return datetime.fromtimestamp(float(self.clock()), tz=timezone.utc)

    def observe(self, parsed: object) -> None:
        try:
            self._observe(parsed)
        except Exception as exc:  # noqa: BLE001 — listen must survive a bad snapshot
            print(f"body-runtime state observe failed: {exc}", file=sys.stderr, flush=True)

    def _observe(self, parsed: object) -> None:
        if parsed is None:
            return
        if isinstance(parsed, BootBanner):
            self.boot_version = parsed.version
            self.session_id = f"boot-{parsed.version}-{int(self.clock())}"
            return
        if isinstance(parsed, str) and parsed.startswith("err"):
            self.firmware_fault = True
            self._maybe_emit(force=True)
            return
        if isinstance(parsed, Telemetry):
            self.telemetry = parsed
            self.telemetry_at = self.now()
            self.seq += 1
            self.firmware_fault = False
            self._maybe_emit(force=False)

    def poll(self) -> None:
        """Call on serial idle so a quiet port becomes stale, then unreachable."""

        try:
            self._maybe_emit(force=False)
            self._expire_pending()
        except Exception as exc:  # noqa: BLE001
            print(f"body-runtime state poll failed: {exc}", file=sys.stderr, flush=True)

    def on_serial_closed(self) -> None:
        self.link_open = False
        self.supervisor.disconnect()

    def mark_link_dead(self) -> None:
        """The fd died. Age the last line so the mirror cannot stay observed."""

        self.link_open = False
        self.supervisor.disconnect()
        if self.telemetry is not None:
            self.telemetry_at = self.now() - timedelta(seconds=10)
        self._last_sig = None
        self._maybe_emit(force=True)

    def admit(
        self,
        command: PhysicalBodyCommandV1,
        *,
        network_up: bool,
        autonomous: bool = False,
    ) -> AdmitDecision:
        """One door for Orion motion. Listen does not call this.

        Accepted ids are stored before the bytes are returned. A second call
        with the same id is a replay and returns no motor line. A closed
        serial link refuses even if the mirror file still says observed.
        The latch check inside ``admit_orion_motion`` reads Atlas only.
        """

        if not self.link_open:
            decision = AdmitDecision("rejected", "serial_closed", b"")
            self._record_outcome(command, decision)
            return decision
        serial_avail = "unknown"
        firmware_mode = "none"
        if self.mirror_path.exists():
            try:
                payload = json.loads(self.mirror_path.read_text(encoding="utf-8"))
                serial_avail = str((payload.get("serial") or {}).get("availability") or "unknown")
                firmware_mode = str((payload.get("provenance") or {}).get("firmware_mode") or "none")
            except (OSError, json.JSONDecodeError):
                serial_avail = "unknown"
        decision = admit_orion_motion(
            command,
            now=self.now(),
            network_up=network_up,
            dedupe_ids=set(self.dedupe.ids),
            serial_availability=serial_avail,
            firmware_mode=firmware_mode,
            autonomous=autonomous,
        )
        if decision.status == "accepted" and decision.serial_bytes:
            self.dedupe.add(command.command_id)
            deadline = float(self.clock()) + (command.ttl_ms / 1000.0)
            self.supervisor.note_sent(decision.serial_bytes, deadline_s=deadline)
        self._record_outcome(command, decision)
        return decision

    def _expire_pending(self) -> None:
        stop = self.supervisor.take_expiry_stop(float(self.clock()))
        if stop:
            # Expiry asks for a local stop. The caller that owns the fd
            # (listen) does not send Orion ``m`` lines. Recording the stop
            # here keeps the trace; the Uno TTL is what actually neutrals
            # the motors on the flashed sketch.
            self.outbox.append(
                {
                    "deliver": "local",
                    "published": True,
                    "event_id": f"expire-{int(self.clock() * 1000)}",
                    "kind": "local_stop",
                    "payload": {"bytes": "stop"},
                }
            )

    def _record_outcome(self, command: PhysicalBodyCommandV1, decision: AdmitDecision) -> None:
        outcome = PhysicalBodyOutcomeV1(
            action_id=command.action_id,
            command_id=command.command_id,
            correlation_id=command.correlation_id,
            status=decision.status,  # type: ignore[arg-type]
            reason=decision.reason,
            observed_at=self.now(),
        )
        self.outbox.append(
            {
                "deliver": "local",
                "published": True,
                "event_id": f"outcome-{command.command_id}-{decision.reason}",
                "kind": outcome.kind,
                "payload": outcome.model_dump(mode="json"),
            }
        )

    def _signature(self, state) -> tuple:
        motor = state.motor_driver.value
        motor_key = json.dumps(motor, sort_keys=True) if isinstance(motor, dict) else ""
        return (
            state.control_mode,
            state.command_owner,
            state.serial.availability,
            state.e_stop.availability,
            state.battery.availability,
            motor_key,
            state.provenance.get("firmware_mode", ""),
            state.provenance.get("boot_banner", ""),
            "1" if self.firmware_fault else "0",
        )

    def _maybe_emit(self, *, force: bool) -> None:
        now_s = float(self.clock())
        now = self.now()
        state = build_body_state(
            now=now,
            telemetry=self.telemetry,
            telemetry_at=self.telemetry_at,
            boot_version=self.boot_version,
            session_id=self.session_id,
            telemetry_seq=self.seq,
            firmware_fault=self.firmware_fault,
        )
        sig = self._signature(state)
        due = (now_s - self._last_emit_s) >= _EMIT_INTERVAL_S
        if not force and self._last_sig == sig and not due:
            return
        if not force and self._last_sig == sig and self.telemetry is None and self._last_emit_s:
            # Never-heard stays one "unknown" row. A port we have heard keeps
            # publishing the same bucket (including unreachable) about once a
            # second, so a reader that joins late still sees the current fact
            # while this process is up. A restart that cannot open the port
            # does not publish; the file from the last process stays.
            return
        self._last_sig = sig
        self._last_emit_s = now_s
        write_mirror(self.mirror_path, state)
        payload = state.model_dump(mode="json")
        self.outbox.upsert_pending_bus(
            {
                "deliver": "bus",
                "published": False,
                "event_id": state.event_id,
                "channel": PHYSICAL_BODY_STATE_CHANNEL,
                "kind": state.kind,
                "payload": payload,
            }
        )
        if not self._announced:
            bus = "on" if self.bus_url and self.publish_enabled else "off"
            print(
                f"body-runtime state mirror={self.mirror_path} bus={bus}",
                file=sys.stderr,
                flush=True,
            )
            self._announced = True
        if self.bus_url and self.publish_enabled:
            self.outbox.flush_bus(
                lambda channel, body: publish_message(self.bus_url, channel, body)
            )
