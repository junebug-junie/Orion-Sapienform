"""Declared Hermes physical-body Atlas facts (Phase 1).

Decision (architecture v2 §7.1): do **not** add new ``PartKind`` values for MCU,
motor driver, or battery. Those stay as typed facts on existing kinds
(``host`` / ``service`` / ``sensor`` / ``process``) plus a declared inventory
here. New kinds would be a keyword cathedral until a live Atlas consumer needs
them.

Evidence classes stay distinct: declared config ≠ observed serial ≠ human-
confirmed rail measurement (see ``docs/hardware/orion-body-wiring.md``).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EvidenceClass = Literal[
    "declared_config",
    "observed_runtime",
    "human_confirmed_hardware",
    "unverified",
    "not_fitted",
]


class DeclaredPhysicalPartFactV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part_id: str = Field(min_length=1)
    atlas_kind: Literal["host", "service", "sensor", "store", "process", "endpoint"]
    role: str = Field(min_length=1)
    evidence: EvidenceClass
    facts: dict[str, str] = Field(default_factory=dict)


# Inventory from docs/hardware/orion-body-wiring.md (2026-12-05/06). Do not invent
# voltages or fitted sense parts here.
HERMES_DECLARED_PARTS: tuple[DeclaredPhysicalPartFactV1, ...] = (
    DeclaredPhysicalPartFactV1(
        part_id="host:hermes",
        atlas_kind="host",
        role="pi",
        evidence="human_confirmed_hardware",
        facts={
            "model": "Raspberry Pi 4 Model B Rev 1.5",
            "os": "Ubuntu 24.04.5 LTS",
            "tailscale": "100.124.50.72",
        },
    ),
    DeclaredPhysicalPartFactV1(
        part_id="process:orion-body-uno",
        atlas_kind="process",
        role="mcu_firmware",
        evidence="observed_runtime",
        facts={
            "board": "ELEGOO Uno R3",
            "firmware_id": "orion_body_uno_rc_pi_v1",
            # The build the car should run (firmware/orion-body-uno/orion_body_uno_v2/orion_body_proto.h FW_VERSION,
            # pinned by services/orion-body-runtime/tests/test_contract_pins.py). The runtime compares the Uno's
            # hello fw with it and names a mismatch on the uno leaf and on session_opened (Orion round 3, PR #4763).
            "firmware_expected": "v2.0",
            "serial_device": "/dev/ttyUSB0",
            "baud": "115200",
        },
    ),
    DeclaredPhysicalPartFactV1(
        part_id="service:orion-body-runtime",
        atlas_kind="service",
        role="pi_runtime",
        evidence="declared_config",
        facts={
            "path": "services/orion-body-runtime",
            "actor": "orion-body-runtime",
        },
    ),
    DeclaredPhysicalPartFactV1(
        part_id="process:tb6612-drive",
        atlas_kind="process",
        role="motor_driver",
        evidence="declared_config",
        facts={
            "driver": "TB6612",
            "stby_pin": "3",
            "note": "shield silk photo still open in wiring doc §8",
        },
    ),
    DeclaredPhysicalPartFactV1(
        part_id="sensor:camera:hermes-c920",
        atlas_kind="sensor",
        role="camera",
        evidence="human_confirmed_hardware",
        facts={"device": "/dev/video0", "usb": "046d:08e5"},
    ),
    DeclaredPhysicalPartFactV1(
        part_id="sensor:mic:hermes",
        atlas_kind="sensor",
        role="microphone",
        evidence="observed_runtime",
        facts={
            "device": "C920 USB-Audio, ALSA card 1, capture only (pcm0c), 2 ch, 16/24 kHz",
            "fitted": "true",
            "evidence_path": "/proc/asound/card1/stream0",
            "probe": "/proc/asound/card1/stream0 on hermes, 2026-12-08 20:05 UTC",
            "speaker": "separate USB device, sensor:speaker:hermes",
            "speaker_fitted": "true",
            "note": "the 2026-12-05 'not_fitted' came from arecord -l run as user hermes, "
            "which is not in the audio group and so prints 'no soundcards found'; "
            "use /proc/asound, not arecord, as the probe",
        },
    ),
    DeclaredPhysicalPartFactV1(
        part_id="sensor:speaker:hermes",
        atlas_kind="sensor",
        role="speaker",
        evidence="human_confirmed_hardware",
        facts={
            "device": "Jieli Technology USB Composite Device, ALSA card 4, playback only (pcm0p)",
            "fitted": "true",
            "evidence_path": "/proc/asound/card4/stream0",
            "probe": "/proc/asound/card4/stream0 on hermes, 2026-12-12, Playback section",
            "note": "not the Pi headphone jack (card 0) and not HDMI (cards 2 and 3). "
            "Those have no USB stream0. The speech bridge is not built.",
        },
    ),
    DeclaredPhysicalPartFactV1(
        part_id="process:battery-sense",
        atlas_kind="process",
        role="battery_telemetry",
        evidence="not_fitted",
        # Authority for allowance status is issue #4448 + wiring doc §7, not this fact.
        facts={
            "issue": "#4448",
            "authority": "docs/hardware/orion-body-wiring.md#7",
            "exploration_without_telemetry_default": "false",
        },
    ),
    DeclaredPhysicalPartFactV1(
        part_id="process:e-stop-latch",
        atlas_kind="process",
        role="e_stop",
        evidence="not_fitted",
        # Authority for design choice is issue #4449 + wiring doc §5, not this fact.
        facts={
            "issue": "#4449",
            "authority": "docs/hardware/orion-body-wiring.md#5",
            "candidate_cut": "drive_stby_pi_powered",
            "fitted": "false",
        },
    ),
)


def declared_parts_by_role() -> dict[str, DeclaredPhysicalPartFactV1]:
    return {p.role: p for p in HERMES_DECLARED_PARTS}
