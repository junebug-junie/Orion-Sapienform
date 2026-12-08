"""Pins between numbers and facts that would otherwise drift apart silently."""

from __future__ import annotations

import re
from pathlib import Path

from app import body_state, motion_gate, runtime
from orion.body_atlas.physical_body_declared import declared_parts_by_role
from orion.embodiment import physical_body_freshness as fr

REPO = Path(__file__).resolve().parents[3]
INO = REPO / "firmware" / "orion-body-uno" / "orion_body_uno_v2" / "orion_body_uno_v2.ino"


def test_estop_define_matches_atlas_fitted():
    """Wiring the latch means flipping BOTH in one change: the firmware sense
    define and the declared Atlas fitted fact. Either alone fails here."""
    m = re.search(r"^#define ESTOP_SENSE_FITTED (\d)$", INO.read_text(), re.M)
    assert m, "ESTOP_SENSE_FITTED define missing"
    fw_fitted = m.group(1) == "1"
    atlas_fitted = declared_parts_by_role()["e_stop"].facts.get("fitted") == "true"
    assert fw_fitted == atlas_fitted


def test_reader_live_window_covers_two_idle_heartbeats():
    assert fr.LIVE_MAX_AGE_S >= 2 * runtime.IDLE_HEARTBEAT_S
    assert fr.UNREACHABLE_AGE_S > fr.LIVE_MAX_AGE_S


def test_motion_gate_is_stricter_than_perception():
    """The gate needs fresher telemetry to move than the uno leaf needs to read
    'observed'. A gate refusal for telemetry_stale with uno=observed is normal:
    the leaf answers 'can I see the Uno', the gate 'may I drive now'."""
    assert motion_gate.TELEMETRY_FRESH_S <= body_state.UNO_FRESH_S


def test_atlas_firmware_id_names_a_sketch_in_repo():
    fw = declared_parts_by_role()["mcu_firmware"].facts["firmware_id"]
    base = REPO / "firmware" / "orion-body-uno"
    assert (base / f"{fw}.ino").exists() or (base / fw / f"{fw}.ino").exists(), fw
