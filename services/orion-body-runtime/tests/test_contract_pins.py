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


def test_atlas_firmware_expected_matches_the_v2_sketch_version():
    """Bumping FW_VERSION means bumping the declared Atlas firmware_expected in the same change."""
    proto = REPO / "firmware" / "orion-body-uno" / "orion_body_uno_v2" / "orion_body_proto.h"
    m = re.search(r'FW_VERSION\[\] = "([^"]+)"', proto.read_text())
    assert m, "FW_VERSION missing"
    assert declared_parts_by_role()["mcu_firmware"].facts["firmware_expected"] == m.group(1)


def test_firmware_drift_reason():
    assert body_state.firmware_drift("v2.1", "v2.1") is None
    assert body_state.firmware_drift("v2.0", "v2.1") == "firmware v2.0 differs from expected v2.1"
    assert body_state.firmware_drift("v2.0", "v2.0") is None
    assert body_state.firmware_drift(None, "v2.0") is None
    assert body_state.firmware_drift("v1.2", None) is None
    assert body_state.firmware_drift("v1.2", "v2.0") == "firmware v1.2 differs from expected v2.0"


def test_atlas_firmware_id_names_a_sketch_in_repo():
    fw = declared_parts_by_role()["mcu_firmware"].facts["firmware_id"]
    base = REPO / "firmware" / "orion-body-uno"
    assert (base / f"{fw}.ino").exists() or (base / fw / f"{fw}.ino").exists(), fw


# ------------------------------------------------------------------ Phase 6 pins
def test_takeover_window_outlasts_retinas_after_frame_wait():
    """Spec 6.1: the 3 s window is longer than Retina's after-frame wait, so an Orion move's after frame
    is never taken during an RC drive that does not count as a takeover. Retina owns the two numbers."""
    from app import session

    ring = (REPO / "services" / "orion-vision-retina" / "app" / "body_ring.py").read_text()
    delay = float(re.search(r"^AFTER_DELAY_S = ([0-9.]+)", ring, re.M).group(1))
    wait = float(re.search(r"^AFTER_WAIT_S = ([0-9.]+)", ring, re.M).group(1))
    assert session.TAKEOVER_WINDOW_S > delay + wait
    assert session.MIN_GAP_S >= session.TAKEOVER_WINDOW_S, "no Orion move starts inside an RC drive's after window"


def test_trace_cap_fits_the_schema_at_the_uno_telemetry_rate():
    """30 s at about 14-21 Hz. The sample cap (schema max_length) is the backstop when the rate is higher."""
    from app import session
    from orion.schemas.physical_body import APPLIED_TRACE_MAX_SAMPLES

    assert session.DEMO_TRACE_CAP_S == 30.0
    assert session.DEMO_TRACE_CAP_S * 14 < APPLIED_TRACE_MAX_SAMPLES


def test_change_kinds_include_session_ended_and_priority_lists_every_kind():
    from typing import get_args

    from orion.schemas.physical_body import CHANGE_KIND_PRIORITY, ChangeKind

    assert "session_ended" in get_args(ChangeKind)
    assert set(CHANGE_KIND_PRIORITY) == set(get_args(ChangeKind))


def test_orion_request_age_and_lease_words():
    from app import session

    assert session.REQUEST_MAX_AGE_S == 5.0 and session.RC_PROOF_WINDOW_S == 60.0
    assert {session.ended_refusal_word(r) for r in session.ENDED_REASONS} == {
        "lease_ended", "lease_expired", "lease_moves_used"}
    assert session.ended_refusal_word("expired") == "lease_expired"
    assert session.ended_refusal_word("moves_used") == "lease_moves_used"


PHASE6_ENV = {"ORION_BODY_ORION_COMMAND_ENABLED": "1", "ORION_BODY_SESSION_MAX_MIN": "30",
              "ORION_BODY_SESSION_MAX_MOVES": "20", "ORION_BODY_SESSION_IDLE_S": "600",
              "ORION_BODY_RC_FRESH_S": "600"}


def test_phase6_env_keys_are_in_every_config_surface_with_the_code_defaults():
    """.env_example, docker-compose.yml, README and SessionConfig must agree (env parity). The flag ships ON."""
    from app.session import SessionConfig

    service = REPO / "services" / "orion-body-runtime"
    example = dict(line.split("=", 1) for line in (service / ".env_example").read_text().splitlines()
                   if line and not line.startswith("#") and "=" in line)
    compose = (service / "docker-compose.yml").read_text()
    readme = (service / "README.md").read_text()
    for key, default in PHASE6_ENV.items():
        assert example.get(key) == default, key
        assert f"{key}: ${{{key}:-{default}}}" in compose, key
        assert key in readme, key
    # Free roam ships on, in every surface.
    from app.roam import RoamConfig

    assert example.get("ORION_BODY_ROAM_ENABLED") == "1"
    assert "ORION_BODY_ROAM_ENABLED: ${ORION_BODY_ROAM_ENABLED:-1}" in compose
    assert "ORION_BODY_ROAM_ENABLED" in readme
    assert RoamConfig.from_env(example).enabled is True and RoamConfig().enabled is True
    assert SessionConfig.from_env(example, log=lambda m: None) == SessionConfig()
    assert SessionConfig() == SessionConfig(enabled=True, max_minutes=30, max_moves=20, idle_s=600.0, rc_fresh_s=600.0)
