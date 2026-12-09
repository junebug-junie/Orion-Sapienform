"""Declared Hermes Atlas facts stay honest about not_fitted parts."""

from __future__ import annotations

from orion.body_atlas.physical_body_declared import (
    HERMES_DECLARED_PARTS,
    declared_parts_by_role,
)


def test_no_new_part_kinds_smuggled_in() -> None:
    allowed = {"host", "service", "sensor", "store", "process", "endpoint"}
    for part in HERMES_DECLARED_PARTS:
        assert part.atlas_kind in allowed


def test_battery_and_estop_are_not_fitted() -> None:
    by_role = declared_parts_by_role()
    assert by_role["battery_telemetry"].evidence == "not_fitted"
    assert by_role["e_stop"].evidence == "not_fitted"
    assert "voltage" not in by_role["battery_telemetry"].facts
    # Decision status lives on the issue + wiring doc, not pinned here.
    assert by_role["battery_telemetry"].facts["issue"] == "#4448"
    assert by_role["e_stop"].facts["issue"] == "#4449"
    assert by_role["e_stop"].facts["fitted"] == "false"
    assert by_role["e_stop"].facts["candidate_cut"] == "drive_stby_pi_powered"


def test_pi_and_runtime_are_declared() -> None:
    by_role = declared_parts_by_role()
    assert by_role["pi"].part_id == "host:hermes"
    assert by_role["pi_runtime"].part_id == "service:orion-body-runtime"


def test_mic_is_fitted_from_proc_asound_and_speaker_is_not() -> None:
    # C920 capture device on ALSA card 1 (Phase 3 spec, D1). The probe is
    # /proc/asound, never arecord (user hermes is not in the audio group).
    mic = declared_parts_by_role()["microphone"]
    assert mic.part_id == "sensor:mic:hermes"
    assert mic.facts["fitted"] == "true"
    assert mic.facts["evidence_path"] == "/proc/asound/card1/stream0"
    assert mic.facts["speaker_fitted"] == "false"
