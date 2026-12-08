"""When issue #4449 flips the Atlas latch to fitted, state must still build
(no validator crash loop) and must claim E_STOP only from a fresh latched sense."""

from __future__ import annotations

import pytest

import app.body_state as body_state
import orion.body_atlas.physical_body_declared as declared
from app.body_state import BodyTracker
from app.serial_protocol import Telemetry


@pytest.fixture
def fitted(monkeypatch):
    parts = declared.declared_parts_by_role()
    e = parts["e_stop"].model_copy(update={"facts": dict(parts["e_stop"].facts, fitted="true"),
                                           "evidence": "human_confirmed_hardware"})
    patched = dict(parts, e_stop=e)
    monkeypatch.setattr(declared, "declared_parts_by_role", lambda: patched)
    monkeypatch.setattr(body_state, "declared_parts_by_role", lambda: patched)


def _tel(mode: str, estop: str) -> Telemetry:
    return Telemetry(mode=mode, steer=0, throttle=0, left=0, right=0, proto=2, seq=0,
                     session="1a2b3c4d", fault=0, estop=estop, up_ms=1)


def test_latched_claims_estop_with_inhibited_leaf(fitted):
    tr = BodyTracker(port="/dev/ttyUSB0", node="t")
    tr.on_telemetry(_tel("estop", "latched"), wall=1_800_000_000.0, mono=10.0)
    s = tr.snapshot(1_800_000_000.1, 10.1)
    assert (s.control_mode, s.command_owner) == ("E_STOP", "hardware_estop")
    assert s.e_stop.availability == "inhibited"


def test_released_is_observed(fitted):
    tr = BodyTracker(port="/dev/ttyUSB0", node="t")
    tr.on_telemetry(_tel("stop", "ok"), wall=1_800_000_000.0, mono=10.0)
    s = tr.snapshot(1_800_000_000.1, 10.1)
    assert s.e_stop.availability == "observed" and s.control_mode == "SAFE_IDLE"


def test_fitted_but_firmware_sense_off_is_unknown(fitted):
    tr = BodyTracker(port="/dev/ttyUSB0", node="t")
    tr.on_telemetry(_tel("stop", "nf"), wall=1_800_000_000.0, mono=10.0)
    assert tr.snapshot(1_800_000_000.1, 10.1).e_stop.availability == "unknown"


def test_not_fitted_today_never_claims_estop():
    tr = BodyTracker(port="/dev/ttyUSB0", node="t")
    tr.on_telemetry(_tel("estop", "latched"), wall=1_800_000_000.0, mono=10.0)
    s = tr.snapshot(1_800_000_000.1, 10.1)
    assert s.control_mode != "E_STOP" and s.e_stop.availability == "not_fitted"
