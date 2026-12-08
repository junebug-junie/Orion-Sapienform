"""Body car traverse acts, pure (spec 2026-12-08-body-car-phase4-experience-spec.md section 4.4).

The DB path (open -> resolve -> close, SHADOW on/off) is services/orion-sql-writer/tests/test_body_traverse_act_integration.py.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from orion.grammar.acts import act_opened_event, stable_act_id
from orion.grammar.body_acts import (
    MOTION_WITNESSED_SIGNAL,
    MOTOR_APPLIED_SIGNAL,
    TRAVERSE_ACTOR,
    action_id_of,
    body_act_outcome,
    build_traverse_act,
)
from orion.grammar.promise_acts import is_void_note

REPO = Path(__file__).resolve().parents[3]
H = datetime(2026, 12, 8, 12, 2, tzinfo=timezone.utc)
BEFORE, AFTER = H - timedelta(seconds=60), H + timedelta(seconds=1)


def _row(status, *, reason="r", applied=(40, 40), requested=(40, 40), motion=None, witness=None):
    return {"status": status, "reason": reason, "requested": {"left": requested[0], "right": requested[1]},
            "applied": {"left": applied[0], "right": applied[1]} if applied else {},
            "motion_observed": motion, "witness_reason": witness, "ended_at": H - timedelta(seconds=100)}


def _grade(signal, row, now=BEFORE):
    return body_act_outcome(signal, row, horizon_at=H, now=now)


def test_the_act_is_keyed_by_action_id_under_one_actor():
    act = build_traverse_act("orion-a1")
    assert act.actor == "orion-body-runtime" and act.verb == "traverse"
    assert act.act_id == stable_act_id("orion-body-runtime", "traverse", "orion-a1")
    assert action_id_of(act.object_ref) == "orion-a1"
    assert act.expect.signal_id == "motor_applied"
    witness = build_traverse_act("orion-a1", signal_id=MOTION_WITNESSED_SIGNAL)
    assert witness.act_id != act.act_id and action_id_of(witness.object_ref) == "orion-a1"
    with pytest.raises(ValueError):
        build_traverse_act("orion-a1", signal_id="juniper_replied")


def test_motor_applied_grades():
    assert _grade(MOTOR_APPLIED_SIGNAL, _row("completed")).value == 1.0
    assert _grade(MOTOR_APPLIED_SIGNAL, _row("completed", applied=(40, 0))).value == 0.0
    refused = _grade(MOTOR_APPLIED_SIGNAL, _row("rejected", reason="gate:link_not_ready", applied=None))
    assert refused.value == 0.0 and not is_void_note(refused.note)
    assert _grade(MOTOR_APPLIED_SIGNAL, _row("failed", reason="no_ack_from_uno", applied=None)).value == 0.0
    assert _grade(MOTOR_APPLIED_SIGNAL, _row("timeout", applied=None)).value == 0.0


@pytest.mark.parametrize("status,reason", [
    ("stopped_by_safety", "uno reports estop"), ("interrupted_manual_takeover", "rc sticks took over"),
    ("unknown", "store lost"), ("failed", "serial_disconnect: gone"), ("failed", "uno_rebooted"),
    ("failed", "uno_session_changed"),
])
def test_cut_drives_are_censored_never_a_zero(status, reason):
    out = _grade(MOTOR_APPLIED_SIGNAL, _row(status, reason=reason, applied=None))
    assert out is not None and is_void_note(out.note)


def test_no_row_waits_then_censors_at_the_horizon():
    assert _grade(MOTOR_APPLIED_SIGNAL, None) is None
    assert _grade(MOTOR_APPLIED_SIGNAL, _row("applied")) is None  # not terminal yet
    out = _grade(MOTOR_APPLIED_SIGNAL, None, now=AFTER)
    assert is_void_note(out.note) and out.observed_at == H


def test_motion_witnessed_needs_a_valid_witness():
    seen = _grade(MOTION_WITNESSED_SIGNAL, _row("completed", motion=True, witness="witnessed"))
    assert seen.value == 1.0 and seen.source == "resolver"
    stuck = _grade(MOTION_WITNESSED_SIGNAL, _row("completed", motion=False, witness="witnessed"))
    assert stuck.value == 0.0 and not is_void_note(stuck.note)
    # No witness verdict: wait for a late pair, then censor. A completed drive is never motion.
    assert _grade(MOTION_WITNESSED_SIGNAL, _row("completed", witness="policy_off")) is None
    assert is_void_note(_grade(MOTION_WITNESSED_SIGNAL, _row("completed", witness="device_down"), now=AFTER).note)
    assert is_void_note(_grade(MOTION_WITNESSED_SIGNAL, _row("completed"), now=AFTER).note)


def test_c_the_producer_catalog_names_orion_body_runtime():
    # The static scan (tests/test_grammar_event_producer_catalog.py) sees acts._provenance's literal branch; the
    # channel lists the producer; the open event carries it.
    ev = act_opened_event(build_traverse_act("orion-a1"), source_service=TRAVERSE_ACTOR, source_component="test")
    assert ev.provenance.source_service == "orion-body-runtime"
    doc = yaml.safe_load((REPO / "orion" / "bus" / "channels.yaml").read_text())
    entry = next(c for c in doc["channels"] if c.get("name") == "orion:grammar:event")
    assert "orion-body-runtime" in entry["producer_services"]


def test_workspace_binding_names_world_body():
    from orion.grammar.act_ledger import ACT_ANSWERS_WORKSPACE_REFS

    assert ACT_ANSWERS_WORKSPACE_REFS["orion-body-runtime"] == ("world:body",)


def test_shadow_flag_ships_off():
    from orion.grammar import act_ledger

    assert act_ledger._BODY_TRAVERSE_POSTERIOR_ENABLED is False
    env = (REPO / "services" / "orion-sql-writer" / ".env_example").read_text()
    assert "ORION_BODY_TRAVERSE_POSTERIOR=0" in env
