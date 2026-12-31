"""Body car traverse acts, pure (spec 2026-12-08-body-car-phase4-experience-spec.md section 4.4; Phase 6 censor
rules, spec 2026-12-09-body-car-phase6-command-mode-spec.md section 6.3 and acceptance checks 4 and 5).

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


@pytest.mark.parametrize("status,reason", [
    ("interrupted_manual_takeover", "rc sticks took over"), ("stopped_by_safety", "uno reports estop"),
    ("unknown", "store lost"), ("failed", "serial_disconnect: gone"), ("failed", "uno_session_changed"),
])
@pytest.mark.parametrize("motion", [True, False])
def test_a_cut_drive_censors_the_witness_act_too_whatever_the_camera_saw(status, reason, motion):
    """Phase 6 acceptance check 4 (RC wins: the act closes censored) and "power loss never writes a false 0".
    When RC takes over, the camera pair shows the car moving under Juniper's sticks: that is not Orion's motion,
    so it must not grade the witness act 1. A link loss with a "no motion" pair must not grade it 0. Before
    Phase 6 the witness verdict was read first and both graded."""
    row = _row(status, reason=reason, applied=None, motion=motion, witness="witnessed")
    for signal in (MOTOR_APPLIED_SIGNAL, MOTION_WITNESSED_SIGNAL):
        out = _grade(signal, row)
        assert out is not None and is_void_note(out.note), (signal, out)
        assert out.source == "expired"


def test_an_admission_refusal_is_censored_never_a_failed_traverse():
    """Phase 6 spec 6.3: a refusal before the gate has no act (the Pi attaches none, sql-writer opens none). If
    one ever had, it closes censored: the Pi never tried, so a 0 on motor_applied would be a false failure."""
    from orion.schemas.physical_body import ADMISSION_REASON_PREFIX

    for word in ("too_soon", "rc_proof_stale", "lease_ended", "lease_moves_used", "effort_not_allowed"):
        row = _row("rejected", reason=f"{ADMISSION_REASON_PREFIX}{word}", applied=None)
        for signal in (MOTOR_APPLIED_SIGNAL, MOTION_WITNESSED_SIGNAL):
            out = _grade(signal, row)
            assert out is not None and is_void_note(out.note) and "body_not_admitted" in out.note
    # A gate refusal and a Uno NAK are the body saying no to a real try: still a graded 0 (Phase 4 rule kept).
    for reason in ("gate:link_not_ready", "uno_nak:range"):
        out = _grade(MOTOR_APPLIED_SIGNAL, _row("rejected", reason=reason, applied=None))
        assert out.value == 0.0 and not is_void_note(out.note)


def test_an_uncut_drive_still_grades_the_witness_act_from_the_camera():
    """The censor rule is only for cuts: a completed, failed (no ack) or timed-out move keeps its witness grade."""
    assert _grade(MOTION_WITNESSED_SIGNAL, _row("completed", motion=True, witness="witnessed")).value == 1.0
    stuck = _grade(MOTION_WITNESSED_SIGNAL, _row("timeout", applied=None, motion=False, witness="witnessed"))
    assert stuck.value == 0.0 and not is_void_note(stuck.note)
    # Uncalibrated (issue #4744): no verdict, so the act waits and then closes censored. Never a 0.
    assert _grade(MOTION_WITNESSED_SIGNAL, _row("completed", witness="uncalibrated")) is None
    late = _grade(MOTION_WITNESSED_SIGNAL, _row("completed", witness="uncalibrated"), now=AFTER)
    assert is_void_note(late.note) and "uncalibrated" in late.note


def test_both_acts_of_one_move_have_the_locked_ids():
    """Phase 6 acceptance check 5: act_id = stable_act_id(orion-body-runtime, traverse, <key>)."""
    from orion.grammar.body_acts import build_traverse_acts

    motor, witness = build_traverse_acts("orion-a1")
    assert motor.act_id == stable_act_id("orion-body-runtime", "traverse", "orion-a1")
    assert witness.act_id == stable_act_id("orion-body-runtime", "traverse", "orion-a1:motion_witnessed")
    assert (motor.expect.signal_id, witness.expect.signal_id) == ("motor_applied", "motion_witnessed")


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


def test_a_traverse_close_writes_the_acted_verdict_only_from_a_graded_witness_and_only_after_shadow_lifts():
    """Orion's review of PR #4941, round 2, question 4. The body car is bound to world:body, and the close path
    wrote Orion's acted verdict for any bound act: shadow, void, and the motor echo included."""
    from orion.grammar import act_ledger
    from orion.grammar.body_acts import build_traverse_acts

    motor, witness = build_traverse_acts("orion-move-9")
    may = act_ledger.act_may_answer_loop
    try:
        act_ledger.configure_body_traverse_posterior(False)
        assert not may(motor, "applied == requested") and not may(witness, "witnessed"), "SHADOW: nothing counts"
        act_ledger.configure_body_traverse_posterior(True)
        assert not may(motor, "applied == requested"), "the Uno echoing its own setpoint is never 'acted'"
        assert not may(witness, "void:body_unwitnessed"), "a censored close is not evidence"
        assert may(witness, "witnessed"), "a graded camera witness is the one traverse close that counts"
    finally:
        act_ledger.configure_body_traverse_posterior(False)


def test_other_actors_loop_verdicts_are_unchanged_by_the_body_rule():
    from orion.grammar import act_ledger
    from orion.grammar.acts import build_act

    reply = build_act(actor="hub.chat_reply", verb="say", key="turn-1", signal_id="juniper_answered",
                      horizon_sec=60.0, basis="test")
    assert act_ledger.act_may_answer_loop(reply, None) and act_ledger.act_may_answer_loop(reply, "void:x")


def test_shadow_flag_ships_off():
    from orion.grammar import act_ledger

    assert act_ledger._BODY_TRAVERSE_POSTERIOR_ENABLED is False
    env = (REPO / "services" / "orion-sql-writer" / ".env_example").read_text()
    assert "ORION_BODY_TRAVERSE_POSTERIOR=0" in env
