"""Body car traverse acts are SHADOW: they never enter Orion's track record (Orion's review of PR #4941, question 4).

motor_applied closes 1 when the Uno acknowledged the setpoint it latched. That is the command path reporting on
itself, not evidence of motion. motion_witnessed closes void until the camera witness is live. Until the SHADOW
rule lifts (ORION_BODY_TRAVERSE_POSTERIOR, orion/grammar/act_ledger.py), neither is a bet.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.grammar import act_ledger
from orion.grammar.body_act_build import MOTION_WITNESSED_SIGNAL, MOTOR_APPLIED_SIGNAL, TRAVERSE_ACTOR, TRAVERSE_VERB
from orion.self_monitor import adapters

T0 = datetime(2026, 12, 10, 2, 0, tzinfo=timezone.utc)


def _row(signal: str, value: float, *, actor: str = TRAVERSE_ACTOR, verb: str = TRAVERSE_VERB, note: str = "") -> dict:
    return {"act_id": "act-1", "actor": actor, "verb": verb, "object_ref": "embodied_action:orion-abc",
            "signal_id": signal, "predicted": 0.9, "opened_at": T0, "closed_at": T0 + timedelta(seconds=3),
            "outcome_value": value, "outcome_source": "resolver", "outcome_note": note}


def test_a_closed_traverse_act_is_not_a_bet_in_the_track_record():
    assert adapters.grammar_act(_row(MOTOR_APPLIED_SIGNAL, 1.0)) is None, "a win here would be an echo"
    assert adapters.grammar_act(_row(MOTOR_APPLIED_SIGNAL, 0.0)) is None
    assert adapters.grammar_act(_row(MOTION_WITNESSED_SIGNAL, 1.0)) is None


def test_the_exclusion_is_only_the_body_cars_traverse():
    """The same row from another doer is still a bet, so the rule cannot swallow a neighbour."""
    other = adapters.grammar_act(_row(MOTOR_APPLIED_SIGNAL, 1.0, actor="some.other.doer"))
    assert other is not None and not isinstance(other, adapters.Masked)


def test_the_ledger_shadow_switch_is_still_off_so_the_two_rules_agree():
    """If someone turns the ledger's SHADOW rule on by default, this fails and points at the adapter line."""
    assert act_ledger.body_traverse_posterior_enabled() is False
