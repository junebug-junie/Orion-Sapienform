"""Issue #4693: on an emergence turn the motor is offered (never told) to keep a want with `dig want`.

Chosen from the stance flag invites_emergence only. The self-report door includes the dig kit, so the offer is on that turn too.
"""
from __future__ import annotations

import pytest

from orion.harness.operator_brief import HARNESS_EMERGENCE_KEEP_WANT, harness_motor_instruction
from orion.harness.tests.fixtures import make_thought
from orion.schemas.thought import StanceHarnessSliceV1


def _thought(*, regime: str, task_mode: str, self_check: bool = False, emergence: bool = False):
    return make_thought(stance_harness_slice=StanceHarnessSliceV1(
        task_mode=task_mode, conversation_frame="technical", interaction_regime=regime, answer_strategy="direct",
        needs_self_model_check=self_check, invites_emergence=emergence))


@pytest.mark.parametrize("regime,task_mode", [("relational", "reflective_dialogue"), ("instrumental", "technical_help")])
def test_offer_rides_with_the_emergence_flag(regime, task_mode):
    on = harness_motor_instruction(thought=_thought(regime=regime, task_mode=task_mode, emergence=True))
    off = harness_motor_instruction(thought=_thought(regime=regime, task_mode=task_mode))
    assert HARNESS_EMERGENCE_KEEP_WANT.strip() in on
    # A relational turn also says "do NOT use repo/runtime tools": the offer must say it is not one.
    assert "not a repo or runtime lookup" in on
    assert "orion.dig want" not in off


def test_offer_is_present_on_self_report_when_dig_is_open():
    both = harness_motor_instruction(thought=_thought(regime="relational", task_mode="identity_dialogue",
                                                      self_check=True, emergence=True))
    assert "python -P -m orion.dig <command>" in both
    assert "Nothing else on the line" in both
    assert "orion.dig want" in both
    plain = harness_motor_instruction(thought=_thought(regime="relational", task_mode="identity_dialogue",
                                                       self_check=True, emergence=False))
    assert "orion.dig want" not in plain


def test_offer_is_an_offer():
    text = HARNESS_EMERGENCE_KEEP_WANT
    assert "you may save it" in text and "This is an offer, not a task" in text and "You may also not" in text
    assert 'python -P -m orion.dig want "<the want>" --because "<why>"' in text
