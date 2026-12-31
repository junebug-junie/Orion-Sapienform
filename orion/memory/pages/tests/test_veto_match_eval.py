"""Veto match eval (issue #3588). Made-up claims only."""
from __future__ import annotations

from orion.memory.pages.evals.veto_match import score


def test_veto_rule_catches_every_repeat_and_refuses_no_honest_sentence():
    out = score()
    assert out["caught"] == out["should_catch"] == 6
    assert out["false_refusals"] == 0 and out["should_pass"] == 8
