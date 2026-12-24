"""choice_sitting (issue #5348) is kept from the two readers under test, and from nobody else.

Prime: while the attention winner test is open. Curiosity: its now is in the prompt of the "Who am I now?" sitting, whose
14-day trial (issue #5679) must see the same material on every day. When a hold ends, take the kind off in one change.
"""
from __future__ import annotations

import json
from pathlib import Path

from orion.temporal_self import catchup
from orion.temporal_self.now import HELD_FROM_READERS, SHADOW_NOW_EXCLUDED_KINDS
from tests.test_integration_measure_shadow import explorer_skips

REPO = Path(__file__).resolve().parents[1]
KIND = "choice_sitting"


def test_prime_is_not_shown_sittings_while_the_attention_test_is_open():
    test = json.loads((REPO / "config/attention_win_test.json").read_text(encoding="utf-8"))
    held = {"the now": KIND in HELD_FROM_READERS["prime"], "the catch-up": KIND in catchup.EXCLUDED_KINDS,
            "the explorers": KIND in explorer_skips()}
    assert len(set(held.values())) == 1, f"out of step: {held}"
    assert held["the now"] == test["open"], "the attention test opened or closed: change every surface above together"


def test_the_who_am_i_now_sitting_is_not_shown_them():
    # Hub reads this now for every curiosity line, the self.now sitting included (curiosity_investigation._read_now).
    assert KIND in HELD_FROM_READERS["curiosity"]


def test_every_other_reader_is_shown_them():
    assert {o for o, kinds in HELD_FROM_READERS.items() if KIND in kinds} == {"prime", "curiosity"}
    assert KIND not in SHADOW_NOW_EXCLUDED_KINDS
