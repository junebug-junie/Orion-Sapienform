"""choice_sitting (issue #5348) is kept from the two readers under test and what feeds Prime, and from nobody else.

Prime: while the attention winner test is open; so also the dream, memory, reverie and the letter, which reach Prime. Curiosity: its now is in the prompt of the "Who am I now?" sitting, whose
14-day trial (issue #5679) must see the same material on every day. When a hold ends, take the kind off in one change.
"""
from __future__ import annotations

import json
from pathlib import Path

from orion.dig import organs as roundup
from orion.temporal_self import catchup
from orion.temporal_self.now import HELD_FROM_READERS, SHADOW_NOW_EXCLUDED_KINDS
from tests.test_integration_measure_shadow import explorer_skips

REPO = Path(__file__).resolve().parents[1]
KIND = "choice_sitting"


def test_prime_is_not_shown_sittings_while_the_attention_test_is_open():
    test = json.loads((REPO / "config/attention_win_test.json").read_text(encoding="utf-8"))
    held = {"the now": KIND in HELD_FROM_READERS.get("prime", ()), "the catch-up": KIND in catchup.EXCLUDED_KINDS,
            "the explorers": KIND in explorer_skips(), "the letter": KIND in roundup.EXCLUDED_KINDS,
            "the dream": KIND in HELD_FROM_READERS.get("dream", ()), "memory": KIND in HELD_FROM_READERS.get("memory", ()),
            "reverie": KIND in HELD_FROM_READERS.get("reverie", ())}
    assert len(set(held.values())) == 1, f"out of step: {held}"
    assert held["the now"] == test["open"], "the attention test opened or closed: change every surface above together"


def test_the_who_am_i_now_sitting_is_not_shown_them():
    # Hub reads this now for every curiosity line, the self.now sitting included (curiosity_investigation._read_now).
    assert KIND in HELD_FROM_READERS["curiosity"]


def test_the_trials_own_pass_comment_says_to_lift_curiositys_hold():
    # The trial ends on counts, not on a date, and the count was paused on 2026-12-24. So the daily check that posts the pass says it.
    says = "choice_sitting" in (REPO / "scripts/post_self_now_gate_changes.py").read_text(encoding="utf-8")
    assert says == (KIND in HELD_FROM_READERS.get("curiosity", ())), "lift the hold and drop the reminder together"


def test_the_letters_roundup_is_the_same_with_and_without_a_sitting():
    from datetime import date

    import yaml

    from orion.temporal_self.now import parse_organs

    registry = parse_organs(yaml.safe_load((REPO / "config/integration/organs.yaml").read_text(encoding="utf-8")))
    other = {"event_id": "personality_choice:1", "source_kind": "personality_choice", "source_table": "x", "source_ref": "1",
             "label": "picked a concern", "verdict": "", "salience": "", "occurred_at": "2026-12-28 14:00:00+00", "payload": "{}"}
    mine = {**other, "event_id": f"{KIND}:reading:reading:s1", "source_kind": KIND, "label": "chose 2 links to read next"}
    plain = {"kinds": [{"source_kind": "personality_choice", "n": "1"}], "top": [other], "history": [], "cited": []}
    added = {"kinds": plain["kinds"] + [{"source_kind": KIND, "n": "25"}], "top": [mine, other],
             "history": [{"source_kind": KIND, "day": "2026-12-21", "n": "25"}], "cited": [{**mine, "citing_organ": "prime", "citing_ref": "thought:1"}]}
    a, b = (roundup.build(date(2026, 12, 28), got, registry) for got in (plain, added))
    assert a.lines == b.lines and any("picked a concern" in line for line in a.lines)


def test_every_other_reader_is_shown_them():
    assert {o for o, kinds in HELD_FROM_READERS.items() if KIND in kinds} == {"prime", "curiosity", "dream", "memory", "reverie"}
    assert KIND not in SHADOW_NOW_EXCLUDED_KINDS
