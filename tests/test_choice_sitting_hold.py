"""choice_sitting (issue #5348) is kept from curiosity, and from nobody else.

It was put there because curiosity's now was in the prompt of the "Who am I now?" sitting, whose 14-day trial (issue #5679) must see the
same kinds of material on every day. Since Rev 11 that sitting is told as a story and is not shown curiosity's now; the hold stays until it
is lifted on purpose. The holds for the attention winner test (Prime, and the dream, memory, reverie and letter that reach Prime) ended with it.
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


def test_nothing_is_held_for_an_attention_test():
    """Open a new test and this fails: decide then what Prime must not see, and hold it on all these surfaces together."""
    test = json.loads((REPO / "config/attention_win_test.json").read_text(encoding="utf-8"))
    held = {"the catch-up": KIND in catchup.EXCLUDED_KINDS, "the explorers": KIND in explorer_skips(),
            **{o: KIND in HELD_FROM_READERS.get(o, ()) for o in ("prime", "dream", "memory", "reverie")}}
    assert not any(held.values()) and not test["open"], held
    assert KIND in catchup.EPISODE_KINDS


def test_the_who_am_i_now_sitting_is_not_shown_them():
    # Hub reads this now for every other curiosity line (curiosity_investigation._read_now).
    assert KIND in HELD_FROM_READERS["curiosity"]


def test_the_trials_own_pass_comment_says_to_lift_curiositys_hold():
    # The trial ends on counts, not on a date, and the count was paused on 2026-12-24. So the daily check that posts the pass says it.
    # It reads the list itself, so it names every kind held then, and none once the hold is lifted.
    from scripts.post_self_now_gate_changes import held_from_curiosity, lift_the_hold

    held = held_from_curiosity()
    assert set(held) == set(HELD_FROM_READERS.get("curiosity", ()))
    assert all(f"`{kind}`" in lift_the_hold(held) for kind in held)


def test_a_cameras_answer_is_held_from_the_trial_too_and_from_nobody_else():
    """camera_answer (Prime can look, 2026-12-25) starts when its switch goes on. If that is during the trial, the sitting must not see it."""
    from scripts.post_self_now_gate_changes import held_from_curiosity, lift_the_hold

    says = "`camera_answer`" in lift_the_hold(held_from_curiosity())
    assert {o for o, kinds in HELD_FROM_READERS.items() if "camera_answer" in kinds} == {"curiosity"}
    assert says and "camera_answer" not in SHADOW_NOW_EXCLUDED_KINDS, "lift the hold and drop the reminder together"


def test_a_feeling_transition_is_held_from_the_trial_too_and_from_nobody_else():
    """Feeling Patch 2 let it into the now during the trial, so the rule in now.py applies to it."""
    assert {o for o, kinds in HELD_FROM_READERS.items() if "feeling_transition" in kinds} == {"curiosity"}


def test_the_letters_roundup_quotes_a_sitting():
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
    assert not any("chose 2 links" in line for line in a.lines) and any("chose 2 links" in line for line in b.lines)


def test_every_other_reader_is_shown_them():
    assert {o for o, kinds in HELD_FROM_READERS.items() if KIND in kinds} == {"curiosity"}
    assert KIND not in SHADOW_NOW_EXCLUDED_KINDS


def test_a_thread_night_is_held_from_the_curiosity_trial_only():
    """Conversation threads: it holds counts and no words, so every reader may see it. The trial must see the same kinds each day."""
    from scripts.post_self_now_gate_changes import held_from_curiosity, lift_the_hold

    kind = "thread_night"
    assert kind in catchup.EPISODE_KINDS and kind in explorer_skips()
    assert {o for o, kinds in HELD_FROM_READERS.items() if kind in kinds} == {"curiosity"}
    assert f"`{kind}`" in lift_the_hold(held_from_curiosity())


def test_wonder_sitting_is_held_from_curiosity_trial_and_open_to_prime():
    """Wonder W1 (section 10): held from curiosity while the 14-day self.now trial runs, open to Prime,
    excluded from explorers, and included in EPISODE_KINDS and the trial lift reminder."""
    from scripts.post_self_now_gate_changes import held_from_curiosity, lift_the_hold

    wkind = "wonder_sitting"
    test = json.loads((REPO / "config/attention_win_test.json").read_text(encoding="utf-8"))
    assert not test["open"], "if a new attention test opens, decide explicitly whether Prime may see wonder_sitting"
    assert wkind in catchup.EPISODE_KINDS
    assert wkind not in catchup.EXCLUDED_KINDS
    assert wkind in explorer_skips()
    assert {o for o, kinds in HELD_FROM_READERS.items() if wkind in kinds} == {"curiosity"}
    assert wkind not in SHADOW_NOW_EXCLUDED_KINDS
    assert f"`{wkind}`" in lift_the_hold(held_from_curiosity())
