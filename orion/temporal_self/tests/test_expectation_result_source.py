"""A settled guess becomes one event in Orion's timeline, and one surprise reaches Prime's hunger once."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from orion.prime.hunger import surprise_needs
from orion.temporal_self import sources as S
from orion.temporal_self.now import now_label

T = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def _row(**kw):
    return {"expectation_id": "exp_1", "version_id": "uv_1", "run_id": "run-1", "with_picture": True, "claim_ids": ["c1"], "root_claim_ids": ["c0"],
            "item_key": "street_24h", "family": "street_event", "item_text": "a kite is seen", "usual": 0.8, "usual_n": 28, "usual_kind": "clock",
            "opened_at": T, "deadline": T, "act_id": None, "orion_can_cause": False, "word": "much more", "stated": 0.94, "why": "wind",
            "placed_at": T, "result": "did_not_happen", "unknown_reason": None, "seen_ref": None, "surprise_nats": -math.log(0.06),
            "weight": math.log(0.06 / 0.2), "settled_at": T, **kw}


def _hunger(e):
    return surprise_needs({"surprises": [{"event_id": e.event_id, "source_kind": e.source_kind, "label": e.label, "organ": "understanding",
                                          "payload": e.payload, "surprise_nats": e.payload.get("surprise_nats"), "occurred_at": e.occurred_at}]})


def test_a_guess_that_missed_says_what_was_expected_and_wakes_the_surprise_need_once():
    e = S.expectation_result(_row())
    assert (e.event_id, e.source_table, e.source_ref) == ("expectation_result:exp_1", "mind_expectation_result", "exp_1")
    assert e.label == "it did not happen, I said 94% (usually 80%): a kite is seen" and e.verdict == "did_not_happen"
    assert e.occurred_at == T and "understanding_claim:c1" in e.related_refs
    assert len(_hunger(e)) == 1


@pytest.mark.parametrize("elsewhere", [{"act_id": "a1", "usual_kind": "act_kind"}, {"usual_kind": "forecast"}, {"surprise_told": True}])
def test_a_miss_whose_surprise_is_told_elsewhere_carries_no_surprise_of_its_own(elsewhere):
    e = S.expectation_result(_row(**elsewhere))
    assert e.payload.get("surprise_nats") is None and "surprise_kind" not in e.payload and _hunger(e) == []
    assert ("act:a1" in e.related_refs) == ("act_id" in elsewhere)


def test_a_result_nobody_could_see_says_why():
    e = S.expectation_result(_row(result="unknown", unknown_reason="the camera was off", surprise_nats=None, weight=None))
    assert e.verdict == "unknown" and e.label.startswith("nobody could see (the camera was off)") and e.payload.get("surprise_nats") is None


def test_a_long_promise_still_says_what_came_of_it():
    """Prime's catch-up, the now and the picture's evidence show at most 200 characters of a label."""
    for result, words in (("did_not_happen", "it did not happen"), ("happened", "it happened")):
        e = S.expectation_result(_row(item_text="I keep this promise by tonight: " + "listen to the fan and write it down, " * 9, result=result))
        assert words in now_label(e.source_kind, e.label, e.verdict, e.payload)


def test_the_guess_without_the_picture_is_never_an_event():
    assert S.expectation_result(_row(with_picture=False)) is None
