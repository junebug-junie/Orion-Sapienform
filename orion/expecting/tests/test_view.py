"""orion/expecting/view.py: claims and guesses in, lines out. Every claim here is made up."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.expecting import view
from orion.expecting.score import weight

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
H = timedelta(hours=1)
CLAIM = {"claim_id": "c1", "claim_text": "The kettle is new and nobody has used it.", "expects": "Someone mentions the kettle.",
         "expect_by": NOW + 30 * H, "ends_when": "It has been used."}


def guess(n, *, usual=0.5, stated=0.8, happened=True, usual_n=28, root="c1", **kw):
    row = {"expectation_id": f"exp_{n}", "event_id": f"expectation_result:exp_{n}", "root_claim_ids": [root], "family": "topic:thing:kettle",
           "item_text": f"kettle {n} comes up", "word": "much more", "usual_n": usual_n, "orion_can_cause": False,
           "result": "happened" if happened else "did_not_happen", "weight": weight(usual, stated, happened), "settled_at": NOW - n * H}
    return {**row, **kw}


def words(*guesses):
    return view.record_words(view.tally("c1", guesses))


def test_the_record_reads_as_the_design_says_it():
    three_true = [guess(1, stated=0.67), guess(2, stated=0.67), guess(3, stated=0.67)]
    assert words(*three_true, guess(4, stated=0.67, happened=False)) == "expected 4 things, 3 came true, slightly better than usual"
    assert words(guess(1, happened=False)) == "expected 1 thing, none came true, slightly worse than usual"
    assert words(*(guess(n, happened=False) for n in range(2))).endswith("clearly worse than usual")
    assert words(*(guess(n, happened=False) for n in range(4))).endswith("far worse than usual")
    assert words() == "nothing it expected has been checked yet"


def test_a_thing_made_less_likely_that_did_not_happen_came_true():
    assert words(guess(1, stated=0.2, happened=False, word="much less")).startswith("expected 1 thing, 1 came true")


def test_what_does_not_count_is_named_and_left_out_of_the_record():
    said = words(guess(1), guess(2, usual_n=9, happened=False), guess(3, result="unknown", weight=None), guess(4, result=None, weight=None, settled_at=None),
                 guess(5, stated=0.5, weight=0.0), guess(6, root="other", happened=False))
    assert said == ("expected 1 thing, 1 came true, slightly better than usual; 1 still open; 1 not counted, too few earlier cases to know "
                    "what is usual; 1 could not be seen")


def test_what_orion_can_bring_about_is_marked():
    assert "1 of them you can bring about yourself" in words(guess(1, orion_can_cause=True), guess(2))


def test_a_line_says_what_is_expected_by_when_and_cites_the_last_miss():
    [line] = view.picture_lines([CLAIM], [guess(1), guess(2, happened=False), guess(9, happened=False)], now=NOW,
                                causes={"topic:thing:kettle": "cause not known"})
    assert line.claim_id == "c1" and line.refs == ("expectation_result:exp_2",)
    assert 'expects: "Someone mentions the kettle.", by Dec 26 18:00Z (in 30 h)' in line.text and 'ends when: "It has been used."' in line.text
    assert line.text.endswith('last wrong about "kettle 2 comes up": much more likely than usual, and it did not happen '
                              "[experience:expectation_result:exp_2] (cause not known)")


def test_an_old_claim_without_the_new_fields_and_json_times_still_reads():
    [line] = view.picture_lines([{"claim_id": "old", "claim_text": "The kettle  is\nnew."}], [], now=NOW)
    assert line == view.ViewLine("- The kettle is new. | nothing it expected has been checked yet", "old", "nothing it expected has been checked yet")
    late = {**CLAIM, "expect_by": (NOW - 3 * H).isoformat().replace("+00:00", "Z")}
    assert "its time was up 3 h ago" in view.expects_words(late, NOW)


def test_a_kept_claim_has_the_record_of_the_first_one_with_its_words():
    [line] = view.picture_lines([{**CLAIM, "claim_id": "c7"}], [guess(1)], now=NOW, roots={"c7": "c1"})
    assert "expected 1 thing" in line.text


def test_the_soonest_leaves_out_what_expects_nothing_and_what_is_over():
    claims = [{**CLAIM, "claim_id": str(n), "expect_by": NOW + n * H} for n in (9, 3, -1, 5, 7)] + [{**CLAIM, "claim_id": "none", "expects": None}]
    assert [c["claim_id"] for c in view.soonest(claims, NOW, 3)] == ["3", "5", "7"]
