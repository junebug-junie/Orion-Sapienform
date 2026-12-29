"""The figures of Expecting, on made-up rows."""
from __future__ import annotations

from datetime import datetime, timezone

from app.expecting_health import summarize

AT = datetime(2026, 12, 25, tzinfo=timezone.utc)


def guess(n, *, shown=True, word="more", usual=0.5, usual_n=28, result="happened", weight=0.29, family="topic:a-secret", cause=False):
    return dict(expectation_id=f"e{n}{shown}", run_id=f"r{n}", item_key="k", family=family, with_picture=shown, root_claim_ids=["u"], word=word, usual=usual,
                usual_n=usual_n, stated=0.67, orion_can_cause=cause, placed_at=AT, result=result, weight=weight)


def report(guesses, **kw):
    return summarize(**{**dict(guesses=guesses, claims={"claims": 10, "with_expects": 9, "older": 0}, answers=[], runs=[], totals={}, ended=[]), **kw})


def test_nothing_yet_is_no_bad_sign():
    got = report([], claims={"claims": 0, "with_expects": 0, "older": 86})
    assert got["bad_signs"] == [] and got["score"]["against_usual"] is None and got["claims_that_expect"]["share"] is None


def test_every_bad_sign_of_the_design_is_said():
    lost = [guess(i, result="did_not_happen", weight=-0.4) for i in range(30)] + [guess(i, shown=False, word="as usual", weight=0.0) for i in range(30)]
    unknown = [guess(100 + i, result="unknown", weight=None, word="less") for i in range(6)]
    got = report(lost + unknown, claims={"claims": 10, "with_expects": 4, "older": 0},
                 answers=[{"answer": "bad_luck", "n": 9, "closed_unanswered": 0}, {"answer": "not_answered", "n": 2, "closed_unanswered": 1}],
                 runs=[{"detail": {"trigger_kind": "expectation_miss", "wake_line": 0.3, "expecting": {"outcome": "placed", "contradicted": 2, "contradicted_left": 1}}},
                       {"detail": {"expecting": {"outcome": "no_seat", "why": "no GPU seat in time"}}}, {"detail": None}],
                 totals={"u": -1.0, "v": 0.5}, ended=["u"])
    signs = " ".join(got["bad_signs"])
    for words in ("topic: the usual rate is off by -50 points over 30", "Under half", "not better than the same guesses without", "worse than the usual rate",
                  "opposite of their reason", "Fix the miss text", "Fix the settler"):
        assert words in signs
    assert len(got["bad_signs"]) == 7 and "secret" not in str(got), "a kind of thing, never which one"
    assert got["unknown"]["less"]["share"] == 1.0 and got["unknown"]["more"]["share"] == 0.0
    assert got["runs"]["outcomes"] == {"placed": 1, "no_seat": 1} and got["runs"]["why_no_guess"] == {"no GPU seat in time": 1}
    assert got["misses"]["runs_started_by_a_miss"] == 1 and got["misses"]["closed_unanswered"] == 1
    assert got["claims_ended"] == {"with_a_record": 1, "below_zero": 1, "record_lost": 0} and got["wake_line"] == {"lowest": 0.3, "highest": 0.3}


def test_thin_rates_and_what_orion_can_cause_stay_out_of_the_score():
    got = report([guess(1), guess(1, shown=False, weight=0.1), guess(2, usual_n=9, weight=-5.0), guess(3, cause=True, weight=-2.0)])
    assert got["score"] == {"results": 1, "against_usual": 0.29, "better_than_usual": 1, "pairs": 1, "against_no_picture": 0.19,
                            "one_word_from_a_reason": {"pairs": 0, "against_no_picture": None}}
    assert got["score_orion_can_cause"]["results"] == 1 and got["left_out_thin"] == 1


def test_a_pair_with_one_word_from_a_reason_is_shown_apart_and_decides_nothing():
    lost = [guess(i, shown=s, weight=w) for i in range(30) for s, w in ((True, -0.4), (False, 0.1))]
    detail = {"outcome": "placed", "asked": 40, "plain_asked": 40, "word_from_reason": 1, "plain_word_from_reason": 15, "plain_unread": 15,
              "word_from_reason_ids": [f"e{i}False" for i in range(30)]}
    got = report([*lost, guess(50), guess(50, shown=False, weight=0.1)], runs=[{"detail": {"expecting": detail}}])
    assert (got["score"]["pairs"], got["score"]["against_no_picture"]) == (1, 0.19)
    assert got["score"]["one_word_from_a_reason"] == {"pairs": 30, "against_no_picture": -0.5}
    assert got["word_left_out"] == {"with_picture": {"read_from_reason": 1, "unread": 0, "of": 40, "share": 0.025},
                                    "without": {"read_from_reason": 15, "unread": 15, "of": 40, "share": 0.75}}
    assert got["word_against_its_reason"]["could_not_be_checked"] == 16
    signs = " ".join(got["bad_signs"])
    assert "answers without it had no word" in signs and "with the picture had no word" not in signs and "not better than the same guesses" not in signs
