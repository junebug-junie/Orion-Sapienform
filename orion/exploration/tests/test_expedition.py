from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.exploration.expedition import COIN, RuleBroken, Test as Try, Trip, clamp, entropy, quoted, update, worth

T0 = datetime(2026, 12, 29, tzinfo=timezone.utc)
T1 = T0 + timedelta(seconds=1)


def trip(weight=0.5, *guesses, costs=None):
    t = Trip(weight, [Try(f"T{n}", f"P{n}", cost=(costs or {}).get(n, 1.0)) for n in range(1, len(guesses) + 1)])
    for n, (a, b) in enumerate(guesses, 1):
        t.guess(f"T{n}", a, b, T0)
    return t


def run(t, *outcomes):
    for n, o in enumerate(outcomes, 1):
        t.open(f"T{n}", T1)
        t.read(f"T{n}", o)
    return t


def test_worth_by_hand():
    # w 0.5, chances 0.9 and 0.1: H(0.5) - H(0.9) = 0.693147 - 0.325083
    assert worth(0.5, 0.9, 0.1) == pytest.approx(0.368064, abs=1e-5)
    assert worth(0.3, 0.6, 0.6) == pytest.approx(0.0, abs=1e-12)
    assert worth(0.0, 0.9, 0.1) == pytest.approx(0.0, abs=1e-12)        # nothing left to learn
    assert entropy(0) == entropy(1) == 0


def test_worth_does_not_care_who_is_red():
    assert worth(0.3, 0.8, 0.4) == pytest.approx(worth(0.7, 0.4, 0.8))


def test_bayes_by_hand_and_unclear_moves_nothing():
    assert update(0.5, 0.8, 0.4, "yes") == pytest.approx(2 / 3)
    assert update(0.5, 0.8, 0.4, "no") == pytest.approx(0.25)
    assert update(0.37, 0.8, 0.4, "unclear") == 0.37


def test_one_reading_can_not_settle_it():
    assert clamp(1.0) == 0.95 and clamp(0.0) == 0.05
    assert update(0.5, 1.0, 0.0, "yes") == pytest.approx(0.95)
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            clamp(bad)


def test_a_place_is_not_opened_before_both_guesses_are_stored():
    t = Trip(0.5, [Try("T1", "P1")])
    with pytest.raises(RuleBroken, match="no stored guess"):
        t.open("T1", T1)
    t.guess("T1", 0.9, 0.1, T0)
    with pytest.raises(RuleBroken, match="at or before"):
        t.open("T1", T0)
    t.open("T1", T1)
    with pytest.raises(RuleBroken):
        t.open("T1", T1)


def test_no_guess_after_the_place_was_opened_and_none_is_changed():
    t = Trip(0.5, [Try("T1", "P1"), Try("T2", "P1")])
    t.guess("T1", 0.9, 0.1, T0)
    with pytest.raises(RuleBroken, match="stored already"):
        t.guess("T1", 0.1, 0.9, T0)
    t.open("T1", T1)
    with pytest.raises(RuleBroken, match="opened before"):
        t.guess("T2", 0.9, 0.1, T1)


def test_equal_chances_are_never_run_and_the_ending_says_so():
    t = trip(0.5, (0.7, 0.7), (0.5, 0.52))
    assert t.next() is None and t.ending() == "no_difference"


def test_next_is_the_most_worth_for_its_cost_and_a_place_answers_once():
    t = trip(0.5, (0.8, 0.3), (0.9, 0.1))
    assert t.next().test_id == "T2"
    assert trip(0.5, (0.8, 0.3), (0.9, 0.1), costs={2: 5.0}).next().test_id == "T1"
    t.tests[0].place = "P2"
    t.open("T2", T1)
    assert t.next() is None


def test_one_held_needs_three_graded_tests():
    guesses = [(0.9, 0.1)] * 3
    two = run(trip(0.5, *guesses), "yes", "yes")
    assert two.weight > 0.9 and not two.held and two.ending() == "not_settled"
    three = run(trip(0.5, *guesses), "yes", "yes", "yes")
    assert three.held and three.ending() == "one_held"


def test_both_wrong_is_checked_first():
    # Red says 0.4, Blue 0.05, and every answer is "yes": Red's weight goes over 0.9, and both did worse than a coin.
    t = run(trip(0.5, *[(0.4, 0.05)] * 3), "yes", "yes", "yes")
    assert t.held and min(t.loss("red"), t.loss("blue")) > COIN and t.ending() == "both_wrong"


def test_unclear_is_not_graded():
    t = run(trip(0.5, *[(0.9, 0.1)] * 3), "unclear", "unclear", "unclear")
    assert t.weight == 0.5 and not t.graded and t.ending() == "not_settled" and t.loss("red") == COIN


def test_swapping_the_sides_mirrors_the_weight_and_nothing_else():
    guesses, said = [(0.9, 0.2), (0.3, 0.6), (0.8, 0.5)], ("yes", "no", "yes")
    a, b = run(trip(0.6, *guesses), *said), run(trip(0.4, *[(y, x) for x, y in guesses]), *said)
    assert a.weight == pytest.approx(1 - b.weight)
    assert [t.outcome for t in a.tests] == [t.outcome for t in b.tests] and a.ending() == b.ending()


def test_a_quote_must_be_in_the_record():
    assert quoted("Rows:  12", "2026-12-01\nrows: 12\n")
    assert not quoted("rows: 13", "rows: 12")
    assert not quoted("", "rows: 12") and not quoted(None, "rows: 12") and not quoted("1", "rows: 12")


def test_loss_is_in_nats():
    assert run(trip(0.5, (0.8, 0.4)), "yes").loss("red") == pytest.approx(-math.log(0.8))
