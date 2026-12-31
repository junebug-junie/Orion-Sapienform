"""Which attention wins count, and the coin (attention winner design, patch 3)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.attention import win_offers as wo

T = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
M = timedelta(minutes=1)


def ticks(*pairs):
    return [wo.Tick(T + m * M, s, "loop", 0.95) for m, s in pairs]


def a_win(source="node:prediction.room", at=T, salience=0.95):
    return wo.Win("w", source, "loop", salience, at - 3 * M, at)


def why(win=None, priors=(), **kw):
    base = dict(prime_thoughts_24h=3, quiet=False, has_own_want=False, what_happened="the office ran 2 C warm")
    return wo.why_not_counted(win or a_win(), list(priors), **{**base, **kw})


def test_a_win_while_prime_is_switched_off_does_not_count():
    assert why() is None and why(prime_off=True) == "prime_off"


def test_a_win_is_two_rows_in_a_row_judged_once_and_the_same_on_a_replay():
    t = ticks((0, "a"), (4, "a"), (8, "a"), (12, None), (16, "a"), (20, "b"), (24, "b"))
    wins = wo.find_wins(t)
    assert [(w.source, w.first_at, w.won_at) for w in wins] == [("a", T, T + 4 * M), ("b", T + 20 * M, T + 24 * M)]
    assert wo.find_wins(t) == wins


def test_two_rows_more_than_15_minutes_apart_do_not_make_a_win():
    assert len(wo.find_wins(ticks((0, "a"), (15, "a")))) == 1
    assert wo.find_wins(ticks((0, "a"), (15.1, "a"))) == []


def test_salience_is_the_winners_own_percentile():
    contest = {"winner": "a", "candidates": [{"source_id": "b", "percentile_now": 0.2}, {"source_id": "a", "percentile_now": 0.97}]}
    assert wo.tick_from_row(T, contest, "l").salience == 0.97
    assert wo.tick_from_row(T, {"winner": None}, None).source is None and wo.tick_from_row(T, None, None).source is None


def test_a_win_carries_the_feeling_change_of_its_rows():
    def row(m, tid):
        return wo.tick_from_row(T + m * M, {"winner": "f", "candidates": [], **({"feeling_transition_id": tid} if tid else {})}, "l")

    # Only the row that was SELECTED has an id: the ranking's first can lose to chat.
    assert [w.transition_id for w in wo.find_wins([row(0, "tx1"), row(4, None)])] == ["tx1"]
    assert [w.transition_id for w in wo.find_wins([row(0, None), row(4, "tx2")])] == ["tx2"]
    assert [w.transition_id for w in wo.find_wins([row(0, None), row(4, None)])] == [None]


def test_spacing_caps_and_every_reason_a_win_does_not_count():
    assert why() is None
    H = timedelta(hours=1)
    prior = lambda s, h: wo.Prior(s, T - h * H)  # noqa: E731
    assert why(priors=[prior("node:prediction.room", 5.9)]) == "same_source_6h"
    assert why(priors=[prior("node:prediction.room", 6)]) is None
    assert why(priors=[prior("x", 1.9)]) == "within_2h" and why(priors=[prior("x", 2)]) is None
    assert why(priors=[prior(str(i), 2 + i) for i in range(8)]) == "day_full"
    assert why(prime_thoughts_24h=20) == "prime_budget" and why(prime_thoughts_24h=19) is None
    assert why(prime_thoughts_24h=0) == "prime_silent"
    assert why(prime_thoughts_24h=None) == "prime_budget_unknown"
    assert why(quiet=True) == "source_quiet" and why(has_own_want=True) == "has_own_want"
    assert why(what_happened=" ") == "nothing_found" and why(a_win(salience=None)) == "no_salience"
    for s in wo.OWN_PATH:
        assert why(a_win(s)) == "own_path"


def test_a_source_goes_quiet_only_after_its_offer_woke_a_thought_that_did_nothing():
    ago = T - timedelta(hours=3)
    assert wo.source_is_quiet(ago, [False], T)
    assert not wo.source_is_quiet(ago, [True], T)      # a refused move is stored as True: interest, not silence
    assert not wo.source_is_quiet(ago, [None], T)      # the thought never concluded: unknown
    assert not wo.source_is_quiet(ago, [], T)          # it woke nobody
    assert not wo.source_is_quiet(T - timedelta(hours=24), [False], T) and not wo.source_is_quiet(None, [], T)


def test_the_coin_is_fair_and_does_not_depend_on_the_win():
    n = sum(wo.draw_arm() == "offered" for _ in range(4000))
    assert 1800 < n < 2200
    assert wo.draw_arm(lambda _: 0) == "offered" and wo.draw_arm(lambda _: 1) == "held_back"


def test_the_clock_starts_only_after_a_proven_offer():
    st = lambda first, proven, now=T: wo.proof_state(first_proof_at=first, proven_at=proven, now=now)  # noqa: E731
    assert st(None, None) == "proving" and st(T - timedelta(hours=23), None) == "proving"
    assert st(T - timedelta(hours=24), None) == "failed"
    assert st(T - timedelta(hours=30), T - timedelta(hours=20)) == "running"


@pytest.mark.parametrize("counted,days,gaps,over", [
    (166, 1, [], True), (165, 44, [], False), (165, 45, [], True),
    (10, 45, [(3 * 24 + 1, 3 * 24 + 8)], False),    # one lost day: day 46 is the 45th that counts
    (10, 46, [(3 * 24 + 1, 3 * 24 + 8)], True),
    (10, 45, [(3 * 24 + 1, 3 * 24 + 7)], True),     # exactly 6 h is not over 6 h
    (10, 45, [(4 * 24 - 3, 4 * 24 + 4)], False),    # 7 h split over two days still costs one
    (10, 46, [(4 * 24 - 3, 4 * 24 + 4)], True),
])
def test_the_trial_ends_at_166_wins_or_45_days_that_count(counted, days, gaps, over):
    start = T - timedelta(days=days)
    g = [(start + timedelta(hours=a), start + timedelta(hours=b)) for a, b in gaps]
    assert wo.trial_is_over(started_at=start, now=T, counted=counted, gaps=g) is over


def test_a_change_in_what_prime_reads_ends_the_test_unless_it_had_ended_before():
    start = datetime(2026, 12, 16, tzinfo=timezone.utc)
    change = start + timedelta(days=3)
    late = start + timedelta(days=60)

    def state(**kw):
        return wo.trial_state(**{"started_at": start, "now": late, "counted_at": [], "gaps": [], "changed_at": change, **kw})
    assert state() == "changed"  # for good: the 45 days passing later does not make it a finished test
    assert state(changed_at=None) == "over" and state(changed_at=None, now=change) == "running"
    assert state(counted_at=[start + timedelta(minutes=i) for i in range(wo.TARGET_COUNTED)]) == "over"
    assert state(counted_at=[change + timedelta(minutes=i) for i in range(1, 200)]) == "changed"
    assert wo.read_by_one_prime(change - 2 * timedelta(hours=1), change) and not wo.read_by_one_prime(change - timedelta(hours=1), change)
    assert wo.read_by_one_prime(late, None)
