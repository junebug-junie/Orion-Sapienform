from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting import score, usual

AT = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)


def test_words_move_the_odds_as_the_design_says():
    assert score.stated_chance(0.5, "much more") == pytest.approx(0.8)
    assert score.stated_chance(0.5, "more") == pytest.approx(2 / 3)
    assert score.stated_chance(0.37, "as usual") == pytest.approx(0.37)
    assert score.weight(0.5, 0.8, True) == pytest.approx(0.47, abs=0.005)
    assert score.weight(0.5, 0.8, False) == pytest.approx(-0.92, abs=0.005)


def test_one_wrong_more_on_an_even_chance_comes_back_and_a_win_does_not_pay_for_it():
    miss = score.weight(0.5, score.stated_chance(0.5, "more"), False)
    assert score.comes_back([miss])
    assert score.comes_back([miss, 5.0])
    assert not score.comes_back([-0.1, -0.2])


def test_a_thin_rate_stays_out_of_the_record():
    assert not score.counts_for_record(13, -1.0)
    assert score.counts_for_record(14, -1.0)
    assert not score.counts_for_record(28, None)


def test_feeling_moves_the_line_only_inside_its_range():
    assert score.wake_line(None) == score.wake_line(0.5) == pytest.approx(0.25)
    assert score.wake_line(float("nan")) == 0.25
    assert score.wake_line(-3) == pytest.approx(0.20)
    assert score.wake_line(9) == pytest.approx(0.33)


def _talks(minutes: tuple[int, ...], days: int = 28) -> list[datetime]:
    """Each day a talk that starts 5 minutes before AT's clock time, with more messages after it."""
    return sorted(AT - timedelta(days=k, minutes=5) + timedelta(minutes=m) for k in range(1, days + 1) for m in (0, *minutes))


def test_the_rate_knows_she_just_wrote():
    # She talks on 28 mornings and always goes on. At AT's clock hour she never wrote. Now she did, 5 minutes ago.
    mornings = [AT - timedelta(days=k, hours=8) + timedelta(minutes=m) for k in range(1, 29) for m in (0, 40)]
    now = [*mornings, AT - timedelta(minutes=5)]
    got = usual.juniper_writes_rate(now, at=AT, length=3 * H)
    assert got.kind == "just_wrote" and got.rate > 0.9
    plain = usual.clock_rate([(m, m) for m in now], at=AT, length=3 * H, began=min(now))
    assert plain.rate < 0.1


def test_quiet_leaves_out_the_days_she_was_already_talking():
    talks = [m for m in _talks((60,)) if m < AT - timedelta(days=14, hours=1)]  # days 15 to 28: mid-talk, and she went on
    first = AT - timedelta(days=29)
    got = usual.juniper_writes_rate([first, *talks], at=AT, length=3 * H)
    assert (got.kind, got.n) == ("quiet", 14)
    assert got.rate < 0.05


def test_too_few_starts_fall_back_to_the_clock_and_say_so():
    first = AT - timedelta(days=29)
    got = usual.juniper_writes_rate([first, AT - timedelta(minutes=2)], at=AT, length=3 * H)
    assert got.kind == "clock"


def test_one_long_talk_is_one_start():
    long_talk = [AT - timedelta(days=2) + timedelta(minutes=10 * i) for i in range(60)]
    assert usual.after_writing_rate([*long_talk, AT], at=AT, length=3 * H) is None  # one start, under 7
    # Seven talks of nine hours, then nothing for the day: seven starts, and she wrote again after each of them.
    talks = sorted(AT - timedelta(days=d) + timedelta(minutes=30 * i) for d in range(2, 16, 2) for i in range(19))
    got = usual.after_writing_rate([*talks, AT - timedelta(minutes=5)], at=AT, length=3 * H)
    assert (got.n, got.rate) == (7, 7.5 / 8)


def test_nothing_after_the_moment_is_read():
    past = [AT - timedelta(days=k, hours=8) for k in range(1, 29)]
    future = [AT + timedelta(minutes=m) for m in range(1, 60)]
    assert usual.juniper_writes_rate(past, at=AT, length=3 * H) == usual.juniper_writes_rate([*past, *future], at=AT, length=3 * H)


def test_weight_and_record_add_up():
    assert score.record([0.4, -0.9]) == pytest.approx(-0.5)
    assert math.isclose(score.chance_of_result(0.8, False), 0.2)
