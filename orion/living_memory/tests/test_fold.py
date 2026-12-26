from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from orion.living_memory.fold import Hold, Mark, Touched, decay, nearness, paths, touched_by

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)


def ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def mark(ref: str, days: float, output: str = "o1", organ: str = "chat") -> Mark:
    return Mark(f"episode_memory:{ref}", f"chat_history_log:{output}", organ, ago(days))


def test_a_memory_nothing_touched_holds_exactly_todays_value():
    for days in (0, 1, 30, 400):
        assert nearness(ago(days), None, NOW) == decay(ago(days), NOW)
        assert nearness(ago(days), Touched(), NOW) == decay(ago(days), NOW)


def test_a_use_restarts_the_clock_and_never_lowers():
    assert nearness(ago(120), Touched(last_used_at=ago(1)), NOW) == decay(ago(1), NOW)
    rng = random.Random(3)
    for _ in range(300):
        born = ago(rng.uniform(0, 400))
        t = Touched(last_used_at=ago(rng.uniform(-5, 400)), holds=((ago(rng.uniform(-5, 400)), None),))
        assert nearness(born, t, NOW) >= decay(born, NOW)


def test_a_use_after_the_moment_asked_about_is_not_known_yet():
    assert nearness(ago(60), Touched(last_used_at=NOW + timedelta(hours=1)), NOW) == decay(ago(60), NOW)


def test_a_hold_stops_the_fade_at_the_value_it_had():
    held = touched_by([], [Hold("m", "hold", ago(90))])["m"]
    then = decay(ago(100), ago(90))
    assert nearness(ago(100), held, NOW) == then
    assert nearness(ago(100), held, NOW + timedelta(days=500)) == then


def test_a_later_use_does_not_make_a_hold_forget_the_use_before_it():
    m = "episode_memory:a"
    t = touched_by([mark("a", 91), mark("a", 80)], [Hold(m, "hold", ago(90))])[m]
    assert nearness(ago(400), t, NOW) == decay(ago(91), ago(90))


def test_holding_again_after_a_use_keeps_the_nearer_value_and_never_the_lower_one():
    m = "episode_memory:a"
    t = touched_by([mark("a", 10)], [Hold(m, "hold", ago(60)), Hold(m, "hold", ago(9))])[m]
    assert nearness(ago(160), t, NOW + timedelta(days=300)) == decay(ago(10), ago(9))
    low = touched_by([], [Hold(m, "hold", ago(60)), Hold(m, "hold", ago(9))])[m]
    assert nearness(ago(160), low, NOW) == decay(ago(160), ago(60))


def test_letting_go_returns_to_the_curve_and_ends_every_hold():
    m = "episode_memory:a"
    assert touched_by([], [Hold(m, "hold", ago(9)), Hold(m, "release", ago(3))]) == {}
    assert touched_by([], [Hold(m, "hold", ago(9)), Hold(m, "hold", ago(7)), Hold(m, "release", ago(3))]) == {}
    again = [Hold(m, "hold", ago(9)), Hold(m, "release", ago(5)), Hold(m, "hold", ago(3))]
    assert touched_by([], again)[m].holds == ((ago(3), None),)


def test_paths_join_what_one_reply_used_and_repeats_add_less():
    two = [mark("a", 0), mark("b", 0), mark("c", 0, "o2")]
    [p] = paths(two, NOW)
    assert (p.a, p.b, p.uses, p.thickness) == ("episode_memory:a", "episode_memory:b", 1, 1.0)
    [p] = paths(two + [mark("a", 0, "o3"), mark("b", 0, "o3")], NOW)
    assert p.uses == 2 and p.thickness == 1.5


def test_paths_thin_and_different_parts_come_first():
    old = [mark("a", 30), mark("b", 30)]
    assert paths(old, NOW)[0].thickness == 0.5
    one_part = [mark(x, 0, f"r{i}") for i in range(4) for x in "ab"]
    two_parts = [mark("c", 0, "s1"), mark("d", 0, "s1"), mark("c", 0, "s2", "reverie"), mark("d", 0, "s2", "reverie")]
    assert [p.a[-1] for p in paths(one_part + two_parts, NOW)] == ["c", "a"]


def test_the_same_rows_in_any_order_give_the_same_answer():
    marks = [mark(x, d, f"o{d}") for d in (1, 5, 9) for x in "abc"]
    holds = [Hold("episode_memory:a", "hold", ago(4)), Hold("episode_memory:b", "hold", ago(2))]
    want = (paths(marks, NOW), touched_by(marks, holds))
    for seed in range(5):
        random.Random(seed).shuffle(marks)
        random.Random(seed).shuffle(holds)
        assert (paths(marks, NOW), touched_by(marks, holds)) == want
