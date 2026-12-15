"""The working context's formula: fading, the fan effect, going quiet, rebuilding a past moment."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.refs import canonical_ref
from orion.schemas.working_context import HolderV1
from orion.working_context.strength import (
    MAX_STEPS,
    PERIOD_GAP,
    PERIOD_MEASURED,
    PERIOD_MEDIAN,
    REACH,
    Graph,
    Link,
    context_strengths,
    make_periods,
    own_strength,
    rank_things,
)

T0 = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
H = timedelta(hours=1)
P = make_periods({"chat_turn": 3600.0, "memory_episode": 3600.0}, [10.0, 3600.0, 86400.0], {})


def ln(a, b, hours_ago=1.0, w=1.0):
    return Link(a, b, w, T0 - hours_ago * H)


def held(*refs):
    return [HolderV1(ref=r, why="concern") for r in refs]


def test_one_ref_form_and_the_old_names_still_resolve():
    assert canonical_ref("episode_memory:abc") == "memory_episode:abc"
    assert canonical_ref("experience:chat_prompt:1-2") == "chat_turn:1-2"
    rest = "rest_transition:hecate:resting:2026-12-15T17:21:40.238987+00:00"
    assert canonical_ref(rest) == rest
    for bad in (None, "", "juniper", "Person:x", "kind:", "chat_turn:has space", ":x"):
        assert canonical_ref(bad) is None, bad


def test_own_strength_is_the_power_law_in_periods_of_the_source():
    value, basis = own_strength([(T0 - 4 * H, "chat_turn")], T0, P)
    assert value == pytest.approx(math.log(4 ** -0.5)) and basis == [PERIOD_MEASURED]
    # The same age counts as fresher for a slower source.
    slow = make_periods({"dream_day": 86400.0}, [], {})
    assert own_strength([(T0 - 4 * H, "dream_day")], T0, slow)[0] > value


def test_a_use_this_instant_or_stamped_in_the_future_is_finite():
    now, _ = own_strength([(T0, "chat_turn")], T0, P)
    assert now == pytest.approx(math.log(10.0)) == own_strength([(T0 + 3 * H, "chat_turn")], T0, P)[0]


def test_the_period_falls_back_in_order_and_says_so():
    p = make_periods({"a": 60.0}, [10.0, 100.0, 1000.0], {"b": (21, 2000.0), "c": (19, 2000.0)})
    assert [p.of(k) for k in "abc"] == [(60.0, PERIOD_MEASURED), (100.0, PERIOD_GAP), (100.0, PERIOD_MEDIAN)]
    assert own_strength([(T0, "x")], T0, make_periods({}, [], {})) == (None, [])  # no clock anywhere: no number


def test_a_thing_with_many_links_passes_little_to_each():
    few = Graph([ln("concern:x", f"memory_episode:{i}") for i in range(2)])
    many = Graph([ln("concern:x", f"memory_episode:{i}") for i in range(400)])
    a = context_strengths(few, held("concern:x"))["memory_episode:0"][0]
    b = context_strengths(many, held("concern:x"))["memory_episode:0"][0]
    assert a == pytest.approx(REACH - math.log(2)) and b == pytest.approx(REACH - math.log(400)) and a > b > 0


def test_holding_more_makes_each_one_weaker():
    g = Graph([ln("concern:x", "memory_episode:1")])
    one = context_strengths(g, held("concern:x"))["memory_episode:1"][0]
    ten = context_strengths(g, held("concern:x", *[f"orion_want:{i}" for i in range(9)]))["memory_episode:1"][0]
    assert ten == pytest.approx(one / 10)


def test_no_stored_path_is_exactly_zero_and_nothing_held_warms_nothing():
    g = Graph([ln("concern:x", "memory_episode:1"), ln("memory_episode:far", "referent:other")])
    things = {t.ref: t for t in rank_things(g.near, g, held("concern:x"), {}, T0, P)}
    assert things["referent:other"].context == 0.0 and things["referent:other"].fed_by == []
    assert context_strengths(g, []) == {}
    quiet = rank_things(g.near, g, [], {}, T0, P)
    assert quiet and all(t.context == 0.0 for t in quiet)


def test_it_goes_quiet_with_no_new_use():
    g = Graph([ln("chat_turn:1", "memory_episode:1")])
    seen = [rank_things(["memory_episode:1"], g, [], {}, T0 + d * 24 * H, P)[0].own for d in (0, 1, 7, 30)]
    assert seen == sorted(seen, reverse=True) and seen[-1] < seen[0] - 2


def test_a_talk_reaches_an_older_talk_through_the_thing_they_share_and_no_further():
    g = Graph([ln("memory_episode:new", "chat_turn:now"), ln("memory_episode:new", "referent:oven"),
               ln("memory_episode:old", "referent:oven", 400), ln("memory_episode:old", "chat_turn:then", 400),
               ln("memory_episode:other", "chat_turn:then", 400)])
    warm = context_strengths(g, held("chat_turn:now"))
    assert warm["chat_turn:then"][1][0].via == "memory_episode:old" and MAX_STEPS == 4
    assert "memory_episode:other" not in warm


def test_a_record_with_no_diary_row_still_counts_as_stored_once():
    g = Graph([ln("orion_want:w", "chat_turn:1", 2), ln("orion_want:w", "referent:a", 3)])
    by_link = rank_things(["orion_want:w"], g, [], {}, T0, P)[0].own
    by_row = rank_things(["orion_want:w"], g, [], {"orion_want:w": T0 - 3 * H}, T0, P)[0].own
    assert by_link == pytest.approx(by_row)


def test_one_record_is_one_use_and_two_records_are_two():
    twice = Graph([ln("chat_turn:1", "referent:a"), ln("chat_turn:1", "referent:a")])
    two = Graph([ln("chat_turn:1", "referent:a"), ln("chat_turn:2", "referent:a")])
    assert len(twice.uses["referent:a"]) == 1 and twice.near["referent:a"] == {"chat_turn:1": 1.0}
    assert len(two.uses["referent:a"]) == 2
