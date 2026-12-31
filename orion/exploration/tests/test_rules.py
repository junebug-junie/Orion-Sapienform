"""C7 and C12 (issue #5157): what starts next, what is turned away, and how database time is released."""

from __future__ import annotations

import random
from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

from orion.exploration import rules
from orion.exploration.rules import DOMAINS, Start, db_time_left, draw_mode, due_domains, held_down, pick_start, why_refused
from orion.schemas.exploration import ExplorationRequestV1, ExplorationWorkV1
from orion.schemas.presence import PrimePresenceV1

NOW = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
RESTING = {"context_led": 0.4, "coverage": 0.4, "wandering": 0.2}
DAY = timedelta(days=1)


def start(ref, days_old=10.0, domain="memory", changed=None, period=None):
    at = NOW - timedelta(days=days_old)
    return Start(ref, domain, at, changed or at, period)


def work(work_id="w1", parent=None, depth=1, state="done", ref="memory_episode:a"):
    return ExplorationWorkV1(work_id=work_id, chain_id="c", parent_id=parent, domain="memory", start_ref=ref, mode="request",
                             depth=depth, why="x", limits_json={}, state=state, requested_at=NOW,
                             reason="x" if state in ("refused", "failed", "stopped") else None)


def ask(ref="memory_episode:b", kind="explorer"):
    return ExplorationRequestV1(start_ref=ref, kind=kind, why="x")


def test_database_time_is_released_evenly_carries_over_one_hour_and_never_passes_a_day():
    hours = lambda n: timedelta(hours=n)      # noqa: E731
    assert db_time_left([], NOW, per_day=600) == 25
    assert db_time_left([], NOW, per_day=600, first=30) == 30                # one look can always be the first
    assert db_time_left([(NOW - hours(0.5), 20.0, 0.0)], NOW, per_day=600) == pytest.approx(25 - 20 + 12.5)
    # Unused time stops at one hour's worth, or at what the looks at one time may take. So a restart, a quiet night or a raised budget starts no flood.
    for per_day, first, most in ((600, 30, 30), (1200, 30, 50), (1200, 120, 120)):
        for quiet in (hours(4), timedelta(days=9)):
            assert db_time_left([(NOW - quiet, 1.0, 0.0)], NOW, per_day=per_day, first=first) == most
    # What a look read beyond the purse is paid back by waiting, and 24 h never hold more than 600 s.
    assert db_time_left([(NOW - hours(2), 75.0, 0.0)], NOW, per_day=600) == pytest.approx(25 - 75 + 50)
    assert db_time_left([(NOW - hours(20), 590.0, 0.0)], NOW + hours(3), per_day=600) == pytest.approx(10)


def test_the_bill_for_a_quiet_stretch_is_paid_by_that_stretch():
    """Passes that start nothing are billed to the next look in one sum. 10 quiet hours at 24 s an hour released 500 s, so they leave no debt."""
    before = (NOW - timedelta(hours=10), 0.1, 0.0)
    assert db_time_left([before], NOW, per_day=1200, first=30, unbilled=240) == 50
    assert db_time_left([before, (NOW, 0.1, 240.0)], NOW, per_day=1200, first=30) == pytest.approx(49.9)
    # More than was released is a debt, before it is billed and after.
    assert db_time_left([before], NOW, per_day=1200, first=30, unbilled=560) == pytest.approx(49.9 + 500 - 560)
    assert db_time_left([before, (NOW, 0.0, 560.0)], NOW, per_day=1200, first=30) == pytest.approx(49.9 + 500 - 560)


def test_context_led_is_refused_until_the_replay_passes():
    assert rules.REPLAY_PASSED is False
    rng = random.Random(1)
    drawn = Counter(draw_mode(RESTING, rng) for _ in range(3000))
    assert set(drawn) == {"coverage", "wandering"}
    assert drawn["coverage"] / 3000 == pytest.approx(2 / 3, abs=0.04)
    assert set(draw_mode(RESTING, rng, replay_passed=True) for _ in range(200)) == set(RESTING)
    with pytest.raises(ValueError, match="context_led_waits"):
        pick_start("context_led", [start("a:b")], {}, {}, NOW, rng)
    assert why_refused(ask(), None, [], [], NOW, mode="context_led") == rules.CONTEXT_LED_WAITS


def test_a_domain_past_24_hours_goes_first_and_the_longest_wait_wins():
    fresh = {d: NOW - timedelta(hours=1) for d in DOMAINS}
    assert due_domains(fresh, NOW, DOMAINS) == []
    assert due_domains({**fresh, "body": NOW - DAY, "organ": NOW - 2 * DAY}, NOW, DOMAINS) == ["organ", "body"]
    never = dict(fresh)
    never.pop("intention")
    assert due_domains({**never, "organ": NOW - 9 * DAY}, NOW, DOMAINS) == ["intention", "organ"]
    assert due_domains({**never, "organ": NOW - 9 * DAY}, NOW, ["organ"]) == ["organ"]  # a domain with nothing in it is not due


def test_a_thing_with_no_links_is_still_visited_by_coverage():
    """Coverage knows nothing about links: every thing's turn comes."""
    starts, visited, rng = [start(f"memory_episode:{i}", 30 + i, period=3600) for i in range(5)], {}, random.Random(0)
    seen = []
    for hour in range(5):
        now = NOW + timedelta(hours=hour)
        got = pick_start("coverage", starts, visited, {}, now, rng)
        visited[got.ref] = now
        seen.append(got.ref)
    assert sorted(seen) == sorted(s.ref for s in starts) and seen[0] == "memory_episode:4"


def test_of_two_equal_starts_the_cheaper_goes_first():
    a, b = start("body:x", domain="body"), start("memory_episode:y")
    cost = {"body": 4.0, "memory": 0.5}
    rng = random.Random(0)
    assert pick_start("coverage", [a, b], {}, cost, NOW, rng) is b
    assert pick_start("due", [a, b], {}, cost, NOW, rng) is b
    # Waiting longer still wins a due look; in coverage cost divides.
    older = start("body:x", 20, domain="body")
    assert pick_start("due", [older, b], {}, cost, NOW, rng) is older
    assert pick_start("coverage", [older, b], {}, cost, NOW, rng) is b


def test_a_place_just_visited_is_held_until_its_source_could_change():
    hourly = start("a:b", period=3600.0)
    assert held_down(hourly, NOW - timedelta(minutes=59), NOW) and not held_down(hourly, NOW - timedelta(minutes=61), NOW)
    no_clock = start("a:b", changed=NOW - DAY)
    assert held_down(no_clock, NOW - timedelta(hours=23), NOW)                      # a timer does not free it
    assert not held_down(start("a:b", changed=NOW), NOW - timedelta(hours=23), NOW)  # a new record does
    visited = {"a:b": NOW - timedelta(hours=1)}
    for mode in ("coverage", "wandering", "due"):
        assert pick_start(mode, [no_clock], visited, {}, NOW, random.Random(0)) is None
    # The daily floor still reaches a domain where everything is held down.
    assert pick_start("due", [no_clock], {"a:b": NOW - DAY}, {}, NOW, random.Random(0)) is no_clock


def test_wandering_ignores_wait_and_cost():
    starts = [start(f"a:{i}", days_old=i + 1) for i in range(4)]
    rng = random.Random(3)
    got = Counter(pick_start("wandering", starts, {}, {}, NOW, rng).ref for _ in range(800))
    assert len(got) == 4 and min(got.values()) > 140


def test_the_limits_refuse_with_a_reason():
    parent = work(depth=3)
    assert why_refused(ask(), parent, [parent], [], NOW).startswith("too_deep: 4")
    parent = work(depth=1)
    kids = [work(f"k{i}", parent="w1", depth=2) for i in range(2)]
    assert why_refused(ask(), parent, [parent, *kids], [], NOW).startswith("enough_children")
    assert why_refused(ask(), parent, [parent, kids[0], work("k9", parent="w1", depth=2, state="refused")], [], NOW) is None
    assert why_refused(ask(), None, [work(str(i)) for i in range(12)], [], NOW).startswith("chain_full")
    recent = [("memory_episode:b", "explorer", NOW - timedelta(hours=23))]
    assert why_refused(ask(), None, [], recent, NOW).startswith("repeat")
    assert why_refused(ask(), None, [], recent, NOW + timedelta(hours=1)) is None
    assert why_refused(ask(kind="investigator"), None, [], [], NOW) == rules.ONLY_PRIME_INVESTIGATES


def test_the_hidden_fields_are_left_out_only_while_the_comparison_runs():
    row = {"work_id": "w", "mode": "coverage"}
    assert rules.public_work(row, ("mode",), hide=True) == {"work_id": "w"}
    assert rules.public_work(row, ("mode",), hide=False) == row


@pytest.mark.parametrize("saved, why", [
    ({"body": "idle"}, None), ({"body": "engaged"}, None), ({"body": "idle", "activation": "gathering"}, None),
    ({"body": "idle", "activation": "wake"}, "prime: wake"),
    ({"body": "strained"}, "prime: body strained"), ({"body": "strained", "activation": "gathering"}, "prime: body strained"),
    ({"body": "unknown"}, "prime: body unknown"), ({"body": None}, "prime: body blank"), ({"body": ""}, "prime: body blank"),
    ({"body": "feverish"}, "prime: body feverish"),
    ({"body": "idle", "presence": "off"}, "prime: off"), ({"body": "idle", "as_of": NOW - timedelta(seconds=46)}, "prime: off")])
def test_a_model_may_choose_at_rest_or_gathering_with_a_calm_body_and_never_otherwise(saved, why):
    state = PrimePresenceV1(**{"since": NOW - DAY, "as_of": NOW, "tick_sec": 15, "epoch": "e", **saved})
    assert rules.pick_refusal(state, NOW) == why


def test_with_no_saved_state_no_model_may_choose():
    assert rules.pick_refusal(None, NOW) == "prime: off"
