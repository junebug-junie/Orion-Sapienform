"""The turn rules over 30 synthetic days: the kinds take turns, one hand a day for 14 days, no memory twice in 3 days."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from evals.reverie_turns_replay import replay
from orion.schemas.reverie import REVERIE_SEED_KINDS

START = datetime(2026, 11, 25, 6, 0, tzinfo=timezone.utc)
TIMES = [START + timedelta(days=d, hours=h) for d in range(30) for h in (0, 2, 5, 9, 12, 15, 18, 21)]
MEMORIES = [(f"episode_memory:{i}", START - timedelta(days=40) + timedelta(hours=8 * i)) for i in range(200)]


def test_with_the_dice():
    r = replay(TIMES, MEMORIES, dice=True)
    assert set(r["sent"]) == set(REVERIE_SEED_KINDS)
    assert r["most_sent_in_24h"] <= 3 and r["most_dice_in_24h"] == 1
    assert 12 < r["dice_days"] < 14 and 12 <= r["sent"]["dice"] <= 14
    assert r["anchor_repeats_within_rest"] == 0


def test_without_the_dice_every_kind_still_gets_a_turn():
    r = replay(TIMES, MEMORIES, dice=False)
    assert set(r["sent"]) == set(REVERIE_SEED_KINDS) - {"dice"} and r["most_sent_in_24h"] <= 3
    assert max(r["sent"].values()) - min(r["sent"].values()) <= 20


def test_when_no_memory_is_rested_the_others_get_the_turn():
    r = replay(TIMES, MEMORIES[:2], dice=False)
    assert r["no_anchor"] > 0 and len(r["sent"]) > 1 and r["anchor_repeats_within_rest"] == 0
