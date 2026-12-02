"""The replay eval's pure parts: discount replay in episode order, the summary, and the go-live check."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from goal_episode_verdict_replay import (  # noqa: E402
    Replayed,
    baseline_check,
    expected_completion,
    flip_ready,
    go_live_ok,
    replay_discounts,
    summarize,
)

from orion.attention.field_attention.goal_verdict import EpisodeVerdict  # noqa: E402

T = datetime(2026, 12, 1, tzinfo=timezone.utc)


def ep(i: int, verdict: str | None) -> Replayed:
    v = EpisodeVerdict(verdict, "", 1, 1 if verdict == "completed" else 0) if verdict else None
    return Replayed(f"e{i}", "world:chat", T + timedelta(hours=i), v)


def test_replay_sets_after_three_failures_and_clears_on_completed():
    eps = [ep(0, "failed"), ep(1, "failed"), ep(2, "void"), ep(3, "failed"), ep(4, "completed"), ep(5, None)]
    replay_discounts(eps)
    assert [e.discount_after for e in eps] == [0.0, 0.0, 0.0, 0.8, 0.0, None]
    s = summarize(eps, {"e0": 1, "e1": 1, "e2": 1, "e3": 1, "e4": 2})["world:chat"]
    assert (s.episodes, s.with_acts, s.discounted) == (6, 5, 1)
    assert s.counts == {"completed": 1, "failed": 3, "void": 1, "no_verdict": 1}
    assert s.completed_share == 0.25 and go_live_ok(s)


def test_go_live_fails_when_almost_everything_completes_or_nothing_is_graded():
    eps = [ep(i, "completed") for i in range(19)] + [ep(19, "failed")]
    replay_discounts(eps)
    assert not go_live_ok(summarize(eps, {})["world:chat"])  # 0.95 > 0.90
    assert not go_live_ok(summarize([ep(0, None)], {})["world:chat"])  # no graded episode: no evidence


def test_flip_needs_twenty_graded_episodes_over_fourteen_days_not_just_the_share():
    # Orion's review of #4106, Q6: the share check alone passes at Juniper's own reply habit.
    few = [ep(i, "completed" if i % 2 else "failed") for i in range(11)]
    s = summarize(few, {})["world:chat"]
    assert go_live_ok(s)
    assert flip_ready(s, 30.0) == (False, "11 graded episodes, needs 20")
    many = [ep(i, "completed" if i % 2 else "failed") for i in range(24)]
    s = summarize(many, {})["world:chat"]
    assert flip_ready(s, 6.9) == (False, "6.9 days of episodes, needs 14")
    assert flip_ready(s, 14.0) == (True, "ok")
    only_completed = summarize([ep(i, "completed") for i in range(24)], {})["world:chat"]
    assert flip_ready(only_completed, 30.0)[0] is False


def test_expected_completion_and_the_baseline_z():
    assert expected_completion([0.5, 0.5]) == 0.75
    assert expected_completion([0.5, None]) is None
    n, obs, exp, z = baseline_check([(True, 0.5), (False, 0.5), (True, 0.5), (False, 0.5)])
    assert (n, obs, exp, z) == (4, 2, 2.0, 0.0)  # exactly what the base rates predict: the verdict adds nothing
    assert baseline_check([])[3] is None
