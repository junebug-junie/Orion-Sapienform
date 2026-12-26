"""The replay eval's pure parts: discount replay in episode order, the summary, and the go-live check."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from goal_episode_verdict_replay import (  # noqa: E402
    Replayed,
    baseline_check,
    baseline_pairs,
    expected_completion,
    failed_with_low_rate_act,
    flip_conditions,
    flip_label_preview,
    flip_ready,
    flip_ready_live,
    live_written,
    go_live_ok,
    graded_span_days,
    replay_discounts,
    summarize,
)

from orion.attention.field_attention.goal_verdict import EpisodeVerdict, ServingAct  # noqa: E402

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
    assert flip_ready(s, 30.0) == (False, ">= 20 graded episodes (11)")
    assert flip_ready(s, 6.9) == (False, ">= 20 graded episodes (11); graded span >= 14 days (6.9 days)")
    many = [ep(i, "completed" if i % 2 else "failed") for i in range(24)]
    s = summarize(many, {})["world:chat"]
    assert flip_ready(s, 6.9) == (False, "graded span >= 14 days (6.9 days)")
    assert flip_ready(s, 14.0) == (True, "ok")
    only_completed = summarize([ep(i, "completed") for i in range(24)], {})["world:chat"]
    assert flip_ready(only_completed, 30.0)[0] is False


def test_expected_completion_and_the_baseline_z():
    assert expected_completion([0.5, 0.5]) == 0.75
    assert expected_completion([0.5, None]) is None
    n, obs, exp, z = baseline_check([(True, 0.5), (False, 0.5), (True, 0.5), (False, 0.5)])
    assert (n, obs, exp, z) == (4, 2, 2.0, 0.0)  # exactly what the base rates predict: the verdict adds nothing
    assert baseline_check([])[3] is None


class _Act:
    def __init__(self, actor, outcome, closed=True):
        self.actor, self.outcome_value, self.closed_at = actor, outcome, (T if closed else None)


def test_the_baseline_keeps_void_as_a_miss_and_skips_episodes_with_open_acts():
    # Review of the r1 commit: dropping void keeps low-rate hits and drops low-rate misses, biasing z upward.
    done = EpisodeVerdict("completed", "", 1, 1)
    void = EpisodeVerdict("void", "", 1, 0)
    rows = [(done, [_Act("hub.chat_reply", 1.0)]),
            (void, [_Act("hub.chat_reply", 0.0)]),
            (done, [_Act("hub.chat_reply", 1.0), _Act("hub.chat_reply", None, closed=False)]),
            (None, [_Act("hub.chat_reply", None, closed=False)])]
    pairs = baseline_pairs(rows, {"hub.chat_reply": 0.5})
    assert pairs == [(True, 0.5), (False, 0.5)]


def test_the_flip_span_counts_graded_episodes_only():
    eps = [ep(0, "failed"), ep(24, "completed"), ep(400, None), ep(500, "void")]
    assert graded_span_days(eps) == 1.0
    assert graded_span_days([ep(0, "failed")]) == 0.0


def test_every_flip_condition_is_listed_with_its_own_pass_or_fail():
    # Orion r3 on #4106, Q5: the first failing condition must not hide the others.
    s = summarize([ep(i, "completed" if i % 2 else "failed") for i in range(11)], {})["world:chat"]
    assert [(name, ok) for name, ok, _ in flip_conditions(s, 7.0)] == [
        ("both completed and failed verdicts", True), ("completed share <= 0.90", True),
        (">= 20 graded episodes", False), ("graded span >= 14 days", False)]


def test_a_failed_verdict_with_a_night_act_is_counted():
    # Orion r3 on #4106, Q4: void is all-or-nothing, so a 03:00 act's silence can sit inside a failed verdict.
    failed = EpisodeVerdict("failed", "", 2, 0)
    night, evening = ServingAct("n", True, 0.0, 0.02), ServingAct("e", True, 0.0, 0.22)
    assert failed_with_low_rate_act(failed, [night, evening])
    assert not failed_with_low_rate_act(failed, [evening])
    assert not failed_with_low_rate_act(EpisodeVerdict("completed", "", 2, 1), [night, evening])
    assert not failed_with_low_rate_act(failed, [ServingAct("u", True, None, 0.02)])  # ungraded acts do not count


def test_the_flip_needs_live_written_verdicts_not_only_re_graded_history():
    # Orion r4 on #4106, Q1: after a rule bump the re-graded history can pass at once while no live row has the rule.
    s = summarize([ep(i, "completed" if i % 2 else "failed") for i in range(24)], {})["world:chat"]
    assert flip_ready(s, 14.0) == (True, "ok")
    assert flip_ready_live(s, 14.0, None, 0.0) == (False, "live: no verdict written under rule v1")
    few = live_written([("world:chat", "failed", T), ("world:chat", "completed", T + timedelta(days=2))])["world:chat"]
    ok, why = flip_ready_live(s, 14.0, summarize(few, {})["world:chat"], graded_span_days(few))
    assert not ok and why.startswith("live: >= 20 graded episodes (2)")
    many = live_written([("world:chat", "completed" if i % 2 else "failed", T + timedelta(days=i * 0.7))
                         for i in range(24)])["world:chat"]
    assert flip_ready_live(s, 14.0, summarize(many, {})["world:chat"], graded_span_days(many)) == (True, "ok")


def test_the_flip_preview_prints_the_failed_line_with_and_without_the_shadow_clause():
    in_shadow, no_cut, cut = flip_label_preview("world:chat", 32, 1)
    head = "I wanted world:chat for 32 min; 1 act(s) served it, 0 landed: failed (none of my acts landed; "
    assert in_shadow == head + "shadow grade, my attention does not use it yet)"
    assert no_cut == head + "no attention cut was set as of this verdict)"
    assert cut == head + "a 20% attention cut was set as of this verdict, and it fades)"
