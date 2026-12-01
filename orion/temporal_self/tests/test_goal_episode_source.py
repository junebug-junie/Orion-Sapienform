"""goal_episode: one goal episode that got its verdict (act consequence bets Patch 2, #3953). Pure."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.integration.organs import load_organs
from orion.temporal_self import sources as S

T = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)


def row(**kw):
    base = {"episode_id": "episode-artifact-1", "field_target_id": "world:chat", "first_artifact_id": "artifact-1",
            "first_ts": T - timedelta(hours=3), "last_ts": T - timedelta(hours=3) + timedelta(minutes=38),
            "verdict": "completed", "verdict_at": T, "acts_n": 4, "acts_used_n": 3, "failure_discount_after": 0.0,
            "verdict_detail_json": {"reason": "an act landed", "acts": [{"act_id": "a1"}, {"act_id": "a2"}],
                                    "now_cites": ["chat_turn:77"]}}
    base.update(kw)
    return base


def test_a_verdict_becomes_one_experience_at_its_verdict_time():
    ev = S.goal_episode(row())
    assert ev.event_id == "goal_episode:episode-artifact-1"
    assert ev.source_kind == "goal_episode" and ev.source_table == "field_goal_episode"
    assert ev.occurred_at == T and ev.verdict == "completed"
    assert ev.label == "I wanted world:chat for 38 min; 4 act(s) served it, 3 landed: completed (an act of mine landed)"
    # The serving acts, the first announcement, and what the producer's now cites said the want was about.
    assert ev.related_refs == ["act:a1", "act:a2", "field_goal:artifact-1", "chat_turn:77"]
    assert ev.payload["failure_discount_after"] == 0.0 and ev.payload["reason"] == "an act landed"
    assert "goal_episode" not in load_organs().magnitude_rule  # no magnitude: salience NULL in the now


def test_void_and_failed_say_so_in_plain_words():
    assert S.goal_episode(row(verdict="void", acts_used_n=0)).label.endswith(
        ": void (no verdict, Juniper is rarely there at that hour)")
    ev = S.goal_episode(row(verdict="failed", acts_used_n=0, failure_discount_after=0.8,
                            verdict_detail_json='{"reason": "no serving act landed", "acts": []}'))
    assert ev.verdict == "failed" and ev.payload["failure_discount_after"] == 0.8 and ev.related_refs == [
        "field_goal:artifact-1"]


def test_no_verdict_no_experience():
    assert S.goal_episode(row(verdict=None)) is None
    assert S.goal_episode(row(verdict_at=None)) is None
    assert S.goal_episode(row(verdict="proposed")) is None


def test_goal_episode_belongs_to_the_field_goals_organ_and_never_folds_into_an_arc():
    assert load_organs().organ_of["goal_episode"] == "field_goals"
    assert "goal_episode" in S.EXPERIENCE_ONLY_KINDS and "field_goal_episode" in S.EXPERIENCE_ONLY_TABLES
