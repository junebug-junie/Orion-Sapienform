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
    assert ev.label == ("I wanted world:chat for 38 min; 4 act(s) served it, 3 landed: completed (an act of mine landed;"
                        " shadow grade, my attention does not use it yet)")
    # The serving acts, the first announcement, and what the producer's now cites said the want was about.
    assert ev.related_refs == ["act:a1", "act:a2", "field_goal:artifact-1", "chat_turn:77"]
    assert ev.payload["failure_discount_after"] == 0.0 and ev.payload["reason"] == "an act landed"
    assert "goal_episode" not in load_organs().magnitude_rule  # no magnitude: salience NULL in the now


def test_void_and_failed_say_so_in_plain_words():
    assert S.goal_episode(row(verdict="void", acts_used_n=0)).label.endswith(
        ": void (no verdict, Juniper is rarely there at that hour; shadow grade, my attention does not use it yet)")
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


def test_a_failed_verdict_reads_as_shadow_until_the_grader_says_the_discount_is_live():
    # Orion r3 on #4106, Q1: while the discount is in shadow, "failed" must not read as acted on.
    shadow = S.goal_episode(row(verdict="failed", acts_n=2, acts_used_n=0,
                                verdict_detail_json={"reason": "no serving act landed", "discount_shadow": True}))
    assert shadow.label == ("I wanted world:chat for 38 min; 2 act(s) served it, 0 landed: failed (none of my acts"
                            " landed; shadow grade, my attention does not use it yet)")
    assert shadow.payload["discount_shadow"] is True
    assert len(shadow.label) < S.LABEL_MAX  # never clipped
    live = S.goal_episode(row(verdict="failed", acts_used_n=0, verdict_detail_json={"discount_shadow": False}))
    assert live.label.endswith(": failed (none of my acts landed; no attention cut was set as of this verdict)")
    assert live.payload["discount_shadow"] is False
    from orion.sky_trail.verdicts import severity_of

    assert severity_of("failed", live.payload) is None  # out of shadow, but this miss cut nothing
    assert severity_of("failed") is None  # neutral colour either way: an outcome of wanting, not breakage


def test_out_of_shadow_the_line_says_what_the_stored_discount_is():
    # Orion r2 on PR #5980: the flag alone would claim a use that changed nothing.
    from orion.sky_trail.verdicts import severity_of

    def live(**kw):
        return S.goal_episode(row(verdict_detail_json={"discount_shadow": False}, **kw))

    cut = live(verdict="failed", acts_used_n=0, failure_discount_after=0.346)
    # Orion r3: the stored cut is not decayed, so the line dates it and says it fades. Never "is set".
    assert cut.label.endswith("failed (none of my acts landed; a 35% attention cut was set as of this verdict, and it fades)")
    assert severity_of("failed", cut.payload) == "amber"
    # A void verdict carries the cut forward; a completed one clears it and says nothing about it.
    assert "; a 80% attention cut was set as of this verdict" in live(verdict="void", acts_used_n=0, failure_discount_after=0.8).label
    assert live().label.endswith(": completed (an act of mine landed)")
    # A discount the row does not hold is not claimed either way.
    unknown = live(verdict="failed", acts_used_n=0, failure_discount_after=None)
    assert unknown.label.endswith(": failed (none of my acts landed)") and severity_of("failed", unknown.payload) is None
    longest = live(verdict="void", field_target_id="x" * 200, acts_n=100, acts_used_n=0, failure_discount_after=0.8)
    assert len(longest.label) < S.LABEL_MAX and longest.label.endswith("as of this verdict, and it fades)")
    # Orion's now cuts at NOW_LABEL_MAX, shorter than LABEL_MAX: the words must survive there too, for a long, busy want.
    from orion.temporal_self.now import now_label

    ended = datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)
    for verdict in ("failed", "void"):
        busy = live(verdict=verdict, field_target_id="world:chat", first_ts=ended - timedelta(minutes=999), last_ts=ended,
                    acts_n=99, acts_used_n=0, failure_discount_after=0.8)
        assert now_label("goal_episode", busy.label, busy.verdict, busy.payload).endswith("and it fades)")
