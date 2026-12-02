"""Goal episode verdict and failure discount rules (act consequence bets Patch 2, #3953). Pure, no I/O."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.attention.field_attention import goal_verdict as gv
from orion.attention.field_attention.goal_verdict import (
    COMPLETED,
    FAILED,
    VOID,
    ServingAct,
    effective_discount,
    grade_episode,
    next_discount,
    replay_discount_states,
)

T = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def act(i: int, outcome=None, closed=True, rate=None) -> ServingAct:
    return ServingAct(act_id=f"a{i}", closed=closed, outcome_value=outcome, reply_base_rate=rate)


# --------------------------------------------------------------------------- the verdict


def test_no_serving_act_means_no_verdict():
    assert grade_episode([]) is None


def test_one_landed_act_completes_even_while_another_is_open():
    v = grade_episode([act(1, 0.0), act(2, 1.0), act(3, None, closed=False)])
    assert (v.verdict, v.acts_n, v.acts_used_n) == (COMPLETED, 3, 1)


def test_waits_while_an_act_is_open_and_none_landed():
    assert grade_episode([act(1, 0.0), act(2, None, closed=False)]) is None


def test_settled_with_no_hit_fails_when_juniper_is_usually_there():
    v = grade_episode([act(1, 0.0, rate=0.02), act(2, 0.0, rate=0.22)])
    assert (v.verdict, v.acts_used_n) == (FAILED, 0)


def test_void_only_when_every_graded_act_fell_where_she_rarely_replies():
    assert grade_episode([act(1, 0.0, rate=0.02), act(2, 0.0, rate=0.09)]).verdict == VOID
    # The cut is strict: a rate of exactly 0.1 is not "rarely".
    assert grade_episode([act(1, 0.0, rate=0.1)]).verdict == FAILED
    # No rate (another signal, or under 7 days of history) is never read as "away".
    assert grade_episode([act(1, 0.0, rate=None)]).verdict == FAILED


def test_settled_acts_that_were_all_voided_give_a_void_episode():
    v = grade_episode([act(1, None), act(2, None)])
    assert v.verdict == VOID and v.acts_n == 2


def test_a_fractional_outcome_is_not_a_hit():
    assert grade_episode([act(1, 0.6, rate=0.5)]).verdict == FAILED


# --------------------------------------------------------------------------- the discount


def hist(*verdicts: str, start: datetime = T - timedelta(days=1), step=timedelta(hours=1)):
    return [(v, start + i * step) for i, v in enumerate(verdicts)]


def test_three_failures_set_the_discount_to_the_failed_share_clamped():
    # 3 of 3 failed: share 1.0, capped at 0.8 (keeps 20% of the priority).
    assert next_discount(FAILED, hist(FAILED, FAILED, FAILED), prev_discount=None, prev_at=None, now=T) == 0.8
    # 3 failed after 7 completed: share 0.3.
    h = hist(*([COMPLETED] * 7 + [FAILED] * 3))
    assert next_discount(FAILED, h, prev_discount=0.0, prev_at=T - timedelta(hours=5), now=T) == pytest.approx(0.3)
    # 3 failed after 17 completed: share 0.15, floored at 0.2.
    h = hist(*([COMPLETED] * 17 + [FAILED] * 3), step=timedelta(minutes=30))
    assert next_discount(FAILED, h, prev_discount=0.0, prev_at=T - timedelta(hours=5), now=T) == pytest.approx(0.2)


def test_two_failures_are_not_enough():
    assert next_discount(FAILED, hist(FAILED, FAILED), prev_discount=None, prev_at=None, now=T) == 0.0
    assert next_discount(FAILED, hist(FAILED, COMPLETED, FAILED, FAILED), prev_discount=0.0,
                         prev_at=T - timedelta(hours=1), now=T) == 0.0


def test_only_verdicts_inside_fourteen_days_count():
    old = [(FAILED, T - timedelta(days=15)), (FAILED, T - timedelta(days=14, hours=1))]
    assert next_discount(FAILED, old + [(FAILED, T)], prev_discount=None, prev_at=None, now=T) == 0.0


def test_one_completed_clears_it():
    assert next_discount(COMPLETED, hist(FAILED, FAILED, FAILED, COMPLETED), prev_discount=0.8,
                         prev_at=T - timedelta(hours=1), now=T) == 0.0


def test_void_carries_the_state_and_its_clock():
    prev_at = T - timedelta(hours=80)  # one full 72 h period ago
    assert next_discount(VOID, hist(FAILED, FAILED, FAILED), prev_discount=0.8, prev_at=prev_at, now=T) == 0.4


def test_a_failure_that_does_not_complete_a_run_carries_the_decayed_state():
    # State 0.8 set 5 days ago, then a completed... would clear; here the run rolled out of the window instead.
    h = [(FAILED, T - timedelta(days=13)), (COMPLETED, T - timedelta(days=12)), (FAILED, T)]
    assert next_discount(FAILED, h, prev_discount=0.8, prev_at=T - timedelta(days=4), now=T) == pytest.approx(0.4)


def test_halves_once_per_full_72_hours_without_a_verdict():
    assert effective_discount(0.8, T, T + timedelta(hours=71)) == 0.8
    assert effective_discount(0.8, T, T + timedelta(hours=72)) == 0.4
    assert effective_discount(0.8, T, T + timedelta(hours=144)) == 0.2
    assert effective_discount(0.8, T, T + timedelta(hours=216)) == 0.1
    assert effective_discount(None, T, T) == 0.0 and effective_discount(0.5, None, T) == 0.0


def test_replay_runs_in_episode_order_and_a_void_carries_without_resetting():
    t = [T + timedelta(hours=i) for i in range(6)]
    assert replay_discount_states([(COMPLETED, t[0]), (FAILED, t[1]), (FAILED, t[2]), (FAILED, t[3]), (VOID, t[4]),
                                   (COMPLETED, t[5])]) == [0.0, 0.0, 0.0, 0.75, 0.75, 0.0]  # 3 failed of 4
    # An early completed episode cannot undo later failures: its place is first, so it only joins the share.
    assert replay_discount_states([(COMPLETED, t[0]), (FAILED, t[1]), (FAILED, t[2]), (FAILED, t[3])])[-1] == 0.75


def test_replay_halves_across_a_long_gap_between_episodes():
    states = replay_discount_states([(FAILED, T), (FAILED, T + timedelta(hours=1)), (FAILED, T + timedelta(hours=2)),
                                     (VOID, T + timedelta(hours=2 + 73))])
    assert states == [0.0, 0.0, 0.8, 0.4]


def test_the_stored_state_never_exceeds_the_cap():
    assert effective_discount(0.95, T, T) == 0.8


# --------------------------------------------------------------------------- the act -> target map


def test_the_shipped_map_binds_world_chat_to_say_replies_and_outreach_only():
    targets = gv.load_act_targets()
    assert set(targets) == {"world:chat"}
    t = targets["world:chat"]
    assert t.verb == "say" and t.actors == frozenset({"hub.chat_reply", "hub.outreach"})
    assert t.now_evidence_kinds == ("chat_turn",)


def test_the_map_evidence_kinds_are_real_temporal_source_kinds():
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind

    for t in gv.load_act_targets().values():
        assert set(t.now_evidence_kinds) <= set(get_args(TemporalSourceKind))


def test_the_map_agrees_with_rung_3_workspace_binding():
    # orion/grammar/act_ledger.py ACT_ANSWERS_WORKSPACE_REFS stamps an act with the winner it answers. An actor in
    # both maps must name the same target, so the two binds cannot drift apart.
    from orion.grammar.act_ledger import ACT_ANSWERS_WORKSPACE_REFS

    for target in gv.load_act_targets().values():
        for actor in target.actors:
            refs = ACT_ANSWERS_WORKSPACE_REFS.get(actor)
            assert refs is None or target.target_id in refs, (actor, refs)


@pytest.mark.parametrize("doc", [
    {"targets": {"world:chat": {"verb": "say"}}},
    {"targets": {"world:chat": {"actors": ["hub.chat_reply"]}}},
    {"targets": {"world:chat": "say"}},
])
def test_a_malformed_map_entry_raises(doc):
    with pytest.raises(ValueError):
        gv.parse_act_targets(doc)


def test_the_void_cut_can_be_moved_for_the_replay_only():
    # Orion's review of #4106, Q2: the eval asks what flips at another cut; the grader keeps VOID_REPLY_BASE_RATE.
    from orion.attention.field_attention.goal_verdict import ServingAct, grade_episode

    acts = [ServingAct("a1", True, 0.0, reply_base_rate=0.12)]
    assert grade_episode(acts).verdict == "failed"
    assert grade_episode(acts, void_rate=0.15).verdict == "void"
