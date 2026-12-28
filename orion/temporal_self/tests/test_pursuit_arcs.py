"""The pursuit arc: from taking something up until it is finished, let go or stopped. It rests while paused, spans days, and carries Orion's
words only when they are known to be free of outside content. Rows go through the real adapter (sources.pursuit_moment)."""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.temporal_self import sources as S
from orion.temporal_self.arcs import (LANE_RULES, PURSUIT_ENDS, PURSUIT_GOES_ON, PURSUIT_RESTS, PURSUIT_WORDS_MARKED, PURSUIT_WORDS_UNCHECKED,
                                      _covers, ReducerConfig, advance_clock, drain_closed_days, fold, initial_state)
from orion.temporal_self.body import NO_BODY_KINDS
from orion.temporal_self.day_block import render_closed_day_block
from orion.temporal_self.frame import build_frame
from orion.temporal_self.tests.fixtures import T0, at
from orion.temporal_self.tests.test_pursuit_moment_source import _row

POND = "why does the pond freeze"
DAY = 24 * 60


def evs(*moments):
    """(minutes after T0, verdict, more columns)"""
    return S.adapt("pursuit_moment", [_row(moment_id=f"pmoment_{i}", verdict=v, at=at(m), **{"words": POND, **more}) for i, (m, v, more) in enumerate(moments)])


def pursuits(state):
    return sorted((a for a in state.arcs.values() if a.kind == "pursuit"), key=lambda a: (a.began_at, a.arc_id))


def folded(*moments):
    return fold(initial_state(), events=evs(*moments))


def test_every_verdict_has_one_meaning_for_the_arc():
    parts = (PURSUIT_ENDS, PURSUIT_RESTS, PURSUIT_GOES_ON, {"turn_ended"})
    assert sum(map(len, parts)) == len(S.PURSUIT_VERDICT_WORDS) and frozenset().union(*parts) == set(S.PURSUIT_VERDICT_WORDS)
    assert "pursuit" in LANE_RULES


@pytest.mark.parametrize("ending", ["finished", "let_go", "stopped"])
def test_it_opens_rests_goes_on_and_closes(ending):
    (arc,) = pursuits(folded((0, "opened", {}), (5, "paused", {})))
    assert (arc.status, arc.subject_ref, arc.subject_label) == ("suspended", "pursuit:pursuit_aaaaaaaaaaaa", POND)
    (arc,) = pursuits(folded((0, "opened", {}), (5, "paused", {}), (60, "picked_up", {}), (70, "waiting", {})))
    assert (arc.status, arc.attention_returns, arc.last_seen_at) == ("open", 1, at(70))
    (arc,) = pursuits(folded((0, "opened", {}), (5, "paused", {}), (60, "picked_up", {}), (70, ending, {}), (71, "turn_ended", {"self_started": True})))
    assert (arc.status, arc.closed_reason, arc.ended_at, len(arc.evidence_refs)) == ("closed", "process_ended", at(70), 4)
    assert all(ref.startswith("orion_pursuit_moment:") for ref in arc.evidence_refs)
    assert arc.cumulative_dwell_sec == 0, "a pursuit is not a stretch of work"


def test_an_end_or_a_rest_with_no_known_beginning_opens_nothing_and_a_pick_up_does():
    assert not pursuits(folded((0, "finished", {}))) and not pursuits(folded((0, "paused", {})))
    assert pursuits(folded((0, "picked_up", {})))[0].status == "open"


def test_the_label_holds_orions_words_only_when_they_are_known_to_be_clean():
    unchecked, clean, marked = {"words_mark": None}, {"words_mark": "clean"}, {"words_mark": "marked"}
    assert pursuits(folded((0, "opened", unchecked)))[0].subject_label == PURSUIT_WORDS_UNCHECKED
    assert pursuits(folded((0, "opened", unchecked), (9, "picked_up", clean)))[0].subject_label == POND
    s = folded((0, "opened", unchecked), (9, "picked_up", marked))
    assert pursuits(s)[0].subject_label == PURSUIT_WORDS_MARKED and "pond" not in s.model_dump_json()


def test_it_spans_days_and_keeps_resting_and_a_wait_never_goes_stale():
    late = at(20 * DAY)
    s, days = drain_closed_days(advance_clock(folded((0, "opened", {}), (5, "waiting", {"next_kind": "at", "wake_at": at(30 * DAY)})), late))
    (arc,) = pursuits(s)
    assert (arc.status, arc.last_seen_at, arc.carried_from_previous_day) == ("open", at(5), True)
    (first,) = [a for a in days[0].arcs if a.kind == "pursuit"]
    assert first.closed_reason == "day_boundary" and "1 pursuit" in render_closed_day_block(days[0]).text

    s, _ = drain_closed_days(advance_clock(folded((0, "opened", {}), (5, "paused", {})), at(3 * DAY)))
    assert pursuits(s)[0].status == "suspended"
    s = fold(s, events=S.adapt("pursuit_moment", [_row(moment_id="pmoment_9", verdict="picked_up", at=at(3 * DAY + 5), words=POND)]))
    assert [(a.status, a.attention_returns) for a in pursuits(s)] == [("open", 1)]


def test_one_that_rests_too_long_closes_at_its_last_row_and_a_later_pick_up_opens_a_new_one():
    cfg = ReducerConfig()
    past = at(5) + timedelta(seconds=cfg.pursuit_rest_sec)
    s, _ = drain_closed_days(advance_clock(folded((0, "opened", {}), (5, "starved", {})), past - timedelta(minutes=1)))
    assert pursuits(s)[0].status == "suspended"
    s = advance_clock(s, past + timedelta(minutes=1))
    assert pursuits(s)[0].closed_reason == "return_window_expired"
    s = fold(s, events=S.adapt("pursuit_moment", [_row(moment_id="pmoment_9", verdict="picked_up", at=past + timedelta(minutes=9), words=POND)]))
    assert [a.status for a in pursuits(s)] == ["closed", "open"]


def test_it_is_in_the_frame_and_never_the_arc_orion_is_in():
    s = folded((0, "opened", {}))
    frame = build_frame(s, T0 + timedelta(minutes=1))
    assert [a.kind for a in frame.arcs_today] == ["pursuit"] and frame.active_arc is None
    assert not _covers(s, pursuits(s)[0], T0, ReducerConfig()) and "pursuit" in NO_BODY_KINDS


def test_two_at_once_stay_two():
    a, b = evs((0, "opened", {})), S.adapt("pursuit_moment", [_row(moment_id="pmoment_b", pursuit_id="pursuit_bbbbbbbbbbbb", at=at(1), words="a kite")])
    s = fold(initial_state(), events=[*a, *b])
    assert [x.subject_label for x in pursuits(s)] == [POND, "a kite"]
