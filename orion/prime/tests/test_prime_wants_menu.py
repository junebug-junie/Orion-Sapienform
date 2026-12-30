"""The wants Prime could take up that nothing offered (orion/prime/wants_menu.py). Pure."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from orion.prime import wants_menu as wm
from orion.prime.wants import goal_ref_of, want_id_of

T = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
DAY = date(2026, 12, 30)


def wid(n):
    return f"want_{n:012x}"


def event(n, action="spoke", status="active", at=T - timedelta(days=9), **kw):
    return {"event_id": f"e{n}-{action}", "want_id": wid(n), "action": action, "words": f"want number {n}", "status": status, "at": at, "stored_at": at,
            "supersedes_event_id": None if action == "spoke" else f"e{n}-spoke", **kw}


SAID = [event(n) for n in range(40)]


def ids(listed):
    return [w.want_id for w in listed.wants]


def test_held_wants_come_first_and_the_rest_come_round_by_the_day():
    events = [*SAID, event(7, "held", at=T - timedelta(days=1)), event(9, "held", at=T - timedelta(days=3))]
    days = [wm.draw(events, busy=(), day=DAY + timedelta(days=d)) for d in range(60)]
    assert all(ids(got)[:2] == [wid(9), wid(7)] and len(got.wants) == wm.SHOWN and got.open_wants == 40 for got in days)
    assert wm.draw(list(reversed(events)), busy=(), day=DAY) == days[0]             # the same all day, in whatever order the rows come
    assert {i for got in days for i in ids(got)} == {wid(n) for n in range(40)}     # none is left out for good


def test_with_five_held_every_other_want_still_comes_round():
    events = [*(event(n) for n in range(234)), *(event(n, "held", at=T - timedelta(days=1)) for n in range(5))]
    seen = [set(ids(wm.draw(events, busy=(), day=DAY + timedelta(days=d)))) for d in range(180)]
    assert all({wid(n) for n in range(5)} < got and len(got) == 8 for got in seen)
    assert set().union(*seen) == {wid(n) for n in range(234)}
    # A want said or settled meanwhile moves the others by its own place only.
    assert len(set(ids(wm.draw([*events, event(999, at=T)], busy=(), day=DAY))) & seen[0]) >= 7


def test_a_held_want_whose_plan_came_due_is_listed_again():
    events = [event(5), event(5, "held", at=T - timedelta(days=9)),
              event(5, "waiting", at=T - timedelta(days=8), wait_for="next_touch", supersedes_event_id="e5-held")]
    assert ids(wm.draw(events, busy=(), day=DAY)) == []
    assert ids(wm.draw(events, busy=(), day=DAY, offers=[{"want_id": wid(5), "offered_at": T - timedelta(days=5)}])) == [wid(5)]


def test_what_is_over_waits_or_comes_another_way_is_not_listed():
    events = [event(1), event(2), event(2, "met", "met"), event(3), event(3, "dropped", "dropped"), event(4), event(5),
              event(5, "held", at=T - timedelta(days=2)), event(5, "waiting", at=T - timedelta(days=1), wait_for="next_touch", supersedes_event_id="e5-held")]
    got = wm.draw(events, busy={wid(4)}, day=DAY)
    assert ids(got) == [wid(1)] and got.open_wants == 1


def test_a_long_or_odd_want_stays_one_quoted_line_and_the_rest_are_counted():
    listed = wm.draw([event(n, words="look\nat   this " + "x" * 900) for n in range(9)], busy=(), day=DAY)
    lines = wm.frame_lines(listed.wants, listed.open_wants - len(listed.wants), T)
    assert len(lines) == wm.SHOWN + 1 and all("\n" not in line and len(line) < 340 for line in lines)
    assert ": > look at this" in lines[0] and lines[-1].startswith("- 1 more not shown today")
    assert wm.frame_lines([], 0, T) is None


def test_a_line_says_where_the_want_was_said_and_marks_a_graded_prompt():
    [want] = wm.draw([event(1)], busy=(), day=DAY).wants
    line = lambda said_in: wm.frame_lines([want.model_copy(update={"said_in": said_in})], 0, T)[0]  # noqa: E731
    assert "(not held, said 9 days ago in a turn of kind chat): >" in line("chat")
    assert "said 9 days ago into a graded prompt (curiosity self sense eval)" in line("curiosity_self_sense_eval")
    assert "in a turn of kind session roundup)" in line("session_roundup:session-roundup-20261223T0200") and "in a turn with no record" in line(None)


def test_a_want_said_only_into_a_graded_prompt_is_listed_only_while_it_is_held():
    """Orion's rule (review of PR #6079)."""
    said_in = {"g": "curiosity_self_sense_eval", "g2": "curiosity_self_sense_eval:run-3", "c": "chat", "lost": None}
    events = [event(1, turn_corr="g"), event(2, turn_corr="g2"), event(2, "held", at=T - timedelta(days=1), turn_corr="c"), event(3, turn_corr="c"),
              event(4, turn_corr="g"), event(4, "changed", turn_corr="c"), event(5, turn_corr="lost"), event(6, turn_corr="no such turn")]
    graded = wm.only_graded(events, said_in)
    assert graded == {wid(1), wid(2)}               # 4 has words from a chat too. A turn with no record is not taken for a graded one
    got = wm.draw(events, busy=(), day=DAY, graded=graded)
    assert ids(got)[0] == wid(2) and set(ids(got)) == {wid(n) for n in (2, 3, 4, 5, 6)} and got.open_wants == 5


def test_its_concern_has_the_form_every_offer_of_a_want_has():
    ref = wm.offer_ref(wid(1), "thought-1")
    assert want_id_of(ref) == wid(1) and goal_ref_of(ref) == f"want:{wid(1)}" and ref != wm.offer_ref(wid(1), "thought-2")
    listed = wm.draw(SAID[:3], busy=(), day=DAY)
    assert wid(1) not in [w.want_id for w in wm.without_held(listed, [ref, None, "turn:x"])]
    assert wid(1) not in [w.want_id for w in wm.without_held(listed, [], {f"want:{wid(1)}"})]


@pytest.mark.parametrize("move,free,says", [
    ({"want_id": wid(1), "why": "now"}, 1, None), ({"want_id": wid(99), "why": "now"}, 1, "there is no want"), ({"want_id": 7, "why": "now"}, 1, "names no want"),
    ({"want_id": wid(1), "why": "  "}, 1, "does not say why"), ({"want_id": wid(1), "why": "now"}, 0, "every slot")])
def test_what_can_not_go_is_said(move, free, says):
    known = {w.want_id: w for w in wm.draw(SAID[:3], busy=(), day=DAY).wants}
    got = wm.problem(wm.TakeUpWantMoveV1(**move), known, free_slots=free)
    assert got is None if says is None else says in got
    if says is None:        # a promise that waits for a slot goes first, and leaves the next free one
        move = wm.TakeUpWantMoveV1(**move)
        assert "a promise waits" in wm.problem(move, known, free_slots=1, promises_waiting=1) and wm.problem(move, known, free_slots=2, promises_waiting=1) is None
