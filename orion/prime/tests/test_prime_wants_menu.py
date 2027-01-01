"""The wants Prime could take up that nothing offered (orion/prime/wants_menu.py). Pure."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.prime import wants_menu as wm
from orion.prime.wants import goal_ref_of, want_id_of
from orion.privacy.public_text import name_hashes

T = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
NOW = wm.block_of(T)


def wid(n):
    return f"want_{n:012x}"


def event(n, action="spoke", status="active", at=T - timedelta(days=9), **kw):
    return {"event_id": f"e{n}-{action}", "want_id": wid(n), "action": action, "words": f"want number {n}", "status": status, "at": at, "stored_at": at,
            "supersedes_event_id": None if action == "spoke" else f"e{n}-spoke", **kw}


SAID = [event(n) for n in range(40)]


def ids(listed):
    return [w.want_id for w in listed.wants]


def test_a_draw_stands_for_six_hours():
    assert NOW == T and wm.block_of(T + timedelta(hours=5, minutes=59)) == T and wm.block_of(T + wm.BLOCK) == T + timedelta(hours=6)
    assert wm.block_of(T - timedelta(seconds=1)) == T - wm.BLOCK


def test_held_wants_come_first_in_their_own_places_and_the_rest_come_round():
    events = [*SAID, event(7, "held", at=T - timedelta(days=1)), event(9, "held", at=T - timedelta(days=3))]
    blocks = [wm.draw(events, busy=(), block=NOW + n * wm.BLOCK) for n in range(60)]
    assert all(ids(got)[:2] == [wid(9), wid(7)] and len(got.wants) == wm.SHOWN + 2 and got.open_wants == 40 for got in blocks)
    assert wm.draw(list(reversed(events)), busy=(), block=NOW) == blocks[0]           # in whatever order the rows come
    assert ids(blocks[0]) != ids(blocks[1])
    assert {i for got in blocks for i in ids(got)} == {wid(n) for n in range(40)}     # none is left out for good


def test_a_kept_draw_is_shown_as_it_was_and_a_place_that_came_free_stays_empty():
    first = wm.draw(SAID, busy=(), block=NOW)
    kept = ids(first)
    later = [*SAID, event(int(kept[0][5:], 16), "met", "met", at=T), event(int(kept[1][5:], 16), "held", at=T), event(99, at=T)]
    got = wm.draw(later, busy=(), block=NOW, kept=kept)
    assert ids(got) == [kept[1], *kept[2:]] and [w.held for w in got.wants] == [True] + [False] * 6
    assert ids(wm.draw(SAID, busy=(), block=NOW, kept=())) == []


def test_a_want_that_names_somebody_is_counted_and_never_listed_held_or_not():
    people = name_hashes(["Quillon (neighbor)"])
    events = [event(1), event(2, words="show Quillon the pond"), event(2, "held", words="show Quillon the pond", at=T - timedelta(days=1)),
              event(3, words="tell Juniper about the pond"), event(4, words="ask Quillon"), event(4, "changed", words="ask nobody", at=T - timedelta(days=1)),
              event(5, words="learn to quill on paper")]
    named = wm.names_somebody(events, set(), people)
    assert named == {wid(2)}            # by its words now, and Juniper's name is no private one
    got = wm.draw(events, busy=(), block=NOW, named=named)
    assert set(ids(got)) == {wid(n) for n in (1, 3, 4, 5)} and (got.open_wants, got.named) == (4, 1)
    assert wm.frame_lines(got.wants, got, T)[-1] == "- 1 more is never shown here, because the words name a private person"


def test_with_five_held_every_other_want_still_comes_round():
    events = [*(event(n) for n in range(234)), *(event(n, "held", at=T - timedelta(days=1)) for n in range(5))]
    seen = [set(ids(wm.draw(events, busy=(), block=NOW + n * wm.BLOCK))) for n in range(28 * 4)]
    assert all({wid(n) for n in range(5)} < got and len(got) == 13 for got in seen)
    assert set().union(*seen) == {wid(n) for n in range(234)}
    # A want said or settled meanwhile moves the others by its own place only.
    assert len(set(ids(wm.draw([*events, event(999, at=T)], busy=(), block=NOW))) & seen[0]) >= 12


def test_a_held_want_whose_plan_came_due_is_listed_again():
    events = [event(5), event(5, "held", at=T - timedelta(days=9)),
              event(5, "waiting", at=T - timedelta(days=8), wait_for="next_touch", supersedes_event_id="e5-held")]
    assert ids(wm.draw(events, busy=(), block=NOW)) == []
    assert ids(wm.draw(events, busy=(), block=NOW, offers=[{"want_id": wid(5), "offered_at": T - timedelta(days=5)}])) == [wid(5)]


def test_what_is_over_waits_or_comes_another_way_is_not_listed():
    events = [event(1), event(2), event(2, "met", "met"), event(3), event(3, "dropped", "dropped"), event(4), event(5),
              event(5, "held", at=T - timedelta(days=2)), event(5, "waiting", at=T - timedelta(days=1), wait_for="next_touch", supersedes_event_id="e5-held")]
    got = wm.draw(events, busy={wid(4)}, block=NOW)
    assert ids(got) == [wid(1)] and got.open_wants == 1


def test_a_long_or_odd_want_stays_one_quoted_line_and_the_rest_are_counted():
    listed = wm.draw([event(n, words="look\nat   this " + "x" * 900) for n in range(9)], busy=(), block=NOW)
    lines = wm.frame_lines(listed.wants, listed, T)
    assert len(lines) == wm.SHOWN + 2 and all("\n" not in line and len(line) < 340 for line in lines)
    assert ": > look at this" in lines[1] and lines[-1].startswith("- 1 more not shown now")
    assert wm.frame_lines([], listed, T) is None


def test_the_frame_says_which_places_changed_and_when():
    events = [*SAID, event(7, "held", at=T - timedelta(days=1))]
    lines = lambda got, now=T + timedelta(hours=3): wm.frame_lines(got.wants, got, now)  # noqa: E731
    held, changed, *rest = lines(wm.draw(events, busy=(), block=NOW))
    assert "(held, said" in held and changed == "- These changed 3 hours ago, and change every 6 hours. The held ones above did not change with them:"
    assert len(rest) == wm.SHOWN + 1 and all("(not held" in line for line in rest[:-1])
    assert lines(wm.draw(SAID, busy=(), block=NOW), T + timedelta(minutes=20))[0] == "- These changed 20 minutes ago, and change every 6 hours."
    only_held = lines(wm.draw(events, busy=(), block=NOW, kept=()))
    assert not [line for line in only_held if "changed" in line]


def test_names_that_could_not_be_read_are_said_even_with_nothing_to_show():
    unread = wm.draw(SAID, busy=(), block=NOW, kept=()).model_copy(update={"names_read": False})
    lines = wm.frame_lines(unread.wants, unread, T)
    assert "could not be read" in lines[0] and "40 more not shown now" in lines[1] and len(lines) == 2


def test_a_line_says_where_the_want_was_said_and_marks_a_graded_prompt():
    [want] = wm.draw([event(1)], busy=(), block=NOW).wants
    line = lambda said_in: wm.frame_lines([want.model_copy(update={"said_in": said_in})], wm.draw([event(1)], busy=(), block=NOW), T)[1]  # noqa: E731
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
    got = wm.draw(events, busy=(), block=NOW, graded=graded)
    assert ids(got)[0] == wid(2) and set(ids(got)) == {wid(n) for n in (2, 3, 4, 5, 6)} and got.open_wants == 5


def test_its_concern_has_the_form_every_offer_of_a_want_has():
    ref = wm.offer_ref(wid(1), "thought-1")
    assert want_id_of(ref) == wid(1) and goal_ref_of(ref) == f"want:{wid(1)}" and ref != wm.offer_ref(wid(1), "thought-2")
    listed = wm.draw(SAID[:3], busy=(), block=NOW)
    assert wid(1) not in [w.want_id for w in wm.without_held(listed, [ref, None, "turn:x"])]
    assert wid(1) not in [w.want_id for w in wm.without_held(listed, [], {f"want:{wid(1)}"})]


@pytest.mark.parametrize("move,free,says", [
    ({"want_id": wid(1), "why": "now"}, 1, None), ({"want_id": wid(99), "why": "now"}, 1, "there is no want"), ({"want_id": 7, "why": "now"}, 1, "names no want"),
    ({"want_id": wid(1), "why": "  "}, 1, "does not say why"), ({"want_id": wid(1), "why": "now"}, 0, "every slot")])
def test_what_can_not_go_is_said(move, free, says):
    known = {w.want_id: w for w in wm.draw(SAID[:3], busy=(), block=NOW).wants}
    got = wm.problem(wm.TakeUpWantMoveV1(**move), known, free_slots=free)
    assert got is None if says is None else says in got
    if says is None:        # a promise that waits for a slot goes first, and leaves the next free one
        move = wm.TakeUpWantMoveV1(**move)
        assert "a promise waits" in wm.problem(move, known, free_slots=1, promises_waiting=1) and wm.problem(move, known, free_slots=2, promises_waiting=1) is None


def test_a_take_up_is_in_the_note_of_a_full_thought_before_the_cut():
    from orion.prime.state import PrimeStateV1
    from orion.prime.thought import NOTE_CHARS, WOKE_CHARS, Applied, TakeOnMoveV1, summary_note

    def take_on(n):
        return TakeOnMoveV1(kind="take_on", concern_id=f"{n:016x}", why="a long reason " * 20)
    for others in (0, 1, 2, 3, 5):
        applied = Applied(PrimeStateV1(), [], [], [], [], take_on(0), None, experience_unshown=["experience:" + "x" * 80] * 2,
                          also_taken=[take_on(n + 1) for n in range(others)], took_up=wid(1))
        note = ("w" * WOKE_CHARS + summary_note(applied, slots=(5, 5), now_refs=(6, 6)))[:NOTE_CHARS]
        assert f"| {wm.TOOK_UP}{wid(1)}" in note, others
