"""The life of a want, folded from rows (orion/wants/story.py). Made-up rows."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.wants.story import (
    began_as, fold_story, held_wants, last_moved, open_try, serves_in_force, story_text, unmarked_touches,
)

T = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
W, W2 = "want_aaaaaaaaaaaa", "want_bbbbbbbbbbbb"


def ev(n, action, *, want=W, words="a town I help shape", minutes=None, sup=None, **kw):
    at = T + timedelta(minutes=n if minutes is None else minutes)
    return {"event_id": f"wantev_{n:012x}", "want_id": want, "action": action, "words": words, "because": f"why {n}",
            "status": {"dropped": "dropped", "met": "met"}.get(action, "active"), "at": at, "stored_at": T + timedelta(minutes=n),
            "turn_corr": "t", "supersedes_event_id": sup or (f"wantev_{n - 1:012x}" if action != "spoke" else None),
            "also_supersedes": [], "about": [], "wait_for": None, **kw}


LIFE = [ev(1, "spoke"), ev(2, "held", about=["project:town"]), ev(3, "waiting", wait_for="juniper_chat")]


def held_ids(events, **kw):
    return [h.want_id for h in held_wants(events, **kw)]


def test_a_want_is_held_from_its_hold_until_it_is_rested_dropped_or_met():
    assert held_ids(LIFE[:1]) == []
    (h,) = held_wants(LIFE)
    assert h.node_ref == "orion_want:wantev_000000000001"  # the first event, whatever happened since
    assert (h.about, h.held_at, h.wait_for, h.plan_event_id) == (
        ("project:town",), T + timedelta(minutes=2), "juniper_chat", "wantev_000000000003")
    for end in ("rested", "dropped", "met"):
        assert held_ids(LIFE + [ev(4, end)]) == []
        assert held_ids(LIFE + [ev(4, end), ev(5, "held")]) == [W]


def test_new_words_keep_the_hold_and_what_it_is_about():
    (h,) = held_wants(LIFE + [ev(4, "changed", words="a town we shape")])
    assert h.words == "a town we shape" and h.about == ("project:town",) and h.wait_for == "juniper_chat"


def test_holding_again_replaces_the_anchors_and_ends_the_plan():
    (h,) = held_wants(LIFE + [ev(4, "held", about=["place:harbor"])])
    assert h.about == ("place:harbor",) and h.wait_for is None and h.plan_event_id is None


def test_a_later_offer_ends_the_plan_and_an_earlier_or_other_one_does_not():
    def plan(at, want=W):
        return held_wants(LIFE, [{"want_id": want, "offered_at": at}])[0].wait_for

    assert plan(T + timedelta(minutes=4)) is None
    assert plan((T + timedelta(minutes=4)).isoformat()) is None
    assert plan(T + timedelta(minutes=2)) == "juniper_chat"
    assert plan(T + timedelta(minutes=4), W2) == "juniper_chat"


def test_a_drop_that_raced_a_hold_wins_as_it_does_everywhere_else():
    # Both answer the spoke. The hold was stored last, but every reader shows the drop.
    events = [ev(1, "spoke"), ev(2, "dropped", sup="wantev_000000000001"), ev(3, "held", sup="wantev_000000000001")]
    assert held_ids(events) == []


def test_order_is_postgres_clock_not_the_turns_and_postgres_text_arrays_are_read():
    events = [ev(1, "spoke"), ev(2, "held", minutes=30, about="{project:town,place:harbor}"), ev(3, "rested", minutes=5)]
    assert held_ids(events) == []
    assert held_wants(events[:2])[0].about == ("project:town", "place:harbor")


def test_longest_held_first_and_wants_do_not_mix():
    other = [ev(11, "spoke", want=W2, minutes=-9), ev(12, "held", want=W2, minutes=-8)]
    assert held_ids(LIFE + other) == [W2, W]
    assert held_wants(other)[0].touchable is False


TOUCH = {"touch_id": "wanttouch_00000000000a", "want_id": W, "record_ref": "episode:e1", "anchor_ref": "project:town",
         "kind": "conversation", "label": "a talk about\nthe town", "touched_at": T + timedelta(minutes=10)}
ACT = {"act_id": "act1", "actor": "prime", "verb": "carry", "object_ref": "want", "opened_at": T + timedelta(minutes=20),
       "closed_at": T + timedelta(minutes=40), "outcome_value": 1.0, "outcome_note": None}
OFFER = {"offer_id": "wantoffer_00000000000b", "want_id": W, "reason": "touch", "touch_ids": [], "label": "x",
         "offered_at": T + timedelta(minutes=15)}


def mark(n, about, touch="wanttouch_00000000000a"):
    return {"mark_id": f"wantmark_{n:012x}", "touch_id": touch, "about_this": about, "at": T, "stored_at": T + timedelta(minutes=n)}


def test_the_story_is_in_time_order_and_a_finished_act_is_not_met():
    lines = fold_story(LIFE, [TOUCH], [], [OFFER], [ACT])
    assert [x.what for x in lines] == ["said", "held", "waiting", "touched", "offered", "tried", "came back"]
    assert "met" not in {x.what for x in lines} and held_ids(LIFE) == [W]
    assert lines[1].text == 'about project:town; because "why 2"'
    assert lines[2].text.startswith("for Juniper's next chat turn")
    assert lines[3].text == "a talk about the town [episode:e1] by project:town" and lines[3].ref == TOUCH["touch_id"]
    assert (lines[5].ref, lines[5].text, lines[6].text) == ("act:act1", "prime carry want", "outcome 1.0")


def test_a_result_stored_as_a_touch_is_said_once():
    home = {**TOUCH, "record_ref": "act:act1", "kind": "act", "label": "an act for it came back",
            "touched_at": ACT["closed_at"]}
    assert [x.what for x in fold_story(LIFE, [home], [], [], [ACT])][-2:] == ["tried", "touched"]


def test_the_newest_mark_wins_and_a_touch_marked_off_stays_but_is_not_movement():
    off = [mark(2, False), mark(1, True)]
    (line,) = [x for x in fold_story(LIFE, [TOUCH], off) if x.what == "touched"]
    assert line.text.endswith("(marked: NOT about this want)")
    assert last_moved(fold_story(LIFE, [TOUCH], off), off) is None
    on = [mark(2, False), mark(3, True)]
    assert last_moved(fold_story(LIFE, [TOUCH], on), on) == TOUCH["touched_at"]


def test_a_hold_about_nothing_says_so():
    assert fold_story([ev(1, "spoke"), ev(2, "held")])[1].text.startswith("about nothing on record")


def test_story_text_keeps_the_first_line_and_the_newest_inside_the_limit():
    lines = fold_story([ev(1, "spoke")] + [ev(n, "changed", words=f"version {n}") for n in range(2, 30)])
    whole = story_text(lines, 100_000)
    assert whole.count("\n") == 28 and "left out" not in whole
    got = story_text(lines, 600)
    assert len(got) <= 600
    rows = got.split("\n")
    assert " said: " in rows[0] and "version 29" in rows[-1]
    assert rows[1] == f"({29 - (len(rows) - 1)} line(s) left out)"
    assert len(story_text(lines, 30)) <= 30 and story_text([], 100) == ""


def test_a_try_and_still_open_keep_it_held_with_its_plan_and_only_an_answer_ends_the_try():
    trying = LIFE + [ev(4, "trying", expect="two streets")]
    (h,) = held_wants(trying)
    assert h.about == ("project:town",) and h.wait_for == "juniper_chat"
    assert open_try(trying)["expect"] == "two streets"
    for answer in ("still_open", "met", "changed", "dropped"):
        assert open_try(trying + [ev(5, answer)]) is None
    assert open_try(trying + [ev(5, "waiting", wait_for="next_touch")]) is not None  # a plan is not an answer
    assert held_ids(trying + [ev(5, "still_open")]) == [W]
    story = [(x.what, x.text) for x in fold_story(trying + [ev(5, "still_open")], [], [], [], [])]
    assert story[-2] == ("expected", '"two streets" because "why 4"') and story[-1][0] == "still open"


def test_a_link_is_in_the_story_until_its_touch_row_is():
    link = {"mark_id": "m1", "touch_id": "wanttouch_00000000000a", "want_id": W, "record_ref": "act:a1", "about_this": True,
            "at": T + timedelta(minutes=6)}
    touch = {"touch_id": link["touch_id"], "want_id": W, "record_ref": "act:a1", "kind": "act", "label": "a drawing",
             "touched_at": T + timedelta(minutes=5)}
    other = {**touch, "touch_id": "wanttouch_00000000000b", "record_ref": "episode:e1"}
    assert [x.what for x in fold_story(LIFE, [], [link], [], [])][-1] == "linked"
    whats = [x.what for x in fold_story(LIFE, [touch], [link], [], [])]
    assert whats[-1] == "touched" and "linked" not in whats
    assert [t["touch_id"] for t in unmarked_touches([touch, other], [link])] == [other["touch_id"]]


# --- needs (design 2026-12-25-need-reaches-want) -------------------------------------------------

def reach(n, *, want=W, quiet=None, need="connection"):
    return {"reach_id": f"needreach_{n:012x}", "need": need, "need_ref": f"r{n}", "line": f"a long\nquiet {n}", "want_id": want,
            "reached_at": T + timedelta(minutes=n), "quiet_at": quiet and T + timedelta(minutes=quiet)}


def test_the_newest_hold_says_what_a_want_is_for_and_the_first_saying_when_it_names_none():
    said = ev(1, "spoke", serves=["learning"])
    assert serves_in_force([said]) == ("learning",) and serves_in_force(LIFE) == ()
    named = [said, ev(2, "held", serves="{surprise,connection}")]  # Postgres's text form; read in one order
    assert serves_in_force(named) == ("connection", "surprise")
    assert held_wants(named)[0].serves == ("connection", "surprise")
    assert serves_in_force(named + [ev(3, "held", serves=[])]) == ("learning",)
    assert serves_in_force(named + [ev(3, "rested")]) == ("connection", "surprise")  # put back, still for the same needs
    # Newest by Postgres's clock, not by the turn's.
    assert serves_in_force([said, ev(2, "held", minutes=50, serves=["surprise"]), ev(3, "held", minutes=5, serves=["connection"])]) == (
        "connection",)


def test_the_open_need_a_want_answers_is_on_the_held_want():
    born = [ev(1, "spoke", from_need="needreach_00000000000a"), ev(2, "held")]
    assert held_wants(born)[0].from_need == "needreach_00000000000a"
    assert held_wants(LIFE)[0].from_need is None and held_wants(LIFE)[0].serves == ()


def test_what_a_want_began_as_never_puts_the_need_before_a_want_that_was_there_first():
    open_need = {**reach(0, want=None), "reach_id": "needreach_00000000000a"}
    born = [ev(1, "spoke", from_need="needreach_00000000000a")]
    assert began_as(born, [reach(9), open_need]) == 'the need connection (2026-12-24 12:00Z): "a long quiet 0"'
    assert "needreach_00000000000a" in began_as(born) and "could not be read" in began_as(born)
    assert began_as(LIFE) is None
    assert began_as(LIFE, [reach(9), reach(5)]) == (
        'a want said 2026-12-24 12:01Z. Later the need connection reached for it (2026-12-24 12:05Z): "a long quiet 5"')
    held_for = [ev(1, "spoke"), ev(8, "held", from_need="needreach_000000000005")]
    assert "It was held later for the need connection (2026-12-24 12:05Z)" in began_as(held_for, [reach(5, want=None)])


def test_the_story_runs_from_the_need_to_the_act_to_the_goal_and_a_need_going_quiet_is_only_a_time():
    events = [ev(1, "spoke", from_need="needreach_000000000000", serves=["connection"]), ev(2, "held", serves=["connection"])]
    goal = {"project_id": "proj_1", "title": "My town", "status": "active", "opened_at": T + timedelta(minutes=30)}
    rows = fold_story(events, [], [], [], [ACT], [reach(10, quiet=50), reach(0, want=None)], [goal])
    assert [x.what for x in rows] == ["need", "said", "held", "need", "tried", "goal", "came back", "need quiet"]
    assert "was open, and no held want was for it" in rows[0].text and "reached for this want, which was offered to Prime" in rows[3].text
    assert rows[1].text.endswith('for connection; because "why 1"')
    assert rows[-1].text == "connection: the need was seen to be quiet 2026-12-24 12:50Z" and "because" not in rows[-1].text
    assert rows[5].text == 'the project "My town" was opened from it (active)' and rows[5].ref == "proj_1"
    # A need is not something that happened to the want: it does not end the quiet.
    assert last_moved(fold_story(LIFE, reaches=[reach(10, quiet=50)])) is None
