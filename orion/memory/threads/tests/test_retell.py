"""When a thread is told again, how long it stays vivid, and that a cause Orion cut can not come back by another road."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from uuid import uuid4

import pytest

from orion.memory.threads.checks import Turn, check_telling, cut_pairs, message_labels, move_labels
from orion.memory.threads.fold import fold
from orion.memory.threads.keeper import Reply
from orion.memory.threads.night import corrections_of, look_shown, tell
from orion.memory.threads.retell import current, due, is_vivid, tellings_of, title_of, vivid_days, what_changed
from orion.memory.threads.shown import card, known
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid
from orion.schemas.chat_thread import CauseV1, MessageRefV1, StorySentenceV1, ThreadTellingV1

HEAT, LATE = "the oven ran hot on Monday", "the bread was late to the market"
TURNS = [Turn("a", HEAT, "Noted.", at(0)), Turn("b", LATE, "I am sorry.", at(1))]


def said(turn, quote, when, name="bread", kind="adds", **kw):
    return move(kind, name, when, turn, quote, **kw)


FIRST, SECOND = said("a", HEAT, at(0), kind="opens"), said("b", LATE, at(1))
CUT = fix("cut_cause", "bread", at(2), "b", responds_to=FIRST.move_id, other_move=SECOND.move_id)


def told(version=1, when=at(1.5), name="bread", gist="The oven and the market.", story=None):
    story = story or [StorySentenceV1(id="s1", text="Juniper said the oven ran hot.", messages=[MessageRefV1(id="a", side="juniper")], basis="said")]
    return ThreadTellingV1(thread_id=tid(name), version=version, title="Bread", gist=gist, story=story, why_now="first" if version == 1 else "came_back", created_at=when)


def answer(text="Juniper said the oven ran hot.", messages=("m1.juniper",), cause=None, gist="They spoke about the oven and the market.", title="Bread"):
    return {"title": title, "gist": gist, "story": [{"text": text, "messages": list(messages), "cause": cause}]}


def check(raw, moves, turns=TURNS):
    state = fold(moves, at(3), [thread("bread")])[tid("bread")]
    labels = {m.move_id: k for k, m in move_labels(state).items()}
    return check_telling(raw(labels) if callable(raw) else raw, state, turns, (), (), cut_pairs(moves))


# --- a cut cause -------------------------------------------------------------------------------


def test_the_same_words_under_a_new_id_are_still_a_cut_cause():
    again = said("a", "the oven ran hot", at(0), made_by="night")      # added after the cut, with fewer of the same words
    moves = [FIRST, SECOND, CUT, again]
    got = check(lambda label: answer("Juniper said the bread was late because the oven ran hot.", ["m1.juniper", "m2.juniper"],
                                     {"from": label[again.move_id], "to": label[SECOND.move_id], "quote": ""}), moves)
    assert got.refused == "a_cut_cause_came_back" and not got.kept


@pytest.mark.parametrize("flip", [False, True])
def test_it_is_refused_in_both_directions_also_without_naming_the_moves(flip):
    refs = ["m2.juniper", "m1.juniper"] if flip else ["m1.juniper", "m2.juniper"]
    assert check(answer("The heat led to a late loaf.", refs), [FIRST, SECOND, CUT]).refused == "a_cut_cause_came_back"
    assert check(answer("The heat led to a late loaf.", refs), [FIRST, SECOND]).refused is None      # her own reading, and labelled so


COLD = move("adds", "bread", at(1.2), "b", "the kitchen was cold")
COLD_TURNS = [TURNS[0], Turn("b", LATE + " because the kitchen was cold", "I am sorry.", at(1))]


@pytest.mark.parametrize("text, refs, pair, quote, refused", [
    ("Juniper said the bread was late because the oven ran hot.", ["m2.juniper"], None, "", True),                                    # only one of the two messages
    ("Juniper said the bread was late because the oven ran hot.", ["m1.juniper", "m2.juniper"], "cold", "because the kitchen was cold", True),      # another pair is named
    ("Juniper said the bread was late because the kitchen was cold.", ["m2.juniper"], "cold", "because the kitchen was cold", False),      # another cause, and she said it
])
def test_a_cut_cause_is_known_by_its_words_whatever_is_named(text, refs, pair, quote, refused):
    got = check(lambda label: answer(text, refs, {"from": label[COLD.move_id], "to": label[SECOND.move_id], "quote": quote} if pair else None), [FIRST, SECOND, COLD, CUT], COLD_TURNS)
    assert (got.refused == "a_cut_cause_came_back") is refused, got.refused


def test_a_title_that_says_the_cut_cause_is_not_shown_or_sent():
    bad = [thread("bread", "Late bread because of the hot oven")]
    before, after = fold([FIRST, SECOND], at(3), bad)[tid("bread")], fold([FIRST, SECOND, CUT], at(3), bad)[tid("bread")]
    assert title_of(before, cut_pairs([FIRST, SECOND])) == before.title and title_of(after, cut_pairs([FIRST, SECOND, CUT])) == "the oven ran hot on Monday"
    asked = []
    tell(after, TURNS, [], [], lambda prompt, options: asked.append(prompt) or Reply(json.dumps(answer()), "m"), cuts=cut_pairs([FIRST, SECOND, CUT]))
    assert "because of the hot oven" not in asked[0]
    [one] = known(bad, [FIRST, SECOND, CUT], {tid("bread"): [told(when=at(1.5))]}, at(3))
    assert "because" not in card(one, at(3))[0] and "because" not in one.words


def test_a_telling_that_does_not_hold_is_told_again_also_when_the_cut_is_elsewhere_or_was_taken_back():
    causal = [StorySentenceV1(id="s1", text="The bread was late because the oven ran hot.", messages=[MessageRefV1(id="a", side="juniper"), MessageRefV1(id="b", side="juniper")],
                              basis="orion_reading")]
    other = [said("a", HEAT, at(0), "shop", kind="opens"), said("b", LATE, at(1), "shop")]
    moves = [FIRST, SECOND, *other, fix("cut_cause", "shop", at(2), "b", responds_to=other[0].move_id, other_move=other[1].move_id)]
    tellings = {tid("bread"): [told(when=at(3), story=causal)], tid("shop"): [told(when=at(3), name="shop")]}
    assert names(moves, tellings) == [(tid("bread"), "corrected")]
    state = fold(moves, at(4), [thread("bread"), thread("shop")])[tid("bread")]
    assert "They are separate." in corrections_of(state, moves)[0]
    back = fix("cut", "bread", at(4), "b", n=2, responds_to=CUT.move_id)
    assert names([FIRST, SECOND, CUT, back], {tid("bread"): [told(when=at(1.5))]}) == [(tid("bread"), "corrected")]


def test_the_second_look_shows_forty_threads_and_every_one_the_day_touched():
    old = [move("opens", f"o{n}", at(days=-30), f"x{n}", f"the oven was fine in week {n}") for n in range(60)]
    states = fold([*old, FIRST, SECOND, move("opens", "late", at(1), "b", LATE)], at(3), [thread("bread"), thread("late")])
    shown = look_shown(TURNS, states)
    assert len(shown) == 40 and {tid("bread"), tid("late")} <= {s.thread_id for s in shown}
    many = fold([move("opens", f"d{n}", at(0), "a", HEAT, seq=n) for n in range(50)], at(3))
    assert len(look_shown(TURNS, many)) == 50


def test_after_a_cut_the_gist_says_no_cause():
    turns = [Turn("a", HEAT + ", because of the thermostat", "Noted.", at(0)), TURNS[1]]
    raw = answer(gist="The bread was late because of the oven.")
    assert check(raw, [FIRST, SECOND], turns).refused is None
    assert check(raw, [FIRST, SECOND, CUT], turns).refused == "a_cause_in_the_gist_after_a_cut"


def test_a_cut_that_orion_took_back_is_no_longer_one():
    back = fix("cut", "bread", at(4), "b", n=2, responds_to=CUT.move_id)
    assert cut_pairs([FIRST, SECOND, CUT]) and cut_pairs([FIRST, SECOND, CUT, back]) == []


def test_the_whole_path_refuses_it_and_does_not_show_the_old_gist_that_said_it():
    moves, seen = [FIRST, SECOND, CUT], []
    state = fold(moves, at(3), [thread("bread")])[tid("bread")]

    def ask(prompt, options):
        seen.append(prompt)
        return Reply(json.dumps(answer("The heat led to a late loaf.", ["m1.juniper", "m2.juniper"])), "m")

    got = tell(state, TURNS, [], [told(gist="The late loaf was caused by heat.")], ask, cuts=cut_pairs(moves), now=lambda: at(3))
    assert got.telling is None and got.refused == "a_cut_cause_came_back" and "caused by heat" not in seen[0]


# --- which telling holds -----------------------------------------------------------------------


def test_after_a_fix_the_newest_telling_does_not_hold():
    state = fold([FIRST, SECOND, CUT], at(3))[tid("bread")]
    tellings = {tid("bread"): [told()]}
    assert current(state, tellings, [FIRST, SECOND]).telling == told()
    now = current(state, tellings, [FIRST, SECOND, CUT])
    assert now.telling is None and now.revised and now.told == 1
    assert current(state, {tid("bread"): [told(), told(2, at(3))]}, [FIRST, SECOND, CUT]).telling.version == 2


def test_a_telling_that_says_a_cut_cause_does_not_hold_whatever_the_clocks_say():
    says_it = StorySentenceV1(id="s1", text="The heat made it late.", messages=[MessageRefV1(id="a", side="juniper")], basis="orion_reading",
                              cause=CauseV1(from_move=FIRST.move_id, to_move=SECOND.move_id))
    state = fold([FIRST, SECOND, CUT], at(9))[tid("bread")]
    assert current(state, {tid("bread"): [told(when=at(8), story=[says_it])]}, [FIRST, SECOND, CUT]).revised


# --- what is told again ------------------------------------------------------------------------


def names(moves, tellings=None, start=at(-9), end=at(15), now=at(16), **kw):
    return [(d.thread_id, d.why_now) for d in due(fold(moves, now), moves, tellings or {}, start, end, **kw)]


def test_nothing_new_is_not_told_again_and_doubts_are_not_news():
    base, tellings = [FIRST, SECOND], {tid("bread"): [told()]}
    quiet = [said("c", "I am not sure of that", at(5), kind="doubts", responds_to=SECOND.move_id, made_by="night"),
             fix("stands", "bread", at(5), "b", n=3, responds_to=SECOND.move_id), fix("changed", "bread", at(6), None, n=4),
             move("asks", "bread", at(6), None, None, None, owed_by="orion", source_ref="telling:2", made_by="night")]
    assert names(base) == [(tid("bread"), "first")]
    assert names(base + quiet, tellings) == []      # and being offered in recall leaves no move at all, so it can not be here


@pytest.mark.parametrize("extra, why", [
    (said("c", "about that bread", at(10)), "came_back"), (fix("again", "bread", at(10), None, n=5), "orion_asked"), (CUT, "corrected"),
    (fix("cut", "bread", at(10), "b", n=6, responds_to=SECOND.move_id), "corrected")])
def test_why_it_is_told_again(extra, why):
    assert names([FIRST, SECOND, extra], {tid("bread"): [told()]}) == [(tid("bread"), why)]


def test_what_was_said_after_the_day_waits_and_what_orion_let_go_is_not_told():
    later = said("c", "about that bread", at(20))
    assert names([FIRST, SECOND, later], {tid("bread"): [told()]}, now=at(21)) == []
    assert names([FIRST, SECOND, fix("let_go", "bread", at(5), None, n=7, source_ref="x")]) == []


def test_left_over_first_then_the_ones_that_came_back_and_refused_ones_last():
    moves = [said("n", "new today", at(1), "new", "opens"), said("w", "from before", at(days=-2), "waited", "opens"),
             said("r", "long ago", at(days=-9), "back", "opens"), said("r2", "once more", at(2), "back"), said("x", "never works", at(days=-3), "bad", "opens")]
    tellings = {tid("back"): [told(when=at(days=-8), name="back")]}
    assert [i for i, _ in names(moves, tellings, refused_before=[tid("bad")])] == [tid(n) for n in ("waited", "back", "new", "bad")]


def test_a_joined_thread_keeps_both_sets_of_tellings():
    moves = [FIRST, said("z", "the market", at(0.5), "market", "opens"), fix("join", "market", at(4), "z", n=8, other_thread=tid("bread"))]
    state = fold(moves, at(5))[tid("bread")]
    tellings = {tid("bread"): [told()], tid("market"): [told(when=at(1.7), name="market")]}
    assert [t.thread_id for t in tellings_of(state, tellings)] == [tid("bread"), tid("market")]
    assert names(moves, tellings) == [(tid("bread"), "corrected")]
    seen = tell(state, TURNS, [], tellings_of(state, tellings), lambda p, o: Reply(json.dumps(answer()), "m"), why_now="corrected", now=lambda: at(5))
    assert (seen.telling.version, seen.telling.why_now) == (2, "corrected") and seen.owed.source_ref == "telling:2"


# --- vivid -------------------------------------------------------------------------------------


def test_seven_days_doubled_by_each_return_and_at_most_a_year():
    assert [vivid_days(n) for n in (0, 1, 2, 5, 6, 99)] == [7, 14, 28, 224, 365, 365]
    first = [FIRST]
    assert is_vivid(fold(first, at())[tid("bread")], at(days=6.9)) and not is_vivid(fold(first, at())[tid("bread")], at(days=7.1))
    back = first + [said("c", "bread once more", at(days=20))]
    assert is_vivid(fold(back, at(days=33))[tid("bread")], at(days=33.9)) and not is_vivid(fold(back, at(days=35))[tid("bread")], at(days=34.1))


def test_coming_back_and_being_doubted_change_nothing_but_their_own_count():
    doubt = said("b", "was it the oven?", at(1), kind="doubts")
    base = [FIRST, SECOND, doubt]
    came = base + [said("c", "bread once more", at(days=20)), fix("again", "bread", at(days=30), None, n=9)]
    before, after = (fold(m, at(days=31))[tid("bread")] for m in (base, came))
    assert before.in_doubt and after.in_doubt and (before.came_back, after.came_back) == (0, 2)
    assert is_vivid(after, at(days=31)) and not is_vivid(before, at(days=31))
    stood = fold(base + [fix("stands", "bread", at(days=30), "b", n=10)], at(days=31))[tid("bread")]
    assert stood.came_back == 0 and not is_vivid(stood, at(days=31))


def test_the_vivid_number_is_read_only_where_the_story_or_the_gist_is_picked():
    root = Path(__file__).resolve().parents[4]
    readers = set()
    for folder in ("orion", "services"):
        for path in (root / folder).rglob("*.py"):
            if "tests" in path.parts or "vivid" not in (text := path.read_text(encoding="utf-8", errors="ignore")):
                continue
            named = {getattr(n, "id", None) or getattr(n, "attr", None) or getattr(n, "name", None) for n in ast.walk(ast.parse(text))}
            if named & {"is_vivid", "vivid_days", "VIVID_DAYS"}:
                readers.add(str(path.relative_to(root)))
    assert readers <= {"orion/memory/threads/retell.py", "orion/memory/threads/shown.py", "orion/dig/recollect.py"}, readers


# --- what changed ------------------------------------------------------------------------------


def test_what_changed_is_only_ever_orions_and_reads_not_written_until_then():
    owed = move("asks", "bread", at(6), None, None, None, owed_by="orion", source_ref="telling:2", made_by="night")
    state = fold([FIRST, owed], at(7))[tid("bread")]
    assert what_changed(state).not_written and what_changed(state).text is None
    notes = [fix("changed", "bread", at(8 + n), None, n=20 + n, because=f"note {n}", fix_id=uuid4()) for n in range(3)]
    now = what_changed(fold([FIRST, owed, *notes], at(12))[tid("bread")])
    assert (now.text, now.more, now.not_written) == ("note 2", 2, False)
