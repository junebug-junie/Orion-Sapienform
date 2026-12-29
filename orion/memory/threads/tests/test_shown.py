"""What recall gives back of one thread: story or gist, dates, what is owed, and any doubt, in 900 characters."""

from __future__ import annotations

from orion.memory.threads.shown import HEADER, MAX_CHARS, card, cards, known
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid
from orion.schemas.chat_thread import MessageRefV1, StorySentenceV1, ThreadTellingV1

HEAT, LATE = move("opens", "bread", at(0), "a", "the oven ran hot", seq=1), move("adds", "bread", at(1), "b", "the bread was late", seq=2)
ASK = move("asks", "bread", at(1), "b", "Which oven was it?", "orion", owed_by="juniper", seq=3)


def told(name="bread", when=at(2), text="Juniper said the oven ran hot.", basis="said", gist="The oven and the market.", n=1):
    return ThreadTellingV1(thread_id=tid(name), version=1, title="The bread", gist=gist, why_now="first", created_at=when,
                           story=[StorySentenceV1(id=f"s{i}", text=text, messages=[MessageRefV1(id="a", side="juniper")], basis=basis) for i in range(n)])


def one(moves, tellings=None, now=at(5)):
    return known([thread("bread")], moves, {tid("bread"): [told()]} if tellings is None else tellings, now)


def test_the_story_while_it_is_vivid_and_then_the_gist():
    [bread] = one([HEAT, LATE, ASK])
    fresh, form = card(bread, at(5))
    assert form == "story" and "the oven ran hot." in fresh and "2 Mar 2026" in fresh and 'Juniper owes: "Which oven was it?"' in fresh and "In doubt" not in fresh
    later, form = card(bread, at(days=30))
    assert form == "gist" and "The oven and the market." in later and "Juniper said" not in later


def test_doubt_is_shown_whoever_had_it_and_a_reading_of_ones_own_says_so():
    hers = move("doubts", "bread", at(3), "c", "I am not sure it was", seq=4)
    night = move("doubts", "bread", at(3), "b", "the bread was late", responds_to=LATE.move_id, made_by="night", seq=4)
    assert "Juniper doubted this" in card(one([HEAT, LATE, hers])[0], at(5))[0]
    assert "may not belong here" in card(one([HEAT, LATE, night])[0], at(5))[0]
    mine = card(one([HEAT, LATE], {tid("bread"): [told(basis="orion_reading")]})[0], at(5))[0]
    assert "(your reading)" in mine and "only your own reading" in mine


def test_a_doubt_that_orion_stood_by_is_still_told():
    hers = move("doubts", "bread", at(3), "c", "I am not sure it was", seq=4)
    stood = fix("stands", "bread", at(4), "c")
    assert "Juniper doubted this, and you stood by it" in card(one([HEAT, LATE, hers, stood])[0], at(5))[0]


def test_coming_back_never_makes_it_sound_surer():
    again = [move("adds", "bread", at(days=9 * n), f"r{n}", f"more bread {n}", seq=10 + n) for n in range(1, 6)]
    text = card(one([HEAT, LATE, *again], now=at(days=50))[0], at(days=50))[0]
    assert "In doubt" not in text and not any(w in text.lower() for w in ("times", "often", "sure", "certain", "came back"))


def test_after_a_fix_the_old_telling_is_not_given_and_what_is_left_is():
    cut = fix("cut_cause", "bread", at(3), "b", responds_to=HEAT.move_id, other_move=LATE.move_id, seq=4)
    [bread] = one([HEAT, LATE, cut])
    text, form = card(bread, at(5))
    assert form == "left" and "The oven and the market." not in text and '"the oven ran hot"' in text and "not told again yet" in text
    assert "market" not in bread.words


def test_never_told_and_let_go_are_not_given():
    assert one([HEAT], {}) == [] and one([HEAT, fix("let_go", "bread", at(3), None, source_ref="x")]) == []


def test_two_long_ones_fit_with_their_doubt_and_nothing_says_more_than_900():
    doubt = move("doubts", "bread", at(3), "c", "I am not sure it was " + "x" * 200, seq=4)
    ask = move("asks", "bread", at(1), "b", "Which " + "very " * 60 + "oven?", "orion", owed_by="juniper", seq=3)
    [bread] = one([HEAT, LATE, ask, doubt], {tid("bread"): [told(text="Juniper said the oven ran hot. " * 12, n=6, gist="A long gist. " * 60)]})
    got = cards([bread, bread], at(5))
    assert len(got) == 2 and len(HEADER) + sum(len(t) + 1 for _, t, _ in got) <= MAX_CHARS
    assert all("Juniper doubted this" in t and "Still open" in t for _, t, _ in got)
