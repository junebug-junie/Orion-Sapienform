"""The block Orion sees with each of Juniper's turns. All text here is invented."""

from __future__ import annotations

from datetime import timedelta

import pytest

from orion.memory.threads.block import BLOCK_CHARS, Kept, kept_from_rows, render_block, unread_block
from orion.memory.threads.checks import cut_pairs
from orion.memory.threads.fold import fold
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid

NOW = at(3)          # 12:00 in Denver


def _block(moves, threads=(), kept=Kept(at(2.9)), now=NOW):
    return render_block(fold(moves, now, threads).values(), cut_pairs(moves), kept, now)


def _row(hours, outcome=None, attempts=1, asked_at=None, **kw):
    return {"source": "hub_orion", "session_id": "s", "turn_origin": None, "client_meta": {}, "said_at": at(hours), "has_prompt": True, "has_reply": True,
            "durable_only": False, "outcome": outcome, "attempts": attempts, "asked_at": asked_at, **kw}


# --- the first line ------------------------------------------------------------------------------

LIMP = [move("opens", "limp", at(0), quote="The dog is limping"), move("asks", "limp", at(0.1), "t1", "Which leg?", "orion", owed_by="juniper")]


@pytest.mark.parametrize(("rows", "health", "says"), [
    ([_row(1, "kept"), _row(2.9, "nothing")], "ok", "kept up to 11:54, nothing waiting"),
    ([_row(1, "kept"), _row(2), _row(2.5), _row(2.9)], "behind", "3 messages not read yet, last kept 10:00"),
    ([_row(1), _row(2)], "behind", "2 messages not read yet, none kept yet"),                       # the keeper never ran
    ([_row(1, "kept"), _row(2, "waiting", 0, at(2.8))], "waiting", "1 message not read yet, last kept 10:00, waiting for a cool machine"),
    ([_row(1, "kept"), _row(2, "waiting", 0, at(2.1))], "behind", "1 message not read yet, last kept 10:00"),      # refused long ago: not waiting, lost sight of
    ([_row(1, "failed", 3), _row(2, "failed", 3), _row(2.5, "kept")], "ok", "nothing waiting; 2 messages could not be read today"),
    ([_row(1, "kept"), _row(2, "failed", 2)], "behind", "1 message not read yet, last kept 10:00"),               # it will be tried again
    ([_row(-30, "failed", 3), _row(2, "kept")], "ok", "kept up to 11:00, nothing waiting"),                       # failed on another day
    ([], "ok", "nothing new to read in the last 3 days, nothing waiting"),
])
def test_the_first_line_says_how_well_it_works(rows, health, says):
    block = _block(LIMP, kept=kept_from_rows(rows, NOW))
    assert block.health == health and says in block.text.splitlines()[0]
    if health != "waiting":
        assert "cool machine" not in block.text


def test_quiet_and_broken_do_not_look_alike():
    quiet = _block([], kept=kept_from_rows([_row(2.9, "nothing")], NOW))
    assert (quiet.health, quiet.text) == ("quiet", "THREADS WITH JUNIPER (no open threads, kept up to 11:54)")
    broken = unread_block()
    assert broken.health == "unread" and "could not be read" in broken.text and "no open threads" not in broken.text
    behind = _block([], kept=kept_from_rows([_row(2)], NOW))
    assert behind.health == "behind" and "no open threads" not in behind.text


def test_only_her_own_chats_are_counted_and_a_durable_message_with_no_row_is():
    others = [_row(1, source="retro_guest"), _row(1, client_meta={"external_room": {"platform": "x"}}), _row(1, turn_origin="car_voice"),
              _row(1, has_prompt=False, has_reply=False)]
    assert kept_from_rows(others, NOW) == Kept()
    assert kept_from_rows([_row(1, durable_only=True, source=None, client_meta=None, has_reply=False)], NOW).not_read == 1
    assert kept_from_rows([_row(1, durable_only=True, source=None, session_id="retro-guest-1", has_reply=False)], NOW) == Kept()


# --- the threads ---------------------------------------------------------------------------------


def test_it_says_who_owes_what_and_since_when():
    block = _block(LIMP, [thread("limp", "The dog's limp")])
    assert block.thread_ids == (str(tid("limp")),)
    line = block.text.splitlines()[1]
    assert line.startswith(f"- The dog's limp [{str(tid('limp'))[:8]}].") and 'Juniper owes you an answer since 09:06: "Which leg?"' in line
    assert "asked again" not in line


def test_a_question_asked_twice_says_so():
    again = move("asks", "limp", at(2), "t2", "Which leg?", "orion", owed_by="juniper", responds_to=LIMP[1].move_id)
    assert "asked again 1 time" in _block([*LIMP, again]).text


def test_the_order_is_doubt_then_what_orion_owes_then_what_is_owed_to_them_then_the_newest():
    moves = [*LIMP,
             move("opens", "newest", at(2.9), "a"),
             move("opens", "newer", at(2.8), "b"),
             move("opens", "mine", at(1), "c"), move("asks", "mine", at(1), "c", "Did you save it?", owed_by="orion"),
             move("opens", "wrong", at(0.5), "d", "It broke on Monday"), move("doubts", "wrong", at(1.5), "e", "No, that came later")]
    block = _block(moves, [thread(n) for n in ("limp", "newest", "newer", "mine", "wrong")])
    assert list(block.thread_ids) == [str(tid(n)) for n in ("wrong", "mine", "limp", "newest", "newer")]
    assert 'IN DOUBT: Juniper said "No, that came later"' in block.text.splitlines()[1]
    assert "You owe Juniper an answer" in block.text.splitlines()[2]


def test_a_doubt_from_the_look_back_is_not_put_in_junipers_mouth():
    moves = [m := move("opens", "wrong", at(0.5), "d", "It broke on Monday"),
             move("doubts", "wrong", at(1.5), "d", "It broke on Monday", responds_to=m.move_id, made_by="night")]
    text = _block(moves).text
    assert "look back at night" in text and "Juniper said" not in text


def test_standing_by_it_leaves_orion_owing_that_they_tell_her():
    moves = [move("opens", "x", at(0.5), "d"), move("doubts", "x", at(1), "e", "No, later"), fix("stands", "x", at(1.5), "d", made_in_turn="o1")]
    text = _block(moves).text
    assert "IN DOUBT" not in text and "You have not told Juniper" in text and "Doubted 1 time" in text and "you stood by it 1 time" in text


def test_it_never_shows_what_was_let_go_and_counts_what_rests():
    moves = [*LIMP, move("opens", "gone", at(1), "g", "A private thing"), fix("let_go", "gone", at(2), "g", made_in_turn="o1"),
             move("opens", "old", at(days=-5), "o"), move("asks", "old", at(days=-5), "o", "Will you check?", owed_by="orion")]
    block = _block(moves, [thread(n) for n in ("limp", "gone", "old")])
    assert "gone" not in block.text and "private" not in block.text and block.thread_ids == (str(tid("limp")),)
    assert block.text.splitlines()[-1] == "Not shown: 1 resting (1 with something you owe). See them with: recollect list"


def test_a_cut_part_is_gone_from_the_next_block():
    wrong = move("asks", "limp", at(1), "t2", "Is the reply saved?", owed_by="orion")
    assert "Is the reply saved?" in _block([*LIMP, wrong]).text
    cut = fix("cut", "limp", at(2), "t2", responds_to=wrong.move_id, made_in_turn="o1")
    assert "Is the reply saved?" not in _block([*LIMP, wrong, cut]).text


def test_only_one_question_about_a_telling_shows_at_a_time():
    asks = [move("asks", n, at(h), "t0", "what changed", owed_by="orion", made_by="night", source_ref="telling:1") for n, h in (("a", 1), ("b", 2))]
    text = _block([move("opens", "a", at(0), "a"), move("opens", "b", at(0), "b"), *asks], [thread("a"), thread("b")]).text
    assert text.count("what is different in its last telling") == 1 and text.index("- b") < text.index("what is different")
    assert "1 more telling you have not described" in text


def test_it_keeps_to_six_threads_and_1200_characters_and_counts_the_rest():
    long = "a very long title that goes on and on about one thing and then another " * 3
    names = [f"n{i}" for i in range(9)]
    moves = [m for i, n in enumerate(names) for m in (
        move("opens", n, at(i / 10), f"t{i}", long), *(move("asks", n, at(i / 10), f"t{i}", f"{k} {long}", owed_by="orion") for k in range(3)))]
    crowded = _block(moves, [thread(n, long) for n in names])
    assert len(crowded.text) <= BLOCK_CHARS and 3 <= len(crowded.thread_ids) <= 6
    assert f"Not shown: {9 - len(crowded.thread_ids)} more open" in crowded.text.splitlines()[-1] and "2 more owed" in crowded.text
    small = _block([move("opens", n, at(i / 10), f"t{i}") for i, n in enumerate(names)], [thread(n) for n in names])
    assert len(small.thread_ids) == 6 and "3 more open" in small.text.splitlines()[-1]


WORDS = " that goes on and on about one thing and then another" * 4


def test_three_threads_fit_when_everything_that_can_be_long_is_long():
    """The review of round two: with a long first line and a long last line only two fitted, and the thread touched last was the one that fell out."""
    moves, names = [], [f"n{i}" for i in range(14)]
    for i, n in enumerate(names):
        doubt = move("doubts", n, at(days=-30, hours=i), f"d{i}", f"No, it was {i}{WORDS}")
        moves += [move("opens", n, at(days=-40), f"o{i}", WORDS), doubt, move("asks", n, at(days=-29, hours=i), f"q{i}", f"Old {i}{WORDS}", owed_by="orion")]
    moves += [move("opens", "now", at(days=-3), "a", WORDS), move("asks", "now", at(days=-2.9), "b", f"An older one{WORDS}", "orion", owed_by="juniper"),
              move("asks", "now", at(days=-2.8), "c", f"Did you check?{WORDS}", owed_by="orion"), move("doubts", "now", at(days=-2.7), "d", f"No{WORDS}"),
              move("asks", "now", at(1), "e", f"Which leg?{WORDS}", "orion", owed_by="juniper"), move("opens", "last", at(2), "f", WORDS)]
    for i in range(11):
        moves += [move("opens", f"r{i}", at(days=-20), f"r{i}", WORDS), move("asks", f"r{i}", at(days=-20), f"s{i}", "Will you check?", owed_by="orion")]
    names += ["now", "last", *(f"r{i}" for i in range(11))]
    kept = Kept(at(days=-9), not_read=123, waiting=12, failed_today=45, never_read=67)
    block = render_block(fold(moves, NOW, [thread(n, f"{n}{WORDS}") for n in names]).values(), [], kept, NOW, not_read=1234)
    assert len(block.text) <= BLOCK_CHARS and len(block.thread_ids) >= 3 and {str(tid("now")), str(tid("last"))} < set(block.thread_ids)
    assert "Which leg?" in block.text      # and not only "3 more owed" on the thread that has its place for it


def test_the_question_that_gives_a_thread_its_place_is_said_before_older_ones():
    asks = [move("asks", "limp", at(0.1 * k), f"q{k}", f"{k}{WORDS}", owed_by="orion") for k in range(1, 5)]
    text = _block([move("opens", "limp", at(0)), *asks, move("asks", "limp", at(2), "z", "Which leg?", "orion", owed_by="juniper")]).text
    assert 'Juniper owes you an answer since 11:00: "Which leg?"' in text and "more owed" in text


def test_a_thread_with_nothing_owed_from_yesterday_names_the_day():
    text = _block([move("opens", "x", at(days=-1), "d")]).text
    assert "Open since Sun 09:00" in text
    assert "Open since 02 Mar" in _block([move("opens", "x", at(0), "d"), move("adds", "x", at(days=9), "e")], now=NOW + timedelta(days=9)).text


def test_a_title_does_not_say_a_cause_that_was_cut():
    heat, late = move("opens", "bread", at(0), "a", "The oven ran hot"), move("adds", "bread", at(1), "b", "The bread was late")
    title = [thread("bread", "Late bread because of the hot oven")]
    cut = fix("cut_cause", "bread", at(2), "b", responds_to=heat.move_id, other_move=late.move_id)
    assert "because of the hot oven" in _block([heat, late], title).text
    assert "because" not in _block([heat, late, cut], title).text and "- The oven ran hot [" in _block([heat, late, cut], title).text
    # Cut in another thread that rests on the same two messages: the title of this one says it no more.
    there = [move("opens", "other", at(0), "a", "The oven ran hot"), move("adds", "other", at(1), "b", "The bread was late")]
    cut = fix("cut_cause", "other", at(2), "b", responds_to=there[0].move_id, other_move=there[1].move_id)
    assert "because" not in _block([heat, late, *there, cut], [*title, thread("other")]).text


def test_a_message_that_nobody_ever_read_is_a_loss_and_not_a_quiet_day():
    lost = _block([], kept=Kept(at(2.9), never_read=2))
    assert lost.health == "behind" and "2 older messages were never read, or only half of it" in lost.text
    assert _block(LIMP, kept=Kept(at(2.9), never_read=1)).health == "behind"
    assert _block([], kept=kept_from_rows([_row(2, "missed", 0)], NOW)).health != "behind"      # its own rows do not count it a second time as "not read yet"


def test_a_question_or_a_doubt_that_says_a_cut_cause_is_shown_without_its_words():
    hot, late = move("opens", "bread", at(0), "a", "The oven ran hot.", seq=1), move("adds", "bread", at(0.1), "b", "The bread was late.", seq=2)
    asks = move("asks", "bread", at(0.2), "c", "Was the bread late because the oven ran hot?", owed_by="orion", seq=3)
    doubt = move("doubts", "bread", at(0.3), "d", "I doubt the bread was late because the oven ran hot.", responds_to=hot.move_id, seq=5)
    before = _block([hot, late, asks, doubt]).text
    assert before.count("because the oven") == 2
    after = _block([hot, late, asks, fix("cut_cause", "bread", at(0.25), "c", responds_to=hot.move_id, other_move=late.move_id, seq=4), doubt]).text
    assert "because the oven" not in after and "You owe Juniper an answer" in after and after.count("in words that may say a cause you cut") == 2
