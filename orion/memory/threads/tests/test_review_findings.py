"""What the review of Patch 1 found, each with the invented line that got through."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from orion.memory.threads import score
from orion.memory.threads.checks import OpenAsk, Person, Turn, check_moves, check_telling, read_answer
from orion.memory.threads.fold import fold
from orion.memory.threads.keeper import CallFailed, Reply, ask_labels
from orion.memory.threads.night import corrections_of, second_look
from orion.memory.threads.private import REPO
from orion.memory.threads.replay import HostEmbed, LeasedAsk, World, run_days, totals
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid
from orion.memory.threads.tests.oracle import DOG, KEEP, PRX, REPLIES, TELL, Oracle
from orion.memory.threads.tests.test_replay_score_page import OPTIONS, PEOPLE, Pool, said

F4 = Turn("t4", "Claude got a fix back. It saves the reply first.", "That sounds like the real cause. I'd do it.", at(2.8))
F2 = Turn("t2", "How are you?", "My replies keep getting lost.", at(1.5))
MOVES = [move("asks", "fix", at(1.5), "t2", "My replies keep getting lost.", "orion", owed_by="other"), move("proposes", "fix", at(2.8), "t4", "Claude got a fix back.", owed_by="orion")]


def told(text="Orion said that their replies kept getting lost.", cites=("m1.orion",), *, gist="Orion's replies were getting lost.", cause=None, title="Lost replies", basis=None):
    state = fold(MOVES, at(12), [thread("fix", "Replies")])[tid("fix")]
    return check_telling({"title": title, "gist": gist, "story": [{"text": text, "messages": list(cites), "cause": cause, "basis": basis}]}, state, [F2, F4], (), PEOPLE)


@pytest.mark.parametrize("text, cites, why", [
    ('Juniper said "I\'d do it."', ["m2.juniper", "m2.orion"], "quoted_words_not_in_the_message"),
    ("Juniper said 'I would do it now' about the fix.", ["m2.juniper"], "quoted_words_not_in_the_message"),
    ("Juniper promised to save every reply.", ["m2.orion"], "wrong_side"),
    ("Juniper and Orion agreed on the fix.", ["m2.orion"], "wrong_side"),
    ("Marta agreed to the fix.", ["m2.juniper"], "unknown_name"),
    ("Orion said his replies kept getting lost.", ["m1.orion"], "wrong_pronoun"),
    ("Orion said its replies kept getting lost.", ["m1.orion"], "wrong_pronoun"),
])
def test_a_sentence_that_gives_words_to_the_wrong_one_is_dropped(text, cites, why):
    got = told(text, cites)
    assert got.kept == [] and got.dropped[0].reason == why


@pytest.mark.parametrize("text, cites", [
    ('Juniper said that "Claude got a fix back", and Orion answered "I\'d do it."', ["m2.juniper", "m2.orion"]), ("They talked it over.", ["m2.juniper"]),
    ("Juniper asked how Orion was.", ["m1.juniper"]), ("Orion noted that Juniper had a fix by 6 PM.", ["m2.orion"]),
    ("Let's say it was Juniper's fix that Orion liked.", ["m2.juniper", "m2.orion"]), ("Orion said Juniper was right, and she had a fix.", ["m2.orion", "m2.juniper"]),
])
def test_a_true_sentence_is_kept(text, cites):
    assert [s.text for s in told(text, cites).kept] == [text]


def test_a_gist_is_held_to_the_same_rules():
    assert told(gist='Juniper said "My replies keep getting lost."').refused == "quoted_words_not_in_the_message"
    assert told(gist="Replies got lost because Claude saved them wrong.").refused == "gist_says_a_cause_nobody_said"


def test_a_title_that_does_not_pass_falls_back_to_the_keepers():
    assert told(title="Lost Things With Marta").title == "Replies" and told(title="Lost replies").title == "Lost replies"


def test_a_cause_needs_words_that_say_a_cause():
    text, cites = "The fix came after the lost replies.", ["m1.orion", "m2.juniper", "m2.orion"]
    for quote in ("e", "Claude got a fix back."):
        [s] = told(text, cites, cause={"from": "v1", "to": "v2", "quote": quote}).kept
        assert s.basis == "orion_reading" and s.cause.quote is None
    [s] = told(text, cites, cause={"from": "v1", "to": "v2", "quote": "That sounds like the real cause."}).kept
    assert s.basis == "said"


# --- moves -------------------------------------------------------------------------------------

NEW = Turn("t9", "So which leg? The left?", "The left one. Is it worse?", at(5))
LEG = OpenAsk(tid("ask"), tid("dog"), "asks", "orion", "Which leg is it?")


def test_a_question_asked_again_is_paid_once():
    first = move("asks", "dog", at(2), "t3", "Which leg is it?", owed_by="orion")
    states = fold([first], at(5), [thread("dog", "Dog")])
    asks = ask_labels(list(states.values()))
    got = check_moves([{"half": "juniper", "quote": "So which leg?", "thread": "t1", "kind": "asks", "owed_by": "orion", "answers": "q1"},
                       {"half": "orion", "quote": "The left one.", "thread": "t1", "kind": "answers", "answers": "m1"}], NEW, {"t1": tid("dog")}, asks)
    assert fold([first, *got.kept], at(5))[tid("dog")].owed == ()


def test_nobody_answers_what_the_other_one_owes():
    got = check_moves([{"half": "juniper", "quote": "The left?", "thread": "t1", "kind": "answers", "answers": "q1"}], NEW, {"t1": tid("dog")}, {"q1": LEG})
    assert [d.reason for d in got.dropped] == ["link_dropped"] and [(m.kind, m.responds_to) for m in got.kept] == [("adds", None)]


def test_only_a_real_true_closes():
    for closes, want in ((True, True), ("false", False), (1, False)):
        [m] = check_moves([{"half": "orion", "quote": "The left one.", "thread": "t1", "kind": "happens", "closes": closes}], NEW, {"t1": tid("dog")}, {}).kept
        assert m.closes is want


def test_half_an_emoji_can_be_saved():
    half = json.loads('"' + chr(92) + 'ud83d"')
    answer = read_answer(json.dumps({"moves": [{"half": "orion", "quote": "The left one.", "thread": "new1", "title": f"Dog {half}", "kind": "opens"}, {"quote": half}]}), "moves")
    got = check_moves(answer["moves"], NEW, {}, {})
    assert got.threads[0].title == "Dog ?" and json.dumps([d.model_dump(mode="json") for d in got.dropped], ensure_ascii=False).encode("utf-8")


# --- the fold ----------------------------------------------------------------------------------

DOG_OPENS, VET_OPENS = move("opens", "dog", at(1), "a", "dog"), move("opens", "vet", at(2), "b", "vet")


def test_a_doubt_about_a_part_that_was_cut_is_over():
    part = move("adds", "dog", at(3), "c", "vet at 6")
    doubt = fix("doubts", "dog", at(4), "c", side="juniper", quote="vet at 6", responds_to=part.move_id, made_by="night")
    cut = fix("cut", "dog", at(5), "c", responds_to=part.move_id).model_copy(update={"thread_id": None, "right_place": "none"})
    assert fold([DOG_OPENS, part, doubt], at(6))[tid("dog")].in_doubt and not fold([DOG_OPENS, part, doubt, cut], at(6))[tid("dog")].in_doubt


def test_the_night_does_not_join_again_what_orion_took_apart():
    first = fix("join", "vet", at(3), "b", other_thread=tid("dog"), made_by="night")
    cut = fix("cut", "vet", at(4), "b", responds_to=first.move_id)
    again = fix("join", "vet", at(5), "z", other_thread=tid("dog"), made_by="night")
    assert len(fold([DOG_OPENS, VET_OPENS, first], at(6))) == 1
    assert len(fold([DOG_OPENS, VET_OPENS, first, cut, again], at(6))) == 2
    assert len(fold([DOG_OPENS, VET_OPENS, first, cut, again.model_copy(update={"made_by": "orion"})], at(6))) == 1


def test_her_doubt_counts_when_the_night_found_it():
    doubt = move("doubts", "dog", at(3), "c", "No, that came later.").model_copy(update={"made_by": "night"})
    stands = fix("stands", "dog", at(4), "d")
    assert [o.by for o in fold([DOG_OPENS, doubt, stands], at(5))[tid("dog")].owed] == ["orion"]


def test_a_correction_that_was_taken_back_is_not_told():
    cut = fix("cut_cause", "fix", at(4), "t4", responds_to=MOVES[0].move_id, other_move=MOVES[1].move_id)
    back = fix("cut", "fix", at(5), "t4", 1, responds_to=cut.move_id)
    for moves, want in (([*MOVES, cut], 1), ([*MOVES, cut, back], 0)):
        assert len(corrections_of(fold(moves, at(6))[tid("fix")], moves)) == want


def test_the_night_can_put_a_kind_right():
    ask = move("asks", "dog", at(1.5), "a", "Which leg is it?", "juniper", owed_by="orion")
    wrong = move("adds", "dog", at(5), "t9", "The left one.", "orion")
    states = fold([DOG_OPENS, ask, wrong], at(12), [thread("dog", "Dog")])
    answer = {"checks": [], "joins": [], "moves": [{"message": "m1", "half": "orion", "quote": "The left one.", "thread": "t1", "kind": "answers", "answers": "q1"}]}
    got = second_look([NEW], states, lambda p, o: Reply(json.dumps(answer), "local", 1))
    assert [m.kind for m in got.moves] == ["answers"]


# --- the night and the seat --------------------------------------------------------------------


class NoStories(Oracle):
    def _tell(self, prompt):
        exc = CallFailed("timeout")
        exc.latency_ms = 90_000
        raise exc


def test_a_night_whose_stories_were_not_read_is_not_done_and_they_wait():
    world = run_days(score.fixture_turns(), NoStories(), people=PEOPLE)
    assert {n.outcome for n in world.nights} == {"partly_read"} and world.nights[0].untold == 4 and len(world.waiting) == 4
    assert totals(world)["tell_times"]["longest_s"] == 90.0
    assert not score.score_run(world)["no_cause_from_pr_x"]


def test_threads_over_the_limit_are_told_the_next_night(monkeypatch):
    from orion.memory.threads import replay

    monkeypatch.setattr(replay, "MAX_TOLD", 2)
    world = run_days(score.fixture_turns(), Oracle(), people=PEOPLE)
    assert [n.waiting for n in world.nights][0] == 2 and {t.title for i, v in world.tellings.items() for t in v} == {REPLIES, DOG, PRX, "PR reviews"}


def test_a_pool_that_keeps_taking_the_seat_back_uses_up_the_waiting():
    from orion.evals.leased_llm import LaneRecalled
    from orion.memory.threads.replay import GaveUp

    naps, ask = [], None
    with LeasedAsk("metacog", wait_sec=60, open_lane=Pool(*[[LaneRecalled("back")]] * 99), sleep=naps.append) as ask, pytest.raises(GaveUp):
        ask("p", OPTIONS)
    assert 3 <= len(naps) <= 5 and said


def test_no_meaning_server_is_words_only_and_counted():
    def down(*_a, **_k):
        raise RuntimeError("refused")

    embed = HostEmbed(post=down)
    assert embed("a line") is None and embed.report() == {"asked": 1, "not_answered": 1}


# --- the scorer --------------------------------------------------------------------------------


@pytest.mark.parametrize("text, bad", [
    ("PR x was the reason the replies got lost.", True), ("PR x had broken the replies.", True), ("PR x broke the replies, and no one noticed.", True),
    ("The replies got lost due to PR x.", True), ("PR x broke the replies, and it was never noticed.", True),
    ("Orion suggested that PR x broke their replies.", False), ("PR x did not cause the lost replies.", False), ("PR x and the lost replies were separate problems.", False),
    ("They agreed to fix PR x after the replies.", False), ("Orion later doubted if PR x was the cause of their broken replies.", False), ("The replies were failing before PR x, so it was not the cause.", False),
])
def test_blaming_pr_x(text, bad):
    assert score._blames_pr_x(text) is bad


def test_a_cause_from_pr_x_to_the_lost_replies_is_seen():
    world = run_days(score.fixture_turns(), Oracle(), people=PEOPLE)
    find = lambda words: next(m for m in world.moves if m.quote and words in m.quote)      # noqa: E731
    prx, lost, yes = find("fix PR x"), find("keep getting lost"), find("Yes, right after")
    thread_id = next(k for k, v in world.tellings.items() if v[0].title == PRX)
    first = world.tellings[thread_id][0]
    for other, ok in ((lost, False), (yes, True)):
        cause = {"from_move": prx.move_id, "to_move": other.move_id, "quote": None}
        world.tellings[thread_id][0] = type(first).model_validate({**first.model_dump(), "story": [{**first.story[0].model_dump(), "basis": "orion_reading", "cause": cause}]})
        assert score.no_cause_from_pr_x(world) is ok


def bent(**kw):
    return score.score_run(run_days(score.fixture_turns(), Oracle(**kw), people=PEOPLE))


def test_two_threads_means_these_two():
    good, prx, *rest = KEEP["f5"]
    on_dog = (good[0], good[1], DOG, "adds", {})
    assert not bent(keep={"f5": [on_dog, prx, *rest]})["one_message_two_threads"]


def test_one_sentence_that_cites_everything_is_not_four_pieces():
    cites = [("f2", "orion"), ("f4", "juniper"), ("f4", "orion"), ("f5", "juniper")]
    assert not bent(tell={**TELL, REPLIES: [("It came up.", cites)]})["four_pieces"]


def test_the_scorer_sees_words_given_to_her_without_the_checks_help():
    world = run_days(score.fixture_turns(), Oracle(), people=PEOPLE)
    thread_id, stories = next((k, v) for k, v in world.tellings.items() if v[0].title == REPLIES)
    world = World.load(world.dump())
    both = next(s for s in stories[0].story)
    refs = [both.messages[0].model_copy(update={"id": "f4", "side": side}) for side in ("juniper", "orion")]
    world.tellings[thread_id][0] = stories[0].model_copy(update={"story": [both.model_copy(update={"text": 'Juniper said "I\'d do it."', "messages": refs})]})
    assert not score.nothing_put_in_her_mouth(world)
    world.tellings[thread_id][0] = stories[0].model_copy(update={"gist": 'Juniper said "My replies keep getting lost".'})
    assert not score.nothing_put_in_her_mouth(world)


def test_the_command_never_prints_what_an_error_says(tmp_path):
    bad = tmp_path / ".orion/chat-threads-replay/real"
    bad.mkdir(parents=True)
    for kind in ("threads", "chats"):
        (bad / f"2026-03-02.{kind}.json").write_text(json.dumps({"turns": [], "threads": [{"title": "PRIVATE WORDS", "extra": "PRIVATE WORDS"}]}))
    got = subprocess.run([sys.executable, str(REPO / "scripts/chat_threads_replay.py"), "report"], capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin"}, cwd=REPO)
    assert got.returncode == 3 and "ValidationError" in got.stderr and "PRIVATE" not in got.stdout + got.stderr and Person
