"""The two model steps, with a scripted model. No network."""

from __future__ import annotations

import json

import pytest

from orion.memory.threads.checks import Person, Turn, Unreadable
from orion.memory.threads.fold import fold
from orion.memory.threads.keeper import CallFailed, NotAsked, Reply, find_older, keep_turn, prompt_again, sha
from orion.memory.threads.night import corrections_of, excerpt, pieces, second_look, tell
from orion.memory.threads.tests.helpers import at, fix, move, thread, tid

NEW = Turn("t7", "ok so back left. vet can see them at 6", "Good. Is it any worse today?", at(8.2))


class Script:
    """Answers in order. Keeps every prompt."""

    def __init__(self, *answers):
        self.answers, self.prompts, self.options = list(answers), [], []

    def __call__(self, prompt, options):
        self.prompts.append(prompt)
        self.options.append(options)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Reply(answer if isinstance(answer, str) else json.dumps(answer), "local-model", 12)


def moves_of(*items):
    return {"moves": list(items)}


ASK = move("asks", "dog", at(2.7), "t3", "Which leg?", "orion", owed_by="juniper", seq=2)
OPEN = move("opens", "dog", at(2.7), "t3", "The dog's been limping since last night.", seq=1)
NAMES = [thread("dog", "The dog's limp")]
T3 = Turn("t3", "The dog's been limping since last night.", "Oh no. Which leg?", at(2.7))


def test_a_turn_is_kept_with_what_it_was_shown():
    states = fold([OPEN, ASK], NEW.said_at, NAMES)
    ask = Script(moves_of({"half": "juniper", "quote": "ok so back left", "thread": "t1", "kind": "answers", "answers": "q1"}, {"half": "orion", "quote": "made up", "thread": "t1", "kind": "adds"}))
    got = keep_turn(NEW, [T3], states, [], ask, seen_through_seq=2)
    assert got.keep.outcome == "kept" and got.moves[0].responds_to == ASK.move_id and got.moves[0].by_model == "local-model"
    assert got.keep.shown.recent_turns == ["t3"] and got.keep.shown.open_threads == [tid("dog")] and got.keep.shown.seen_through_seq == 2
    assert (got.keep.juniper_sha256, got.keep.orion_sha256, got.keep.input_sha256) == (sha(NEW.juniper), sha(NEW.orion), sha(ask.prompts[0]))
    assert json.loads(got.keep.raw_answer)["moves"][1]["quote"] == "made up" and got.keep.dropped[0].offered["quote"] == "made up"
    assert got.keep.prompt_version.startswith("chat_thread_keep.") and len(got.keep.prompt_version.split("@")[1]) == 12
    assert 'Orion asked: "Which leg?", Juniper owes the answer' in ask.prompts[0] and ask.options[0]["timeout_sec"] == 20


def test_the_prompt_can_be_built_again_from_what_was_saved_after_a_late_turn_and_a_join():
    states = fold([OPEN, ASK], NEW.said_at, NAMES)
    ask = Script(moves_of())
    got = keep_turn(NEW, [T3], states, find_older(NEW, [], {}), ask, seen_through_seq=2)
    late = move("adds", "dog", at(3), "t4", "He won't put weight on it.", seq=3)
    vet = move("opens", "vet", at(1), "t2", "vet", seq=4)
    join = fix("join", "dog", at(9), other_thread=tid("vet"), seq=5)
    again = prompt_again(got.keep, {"t3": T3, "t7": NEW}, [join, late, ASK, OPEN, vet], NAMES)
    assert sha(again) == got.keep.input_sha256


def test_the_limits_are_kept_and_what_was_left_out_is_named():
    opened = [move("opens", f"open{n}", at(n / 10), f"o{n}", f"subject {n}") for n in range(15)]
    rested = [move("opens", f"old{n}", at(days=-10), f"r{n}", f"the vet, number {n}") for n in range(5)]
    states = fold(opened + rested, NEW.said_at)
    older = find_older(NEW, [s for s in states.values() if s.standing != "open"], {})
    recent = [Turn(f"p{n}", f"earlier {n}", "", at(n / 10)) for n in range(9)]
    ask = Script(moves_of())
    got = keep_turn(NEW, recent, states, older, ask)
    assert len(got.keep.shown.open_threads) == 12 and len(got.keep.shown.older_threads) == 3 and got.keep.shown.recent_turns == [f"p{n}" for n in range(3, 9)]
    assert set(got.keep.left_out.open_threads) == {tid("open0"), tid("open1"), tid("open2")}      # the ones touched longest ago
    assert len(got.keep.left_out.older_threads) == 2 and [f.rank for f in got.keep.shown.older_threads] == [1, 2, 3]
    assert "earlier 2" not in ask.prompts[0] and got.keep.outcome == "nothing"


@pytest.mark.parametrize("answer", ['{"moves": [{"kind"', "no idea", Unreadable("cut_off"), CallFailed("timeout")])
def test_an_answer_nobody_could_read_is_failed(answer):
    got = keep_turn(NEW, [], {}, [], Script(answer), attempt=2)
    assert (got.keep.outcome, got.keep.attempts, got.moves) == ("failed", 2, [])


def test_a_refused_call_is_not_a_try():
    with pytest.raises(NotAsked):
        keep_turn(NEW, [], {}, [], Script(NotAsked("hot")))


def test_a_reply_that_was_lost_leaves_her_question_owed():
    turn = Turn("t1", "Did the reply thing get fixed?", "", at())
    got = keep_turn(turn, [], {}, [], Script(moves_of({"half": "juniper", "quote": "Did the reply thing get fixed?", "thread": "new1", "title": "Lost replies", "kind": "asks", "owed_by": "orion"})))
    [state] = fold(got.moves, at(1), got.threads).values()
    assert [o.by for o in state.owed] == ["orion"] and state.title == "Lost replies"


def test_older_threads_are_found_by_words_and_by_meaning():
    limp = move("opens", "dog", at(), "t1", "The dog's been limping.")
    car = move("opens", "car", at(), "t2", "The car needs tyres.")
    states = fold([limp, car], at(days=30))
    turn = Turn("t9", "The dog's limping again.", "", at(days=30))
    assert [s.thread_id for s, _ in find_older(turn, states.values(), {})] == [tid("dog")]
    animal = Turn("t9", "Poor puppy, that paw.", "", at(days=30))
    assert find_older(animal, states.values(), {}) == []
    near = find_older(animal, states.values(), {}, embed=lambda text: [1.0, 0.0] if "dog" in text or "puppy" in text else [0.0, 1.0])
    assert [s.thread_id for s, _ in near] == [tid("dog")]


def test_something_answered_a_moment_ago_can_still_get_its_yes():
    plan = move("proposes", "fix", at(2.8), "t4", "Claude got a fix back.", owed_by="orion")
    said = move("answers", "fix", at(2.8), "t4", "I'd do it.", "orion", responds_to=plan.move_id)
    turn = Turn("t5", "Good, go.", "", at(2.9))
    got = keep_turn(turn, [Turn("t4", "Claude got a fix back.", "I'd do it.", at(2.8))], fold([plan, said], turn.said_at), [],
                    Script(moves_of({"half": "juniper", "quote": "Good, go.", "thread": "t1", "kind": "decides", "answers": "q1"})))
    assert got.moves[0].responds_to == plan.move_id


# --- the night ---------------------------------------------------------------------------------

WRONG = move("adds", "dog", at(8.2), "t7", "vet can see them at 6", seq=3)


def look(*, checks=(), joins=(), moves=(), kept=(OPEN, ASK, WRONG)):
    ask = Script({"checks": list(checks), "joins": list(joins), "moves": list(moves)})
    return second_look([T3, NEW], fold(kept, at(12), NAMES), ask), ask


def test_a_no_is_a_doubt_by_the_night_and_a_yes_is_kept_too():
    no, _ = look(checks=[{"check": "c1", "belongs": False}])
    [doubt] = no.moves
    assert (doubt.kind, doubt.made_by, doubt.responds_to, doubt.by_model) == ("doubts", "night", WRONG.move_id, "local-model")
    assert fold([OPEN, ASK, WRONG, doubt], at(13))[tid("dog")].in_doubt and no.doubted == 1
    yes, _ = look(checks=[{"check": "c1", "belongs": True}])
    assert yes.moves == [] and [(c.move_id, c.belongs, c.by_model) for c in yes.checked] == [(WRONG.move_id, True, "local-model")]
    silent, _ = look()
    assert silent.unanswered == 1 and silent.checked == []


def test_a_join_cites_a_message_from_each_and_acts():
    vet = move("opens", "vet", at(8.2), "t7", "vet can see them at 6")
    got, _ = look(joins=[{"thread": "t1", "other": "t2", "message": "m1", "other_message": "m2"}, {"thread": "t1", "other": "t2", "message": "m1", "other_message": "m1"}],
                  kept=(OPEN, ASK, vet))
    assert got.joins == 1 and [d.reason for d in got.refused] == ["join_without_a_message_from_each"]
    assert list(fold([OPEN, ASK, vet, *got.moves], at(12), NAMES)) == [tid("dog")]


def test_a_missed_part_is_added_and_a_kept_one_is_not_added_twice():
    got, ask = look(moves=[{"message": "m2", "half": "juniper", "quote": "ok so back left", "thread": "t1", "kind": "answers", "answers": "q1"},
                           {"message": "m2", "half": "juniper", "quote": "vet can see them", "thread": "t1", "kind": "adds"}, {"message": "m9", "kind": "adds"}])
    assert [(m.kind, m.made_by) for m in got.moves] == [("answers", "night")] and sorted(d.reason for d in got.refused) == ["kept_already", "unknown_message"]
    assert ask.options[0]["timeout_sec"] == 90


def test_the_day_is_read_in_pieces_and_what_was_not_read_is_counted():
    big = [Turn(f"b{n}", "x" * 9_000, "", at(n)) for n in range(14)]
    parts, skipped = pieces(big)
    assert [len(p) for p in parts] == [2] * 6 and len(skipped) == 2
    got = second_look([*big, Turn("huge", "y" * 24_001, "", at(20))], {}, Script(*[{"checks": [], "joins": [], "moves": []}] * 5, "cut off"))
    assert (got.turns_read, got.turns_skipped) == (10, 5)


F2 = Turn("t2", "How are you?", "Honestly? My replies keep getting lost.", at(1.5))
F5 = Turn("t5", "Good, let's go with it.", "Yes.", at(2.9))
FIX = [move("asks", "fix", at(1.5), "t2", "My replies keep getting lost.", "orion", owed_by="other"), move("adds", "fix", at(2.9), "t5", "Good, let's go with it.")]
STORY = {"title": "Lost replies", "gist": "Orion's replies were getting lost.", "story": [{"text": "Orion said that their replies kept getting lost.", "messages": ["m1.orion"], "cause": None}]}


def test_a_first_telling_owes_nothing():
    ask = Script(STORY)
    got = tell(fold(FIX, at(12), [thread("fix", "Replies")])[tid("fix")], [F2, F5, NEW], [], [], ask, people=[Person("Juniper", "she/her")])
    assert (got.telling.version, got.telling.why_now, got.owed) == (1, "first", None)
    assert "back left" not in ask.prompts[0]          # another thread's message is not shown


def test_what_changed_is_owed_by_orion_and_never_written_by_the_model():
    state = fold(FIX, at(12), [thread("fix", "Replies")])[tid("fix")]
    first = tell(state, [F2, F5], [], [], Script(STORY)).telling
    ask = Script({**STORY, "what_changed": "The model says it is sadder now."})
    got = tell(state, [F2, F5], ["PR x did not cause it."], [first], ask)
    assert (got.telling.version, got.telling.why_now) == (2, "corrected") and "sadder" not in got.telling.model_dump_json()
    assert (got.owed.kind, got.owed.owed_by, got.owed.source_ref, got.owed.made_by) == ("asks", "orion", "telling:2", "night")
    prompt = ask.prompts[0]
    assert prompt.index("My replies keep") < prompt.index("PR x did not cause it.") < prompt.index("HOW I TOLD IT BEFORE") < prompt.rindex(first.gist)


def test_a_refused_telling_is_not_kept():
    state = fold(FIX, at(12), [thread("fix", "Replies")])[tid("fix")]
    got = tell(state, [F2, F5], [], [], Script({**STORY, "story": []}))
    assert got.telling is None and got.refused == "no_story"
    assert tell(state, [F2, F5], [], [], Script("cut off")).refused.startswith("not_read")


def test_a_correction_is_told_in_words():
    cut = fix("cut_cause", "fix", at(4), "t5", responds_to=FIX[0].move_id, other_move=FIX[1].move_id)
    state = fold([*FIX, cut], at(12))[tid("fix")]
    [line] = corrections_of(state, [*FIX, cut])
    assert "did not cause" in line and "I looked" in line


def test_a_long_message_is_shown_around_its_quotes():
    text = "a" * 5000 + "THE WORDS" + "b" * 5000
    short = excerpt(text, ["THE WORDS"], 800)
    assert "THE WORDS" in short and len(short) < 900 and short.startswith("[...]") and excerpt("short", [], 800) == "short"
