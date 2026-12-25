"""The one model call of an explorer (issue #5619): asked only on a tie, and code's step stands whenever there is no answer."""

from __future__ import annotations

import pytest

from app.coordinator import PICK_REST, START_WORDLESS
from conftest import NOW, play as play_at_rest
from orion.schemas.exploration import ExplorationPickAnswerV1
from test_coordinator import all_work
from test_obeys import put, run, said

pytestmark = pytest.mark.usefixtures("db")
M = "memory_episode:"


def play(scenario, activation="gathering"):
    async def go(co, world, clock, presence):
        presence["activation"] = activation
        return await scenario(co, world, clock, presence)
    return play_at_rest(go)


def star(world):
    """s joins a, b and c equally: only the alphabet separates them."""
    world.add(M + "s", M + "a", M + "b", M + "c")
    for x in "abc":
        world.add(M + x)
    world.start(M + "s", "memory")


def look(answer, *, wordless=(), build=star, activation="gathering"):
    asked = []

    async def pick(want):
        asked.append(want)
        return answer(want)

    async def go(co, world, clock, presence):
        build(world)
        world.wordless = {M + x for x in wordless}
        co.pick = pick
        await co.one_pass()
        await co.settle()
        return (await co.store.work("true", {}))[0], list(world.read)
    work, read = play(go, activation)
    return work, read, asked


def says(outcome, n=None, **kw):
    return lambda want: ExplorationPickAnswerV1(pick_id=want.pick_id, outcome=outcome, ref=want.options[n].ref if n is not None else None, **kw)


def test_the_model_chooses_among_the_tied_options_and_both_choices_are_stored():
    work, read, asked = look(says("picked", 2, served_by="w1"))
    first = work.steps_json[0]
    assert read[:2] == [M + "s", M + "c"] and first.took == M + "c"
    assert (first.pick.options, first.pick.code_took, first.pick.model_took) == ([M + "a", M + "b", M + "c"], M + "a", M + "c")
    assert first.pick.served_by == "w1" and asked[0].start.label == "words of " + M + "s"
    # a and b are still tied after c; then one is left, which is no tie.
    assert len(asked) == 2 and work.steps_json[2].pick is None


def test_stop_ends_the_look_as_done():
    work, read, _ = look(says("stopped"))
    assert read == [M + "s"] and work.state == "done" and work.steps_json[0].took is None and work.steps_json[0].pick.code_took == M + "a"


@pytest.mark.parametrize("answer", [says("refused", reason="paced"), lambda want: 1 / 0,
                                    lambda want: ExplorationPickAnswerV1(pick_id=want.pick_id, outcome="picked", ref=M + "elsewhere")])
def test_without_a_usable_answer_codes_step_stands_and_says_why(answer):
    work, read, _ = look(answer)
    first = work.steps_json[0]
    assert read == [M + x for x in "sabc"] and first.took == M + "a"
    assert first.pick.outcome == "refused" and first.pick.reason and first.pick.model_took is None


def test_a_model_is_asked_while_prime_is_at_rest():
    work, read, asked = look(says("picked", 2), activation="low_activity")
    assert asked and work.steps_json[0].pick.outcome == "picked" and read[:2] == [M + "s", M + "c"]


@pytest.mark.parametrize("activation, body, why", [
    ("wake", "idle", "prime: wake"), ("low_activity", "strained", "prime: body strained"), ("low_activity", "unknown", "prime: body unknown"),
    ("low_activity", None, "prime: body blank"), ("gathering", "strained", "prime: body strained")])
def test_no_model_is_asked_while_prime_thinks_or_the_body_is_not_calm(activation, body, why):
    async def go(co, world, clock, presence):
        star(world)
        presence.update(activation=activation, body=body)
        asked = []

        async def pick(want):
            asked.append(want)
            return says("picked", 2)(want)
        co.pick = pick
        await run(co, clock)
        work = (await all_work(co))[0]
        assert asked == [] and work.steps_json[0].pick is None and world.read == [M + x for x in "sabc"]
        assert co.health()["model_picks"]["not_asked"] == {why: 2}       # a, b, c were a tie, then b and c
    play_at_rest(go)


def test_a_strain_that_begins_during_a_look_stops_the_next_question_though_prime_stays_at_rest():
    async def go(co, world, clock, presence):
        star(world)
        asked = []

        async def pick(want):
            asked.append(want)
            presence["body"] = "strained"
            return says("picked", 2)(want)
        co.pick = pick
        await run(co, clock)
        assert presence["activation"] == "low_activity" and len(asked) == 1
        assert co.health()["model_picks"]["not_asked"] == {"prime: body strained": 1}
    play_at_rest(go)


def test_no_tie_asks_nobody():
    def line(world):
        world.add(M + "s", M + "a")
        world.add(M + "a")
        world.start(M + "s", "memory")
    assert look(says("picked", 0), build=line)[2] == []


def test_a_thing_without_words_is_not_shown():
    work, _, asked = look(says("picked", 0), wordless="bc")
    assert asked == [] and work.steps_json[0].pick.reason.startswith("no_labels") and work.steps_json[0].took == M + "a"


def test_a_start_without_words_is_read_once_in_a_look():
    work, _, asked = look(says("picked", 0), wordless="s")
    picks = [s.pick for s in work.steps_json]
    assert asked == [] and picks[0].reason == START_WORDLESS
    assert picks[1:] == [None] * 3 and work.steps_json[1].took == M + "b"      # b and c were a tie too


def test_after_a_refusal_no_tie_is_asked_about_for_a_while():
    async def go(co, world, clock, presence):
        star(world)
        asked, words = [], []
        real = type(world).labels

        async def labels(self, refs):
            words.append(refs)
            return await real(self, refs)
        type(world).labels = labels
        try:
            async def pick(want):
                asked.append(want)
                return says("refused", reason="exploration_share_zero")(want)
            co.pick = pick
            await run(co, clock)
            assert len(asked) == len(words) == 1        # three steps of that look were ties or could have been
            clock.on(seconds=PICK_REST.total_seconds())
            world.start(M + "s", "memory")
            clock.on(days=2)
            await run(co, clock)
            assert len(asked) == len(words) == 2
            assert co.health()["model_picks"] == {"picked": 0, "stopped": 0, "refused": 2, "refused_by_reason": {"exploration_share_zero": 2},
                                                   "unasked_by_cause": {}, "not_asked": {}}
        finally:
            type(world).labels = real
    play(go)


def wide(world, n=12):
    names = [f"{M}k{i:02d}" for i in range(n)]
    world.add(M + "s", *names)
    for x in names:
        world.add(x)
    world.start(M + "s", "memory")


def test_a_stop_is_final_only_when_every_tied_option_was_shown():
    work, read, asked = look(says("stopped"), build=wide)
    first, second = work.steps_json[:2]
    assert len(first.pick.options) == 8 and first.took == M + "k08" == read[1]
    assert first.pick.overridden == "4 tied options were not shown"
    # What it turned down is not offered again, and once it has seen the rest its stop ends the look.
    assert second.pick.options == [M + "k09", M + "k10", M + "k11"] and second.took is None and second.pick.overridden is None
    assert read == [M + "s", M + "k08"] and len(asked) == 2


def test_a_look_does_not_ask_for_what_the_model_turned_down():
    async def go(co, world, clock, presence):
        for i in range(60):
            world.add(f"{M}m{i}", *[f"{M}m{j}" for j in (3 * i + 1, 3 * i + 2, 3 * i + 3) if j < 60])
        world.start(M + "m0", "memory")
        asked = []

        async def pick(want):
            asked.append(want)
            return says("picked", 0)(want) if len(asked) < 4 else says("stopped")(want)
        co.pick = pick
        await run(co, clock)
        w = next(w for w in await all_work(co) if w.parent_id is None)
        declined = {r for s in w.steps_json if s.pick and s.pick.outcome == "stopped" for r in s.pick.options}
        assert declined and w.result_json["findings"]
        assert not declined & {r["start_ref"] for r in w.result_json["requests"]}
    play(go)


def off_then_told(answer, *direction):
    """The model answers, presence goes OFF before the next step, and the look goes on under a direction."""
    async def go(co, world, clock, presence):
        star(world)

        async def pick(want):
            presence["state"] = "off"
            return answer(want)
        co.pick = pick
        await run(co, clock)
        half, = await all_work(co)
        assert half.waiting_on == "presence_off" or half.steps_json[0].took is None
        co.pick, presence["state"] = None, "present"
        put(world, *[said(about=["work_chain:" + half.chain_id], at=NOW, **d) for d in direction])
        await run(co, clock)
        return (await all_work(co))[0]
    return play(go)


def test_a_direction_that_allows_the_models_choice_leaves_it_alone():
    w = off_then_told(says("picked", 2), {"domains": ["memory"]})
    assert w.steps_json[1].ref == M + "c" and w.steps_json[0].pick.overridden is None


@pytest.mark.parametrize("direction", [{"avoid_refs": [M + "c"]}, {"prefer_refs": [M + "a"]}])
def test_a_direction_against_the_models_choice_wins_and_the_step_says_so(direction):
    w = off_then_told(says("picked", 2), direction)
    assert w.steps_json[1].ref == w.steps_json[0].took == M + "a"
    assert w.steps_json[0].pick.model_took == M + "c" and w.steps_json[0].pick.overridden == "a direction came after it"


@pytest.mark.parametrize("direction, opened", [({"domains": ["memory"]}, "s"), ({"prefer_refs": [M + "b"]}, "sb")])
def test_a_direction_that_comes_while_the_model_is_asked_does_not_undo_its_stop_unless_it_names_a_thing(direction, opened):
    async def go(co, world, clock, presence):
        star(world)

        async def pick(want):
            chain = (await all_work(co))[0].chain_id
            put(world, said(about=["work_chain:" + chain], **direction))
            return says("stopped")(want)
        co.pick = pick
        await run(co, clock)
        assert world.read == [M + x for x in opened]
    play(go)
