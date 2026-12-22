"""The one model call of an explorer (issue #5619): asked only on a tie, and code's step stands whenever there is no answer."""

from __future__ import annotations

import pytest

from conftest import play
from orion.schemas.exploration import ExplorationPickAnswerV1

pytestmark = pytest.mark.usefixtures("db")
M = "memory_episode:"


def star(world):
    """s joins a, b and c equally: only the alphabet separates them."""
    world.add(M + "s", M + "a", M + "b", M + "c")
    for x in "abc":
        world.add(M + x)
    world.start(M + "s", "memory")


def look(answer, *, wordless=(), build=star):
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
    work, read = play(go)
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


def test_no_tie_asks_nobody():
    def line(world):
        world.add(M + "s", M + "a")
        world.add(M + "a")
        world.start(M + "s", "memory")
    assert look(says("picked", 0), build=line)[2] == []


def test_a_thing_without_words_is_not_shown():
    work, _, asked = look(says("picked", 0), wordless="bc")
    assert asked == [] and work.steps_json[0].pick.reason.startswith("no_labels") and work.steps_json[0].took == M + "a"
