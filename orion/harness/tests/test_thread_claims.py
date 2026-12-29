"""The sentences about earlier talk that a repair took out. Invented text."""

from orion.harness.thread_claims import lost_sentences
from orion.memory.threads.block import Kept, render_block
from orion.memory.threads.fold import fold
from orion.memory.threads.tests.helpers import at, move, thread

MOVES = [move("opens", "a", at(0), "t0", "invented"), move("doubts", "a", at(1), "t1", "it is his back left leg")]


def shown(title: str) -> str:
    """The real renderer, so that this reads what Orion is shown."""
    return render_block(fold(MOVES, at(2), [thread("a", title)]).values(), [], Kept(at(1.9)), at(2)).text


def test_a_lost_sentence_is_counted_and_a_reworded_one_is_not():
    block, draft = shown("The limp"), "You told me it's his back left leg. The camera saw him run."
    assert len(lost_sentences(draft, "Is he resting?", block)) == 1 and "back left leg" in lost_sentences(draft, "Is he resting?", block)[0]
    assert lost_sentences(draft, "It was his back left leg, you said.", block) == []
    assert lost_sentences("The camera saw him run.", "Is he resting?", block) == [] and lost_sentences(draft, "", None) == []


def test_a_title_can_not_look_like_a_quote():
    block = shown('Juniper said "the walkway camera saw him at noon"')
    assert block.count('"') == 2 and lost_sentences("You said the walkway camera saw him at noon.", "Hm.", block) == []
