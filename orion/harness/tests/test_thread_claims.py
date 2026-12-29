"""A sentence about earlier talk, in the words of a thread that was shown, is not an unsupported claim. Everything else still is. Invented text."""

import pytest

from orion.harness.thread_claims import backed_claim, lost_sentences
from orion.memory.threads.block import Kept, render_block
from orion.memory.threads.fold import fold
from orion.memory.threads.tests.helpers import at, move, thread


def _block() -> str:
    """The real renderer, so that this rule reads what Orion is shown. Its first version read a line that the block never prints."""
    moves = [m for n, name in enumerate(("limp", "visit", "kettle", "cake")) for m in [move("opens", name, at(0.1 * n), f"t{n}", "invented")]]
    moves += [move("doubts", "limp", at(1), "t5", "it is his back left leg"), move("doubts", "visit", at(1.1), "t6", "Rowan is coming by today in the red coat"),
              move("doubts", "kettle", at(1.2), "t7", "I do not think the green kettle is broken for good"),
              move("asks", "cake", at(1.3), "t8", "should we bake the plum cake?", "orion", owed_by="juniper"),
              move("asks", "cake", at(1.4), "t9", "Is the oven warm enough by now?", owed_by="orion")]
    return render_block(fold(moves, at(2), [thread(n, f"The {n}") for n in ("limp", "visit", "kettle", "cake")]).values(), Kept(at(1.9)), at(2)).text


BLOCK = _block()
TOLD = "You told me it's his back left leg."
UP_THE_HILL = "You told me it's his back left leg, and the walkway camera saw him run up the hill at noon today."


@pytest.mark.parametrize("note, draft", [
    ("unsupported claim: You told me it's his back left leg; notes say: nothing", TOLD),
    ("Unsupported claim: his back left leg; notes say: nothing about a leg", TOLD),      # the note may name a piece
    ("unsupported claim: You told me it's his back left leg...", TOLD),
    ("unsupported claim: You've told me it is his back left leg", "You've told me it is his back left leg."),
    ("unsupported claim: you said Rowan is coming by today", "Hm. You said Rowan is coming by today."),
    ("unsupported claim: I asked you should we bake the plum cake", "I asked you should we bake the plum cake?"),
    ("unsupported claim: You asked me is the oven warm enough by now", "You asked me is the oven warm enough by now."),
])
def test_backed(note, draft):
    assert backed_claim(note, draft, BLOCK)
    assert not backed_claim(note, draft, None) and not backed_claim(note, draft, "THREADS WITH JUNIPER (no open threads)")


# Each of these holds four true words of a thread. The first six got through the first version of this rule (its review, 2026-12-29).
@pytest.mark.parametrize("sentence", [
    "You said it is his back left leg and the camera agrees.",
    "I asked the camera and it is his back left leg.",
    "I see Rowan in the red coat, as you said.",
    "I told you the camera saw his back left leg.",
    "You said it is not his back left leg.",
    "I told you Rowan is coming by today in the red coat.",      # Juniper said it
    UP_THE_HILL,
    "You asked should we bake the plum cake.",                    # Orion asked it
    "You told me the oven is warm enough by now.",                # she asked whether it is
    "You told me is the oven warm enough by now.",
    "The camera saw Rowan is coming by today in the red coat.",
    "I saw you in the red coat.",
    "You said the green kettle is broken for good.",              # the quote says "I do not think" before it
    "You told me he likes the vet.",
    "Yesterday you told me it is his back left leg.",             # when it was said is one more claim
])
def test_not_backed(sentence):
    assert not backed_claim(f"unsupported claim: {sentence}; notes say: nothing", sentence, BLOCK)
    assert not backed_claim("unsupported claim: his back left leg", sentence, BLOCK)


def test_the_whole_sentence_counts_and_not_only_what_the_note_names():
    assert not backed_claim("unsupported claim: You told me it's his back left leg ...; notes say: nothing", UP_THE_HILL, BLOCK)
    assert not backed_claim("unsupported claim: his back left leg", TOLD + " The camera shows his back left leg.", BLOCK)      # one of two is not backed
    assert not backed_claim("unsupported claim: you said it is his back left leg", "It is a cold day.", BLOCK)                  # not in the draft
    assert not backed_claim("You told me it's his back left leg", TOLD, BLOCK)                                                   # not the form of the note
    assert not backed_claim("unsupported claim:", TOLD, BLOCK)


def test_a_lost_sentence_is_counted_and_a_reworded_one_is_not():
    draft = TOLD + " The camera saw him run."
    assert lost_sentences(draft, "Is he resting?", BLOCK) == 1
    assert lost_sentences(draft, "It was his back left leg, you said.", BLOCK) == 0
    assert lost_sentences("The camera saw him run.", "Is he resting?", BLOCK) == 0 and lost_sentences(draft, "", None) == 0
