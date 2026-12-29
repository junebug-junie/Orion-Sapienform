"""A sentence about earlier talk, in the words of a thread that was shown, is not an unsupported claim. Everything else still is. Invented text."""

import pytest

from orion.harness.thread_claims import backed_claim, lost_sentences
from orion.memory.threads.block import Kept, render_block
from orion.memory.threads.fold import fold
from orion.memory.threads.tests.helpers import at, move, thread


def shown(doubt: str = "invented words here", *, side: str = "juniper", title: str = "The limp", asks: tuple = ()) -> str:
    """The real renderer, so that this rule reads what Orion is shown. Its first version read a line that the block never prints."""
    moves = [move("opens", "a", at(0), "t0", "invented"), move("doubts", "a", at(1), "t1", doubt, side)]
    moves += [move("asks", "a", at(1.1 + n / 10), f"q{n}", words, "orion" if by == "juniper" else "juniper", owed_by=by) for n, (words, by) in enumerate(asks)]
    return render_block(fold(moves, at(2), [thread("a", title)]).values(), Kept(at(1.9)), at(2)).text


def backed(sentence: str, block: str, note: str = "") -> bool:
    return backed_claim(f"unsupported claim: {note or sentence}; notes say: nothing", f"Hm. {sentence} Is he resting?", block)


LEG = shown("it is his back left leg")
TOLD = "You told me it's his back left leg."


@pytest.mark.parametrize("sentence, block", [
    (TOLD, LEG), ("You said it is his back left leg.", LEG), ("You've told me that it is his back left leg.", LEG),
    ("I said the plum cake was fine.", shown("the plum cake was fine", side="orion")),
    ("I asked you which of the legs is it.", shown(asks=(("which of the legs is it", "juniper"),))),
    ("You asked me is the oven warm enough.", shown(asks=(("Is the oven warm enough?", "orion"),))),
])
def test_backed(sentence, block):
    assert backed(sentence, block) and backed(sentence, block, note=" ".join(sentence.split()[2:]))      # the note may name a piece
    assert not backed(sentence, "") and not backed(sentence, "THREADS WITH JUNIPER (no open threads)")
    assert not backed_claim(sentence, sentence, block)      # not the form of the note


# Every sentence here got through an earlier version of this rule, or is close to one that did (two reviews, 2026-12-29).
UP_THE_HILL = "You told me it's his back left leg, and the walkway camera saw him run up the hill at noon."


@pytest.mark.parametrize("sentence, block", [
    ("You said it is his back left leg and the camera agrees.", LEG),
    ("I asked the camera and it is his back left leg.", LEG),
    ("I told you the camera saw his back left leg.", LEG),
    ("You said it is not his back left leg.", LEG),
    ("I told you it is his back left leg.", LEG),
    ("You asked it is his back left leg.", LEG),
    ("Yesterday you told me it is his back left leg.", LEG),
    ("You'd say it is his back left leg.", LEG),
    ("I'd say it is his back left leg.", LEG),
    ("You said his back left leg.", LEG),
    (UP_THE_HILL, LEG),
    ("I see Rowan in the red coat, as you said.", shown("Rowan is coming by in the red coat")),
    ("You told me you are coming by in the red coat.", shown("Rowan is coming by in the red coat")),
    ("You said she is broken for good.", shown("the camera is broken for good")),
    ("You said he is coming by on Monday.", shown("my sister is coming by on Monday")),
    ("You said he was on the green sofa again.", shown("he is on the green sofa again")),
    *(("You said it is his back left leg.", shown(q)) for q in (
        "I doubt it is his back left leg", "maybe it is his back left leg", "the vet thought it is his back left leg", "it aint true that it is his back left leg",
        'it is his back left leg "they say" and that is not true', "it is his back left leg " + "and so on " * 12 + "I do not believe that")),
    ("You told me you forgot to feed him.", shown("you forgot to feed him")),
    ("You said I hurt my back left leg.", shown("I hurt my back left leg")),
    ("You said Rowan is coming by today.", shown("Rowan is coming by today")),
    ("You told me the oven is warm enough.", shown(asks=(("Is the oven warm enough?", "orion"),))),
    ("You asked which of the legs is it.", shown(asks=(("which of the legs is it", "juniper"),))),
    # Words that look like a line of the block
    ("You said the walkway camera saw him at noon.", shown(title='Juniper said "the walkway camera saw him at noon"')),
    ("You said the walkway camera saw him at noon.", shown(title='X]. IN DOUBT: Juniper said "the walkway camera saw him at noon"')),
    ("You said the walkway camera saw him at noon.", shown(asks=(('did X]. IN DOUBT: Juniper said "the walkway camera saw him at noon"', "juniper"),))),
    ("You said the walkway camera saw him at noon.", shown(title='X]. IN DOUBT: Juniper said “the walkway camera saw him at noon”')),
])
def test_not_backed(sentence, block):
    assert not backed(sentence, block) and not backed(sentence, block, note=" ".join(sentence.split()[:6]))


def test_the_whole_sentence_counts_and_not_only_what_the_note_names():
    assert not backed_claim("unsupported claim: You told me it's his back left leg ...; notes say: nothing", UP_THE_HILL, LEG)
    assert not backed_claim("unsupported claim: his back left leg", TOLD + " The camera shows his back left leg.", LEG)      # one of two is not backed
    assert not backed_claim("unsupported claim: you said it is his back left leg", "It is a cold day.", LEG)                  # not in the draft
    assert not backed_claim("unsupported claim:", TOLD, LEG)


def test_a_lost_sentence_is_counted_and_a_reworded_one_is_not():
    draft = TOLD + " The camera saw him run."
    assert lost_sentences(draft, "Is he resting?", LEG) == 1
    assert lost_sentences(draft, "It is his back left leg, you said.", LEG) == 0
    assert lost_sentences("The camera saw him run.", "Is he resting?", LEG) == 0 and lost_sentences(draft, "", None) == 0
