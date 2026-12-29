"""A sentence about earlier talk, in the words of a thread that was shown, is not an unsupported claim. Everything else still is. Invented text."""

import pytest

from orion.harness.thread_claims import backed_claim, lost_sentences

BLOCK = ('THREADS WITH JUNIPER (kept up to 13:40, nothing waiting)\n'
         '- The dog\'s limp [9ef2b496]. Juniper said "it is his back left leg". Open since Mon 09:00.\n'
         '- Rowan\'s visit [5b1c77e0]. Juniper said "Rowan is coming by today in the red coat". Open since Tue 09:00.')
TOLD = "You told me it's his back left leg."


@pytest.mark.parametrize("note, draft", [
    ("unsupported claim: You told me it's his back left leg; notes say: nothing", TOLD),
    ("Unsupported claim: his back left leg; notes say: nothing about a leg", TOLD),      # who said it is in the sentence it was cut from
    ("unsupported claim: you said Rowan is coming by today in the red coat", "You said Rowan is coming by today in the red coat."),
])
def test_backed(note, draft):
    assert backed_claim(note, draft, BLOCK)
    assert not backed_claim(note, draft, None) and not backed_claim(note, draft, "THREADS WITH JUNIPER (no open threads)")


@pytest.mark.parametrize("note, draft", [
    ("unsupported claim: the camera saw Rowan in the red coat", "The camera saw Rowan in the red coat."),
    ("unsupported claim: the camera saw Rowan is coming by today in the red coat", "The camera saw Rowan is coming by today in the red coat."),
    ("unsupported claim: I saw you in the red coat", "I saw you in the red coat."),
    ("unsupported claim: the camera shows his back left leg", TOLD + " The camera shows his back left leg."),       # another sentence is backed, not this one
    ("unsupported claim: You told me it's his back left leg and the camera saw him run up the hill at noon", TOLD),      # a second claim rides along
    ("unsupported claim: You told me he likes the vet", "You told me he likes the vet."),
    ("You told me it's his back left leg", TOLD),      # not the form that the prompt asks for
])
def test_not_backed(note, draft):
    assert not backed_claim(note, draft, BLOCK)


def test_a_lost_sentence_is_counted_and_a_reworded_one_is_not():
    draft = TOLD + " The camera saw him run."
    assert lost_sentences(draft, "Is he resting?", BLOCK) == 1
    assert lost_sentences(draft, "It was his back left leg, you said.", BLOCK) == 0
    assert lost_sentences("The camera saw him run.", "Is he resting?", BLOCK) == 0 and lost_sentences(draft, "", None) == 0
