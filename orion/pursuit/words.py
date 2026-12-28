"""What is known about the words a pursuit began with, and how a reader says it. Pure, no imports: Prime reads it too."""
from __future__ import annotations

# Whether the words Orion took it up with followed outside content, as their readers are told. The now and the days leave no mark on a reader, so
# the note stands beside the words themselves. "Nobody saw" is not "it was contaminated". A clean one has no note.
PURSUIT_WORDS_NOTES = {
    "clean": "", "marked": "words may follow outside content", "unseen": "nobody saw all that was read before these words",
    "unchecked": "words not checked when this was stored"}


def without_unclean_pursuit_words(label: str) -> str:
    """The label of a pursuit's moment or arc for a reader that must not see words nobody knows to be clean: Prime (orion/prime/pursuits.py says
    why). The note stands right before a moment's words and last in an arc's label, so words that repeat a note can only hide themselves."""
    for note in filter(None, PURSUIT_WORDS_NOTES.values()):
        head, found, _ = label.partition(f" ({note}): ")
        if found:
            return f"{head}: its words are not shown here ({note})"
        if label.endswith(f" ({note})"):
            return f"a pursuit, its words are not shown here ({note})"
    return label


__all__ = ["PURSUIT_WORDS_NOTES", "without_unclean_pursuit_words"]
