"""Is this a sentence about earlier talk that repeats a quote of the threads Orion was shown? Pure.

The last check sees no earlier talk, so it can call a true sentence about it an "unsupported claim", and the repair then takes the sentence
out. A thread Orion was shown is evidence of what was said, and of nothing else. A wrong "yes" here sends a made-up claim to Juniper, and a
wrong "no" leaves things as they were before there were threads. So only one shape counts, for the **whole sentence of the draft** and not for
the piece of it that the note names:

    you / I  +  said, told, asked, mentioned or wrote  +  (me / you, that)  +  the whole quote, word for word, and nothing more

- The block quotes two things: a doubt (Juniper said "...") and an open question (You owe Juniper an answer: "..."). What Orion found with a
  dig has a tool result, and the judge sees that.
- The speaker and the kind are those of the quote: Juniper is "you", Orion is "I", and a question was asked, not told.
- Never backed: a quote that was cut, because its end can turn it round; one with "I" or "you" in it, because they would point at the wrong
  person; one with "today" or "tomorrow", because it may have been said on another day.

Two reviews (2026-12-29) broke looser versions that took part of a quote and a few free words. Do not loosen it without their cases in the tests.
"""

from __future__ import annotations

import re
from typing import Optional

from orion.memory.mesh_edge import fold_words, normalize, sentences

QUOTE_WORDS = 3
UNSUPPORTED = "unsupported claim:"
# The lines of the block that hold a quote (orion/memory/threads/block.py, ``_doubt`` and ``_owed``). The renderer prints no other double quote
# mark: one inside a title or a quote becomes a single one, so nobody's words can look like such a line. Who owes the answer did not ask.
_QUOTES = ((re.compile(r'\]\. IN DOUBT: Juniper said "([^"\n]+)"'), "you", False), (re.compile(r'\]\. IN DOUBT: you said "([^"\n]+)"'), "i", False),
           (re.compile(r'\bYou owe Juniper (?:an answer|a yes or no) since [^"\n]{0,60}: "([^"\n]+)"'), "you", True),
           (re.compile(r'\bJuniper owes you (?:an answer|a yes or no) since [^"\n]{0,60}: "([^"\n]+)"'), "i", True))
_NOTES_SAY = re.compile(r";\s*notes say\b", re.I)
_SAID = re.compile(r"^(you|i)(?:ve| have| had)? (?:already |also )?(?:(asked)|said|told|mentioned|wrote)(?: me| you)? (.+)$")
_SHORT = {"its": "it is", "hes": "he is", "shes": "she is", "theyre": "they are", "thats": "that is"}      # folding drops the apostrophe
_WHO = frozenset("i im ive ill id me my mine myself we us our ours you youre youve youll youd your yours yourself".split())
_WHEN = frozenset("today tonight tomorrow yesterday now this last next ago later soon morning afternoon evening here there just".split())
Quote = tuple[str, bool, str]      # who said it as Orion would name them, whether it was a question, its words


def _words(text: str) -> list[str]:
    return " ".join(_SHORT.get(w, w) for w in fold_words(normalize(text))).split()


def _quotes(block: Optional[str]) -> set[Quote]:
    out: set[Quote] = set()
    for line, who, asked in _QUOTES:
        for q in line.findall(block or ""):
            words = _words(q)
            if len(words) >= QUOTE_WORDS and not q.rstrip().endswith("...") and not (_WHO | _WHEN) & set(words):
                out.add((who, asked, " ".join(words)))
    return out


def _quoted(sentence: str, quotes: set[Quote]) -> Optional[str]:
    """The quote that this sentence repeats, else None."""
    said = _SAID.match(" ".join(_words(sentence)))
    if said is None:
        return None
    rest = said.group(3)      # "which" folds to "that", so a leading "that" may belong to the quote
    return next((part for part in (rest, rest.removeprefix("that ")) if (said.group(1), bool(said.group(2)), part) in quotes), None)


def _holds(words: list[str], part: str) -> bool:
    return bool(part) and f" {part} " in f" {' '.join(words)} "


def backed_claim(note: str, draft_text: str, block: Optional[str]) -> bool:
    """Whether an "unsupported claim:" note is about earlier talk that a shown thread backs. A note whose words are in no sentence of the
    draft, or in one that is more than that talk, is not."""
    quotes = _quotes(block)
    if not quotes or not str(note).strip().lower().startswith(UNSUPPORTED):
        return False
    claim = " ".join(_words(_NOTES_SAY.split(str(note).strip()[len(UNSUPPORTED):], maxsplit=1)[0]))
    named = [s for s in sentences(draft_text) if _holds(_words(s), claim)]
    return bool(named) and all(_quoted(s, quotes) for s in named)


def lost_sentences(draft_text: str, final_text: str, block: Optional[str]) -> int:
    """How many sentences of the draft that repeat a quote of a shown thread are not in the reply that was sent."""
    quotes, kept = _quotes(block), _words(final_text)
    parts = [part for s in sentences(draft_text) if (part := _quoted(s, quotes))]
    return sum(not _holds(kept, part) for part in parts)


__all__ = ["backed_claim", "lost_sentences"]
