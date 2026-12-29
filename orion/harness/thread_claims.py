"""Is this a sentence about earlier talk, in the words of a thread that Orion was shown? Pure.

The last check sees no earlier talk, so it can call a true sentence about it an "unsupported claim", and the repair then takes the sentence
out. A thread Orion was shown is evidence of what was said, and of nothing else. A false lift would send a made-up claim, so only one shape
counts, for the **whole sentence of the draft** and not for the piece of it that the note names:

    you / I  +  a verb of saying  +  at most a few small words  +  the quote, and then nothing

- The block quotes two things: a doubt (Juniper said "...") and an open question (You owe Juniper an answer: "..."). So those are what it can
  back. What Orion found with a dig has a tool result, and the judge sees that.
- The speaker and the kind of saying are those of the quote: Juniper is "you", Orion is "I", and a question was asked, not told.
- The quoted part is four words in a row, or the whole of a quote of three. A quote with "not" in the part that is left out counts for nothing.
- One word more, before or after ("... and the camera agrees"), and the sentence is judged as it was before there were threads.
"""

from __future__ import annotations

import re
from typing import Optional

from orion.memory.mesh_edge import fold_words, normalize, sentences

RUN_WORDS = 4
WHOLE_QUOTE_WORDS = 3
UNSUPPORTED = "unsupported claim:"
# The three lines of the block that hold a quote (orion/memory/threads/block.py, ``_doubt`` and ``_owed``). Who owes the answer did not ask it.
_QUOTES = ((re.compile(r'\bJuniper said "([^"\n]+)"'), "you", False), (re.compile(r'\byou said "([^"\n]+)"'), "i", False),
           (re.compile(r'\bYou owe Juniper [^"\n]{0,80}: "([^"\n]+)"'), "you", True), (re.compile(r'\bJuniper owes you [^"\n]{0,80}: "([^"\n]+)"'), "i", True))
_NOTES_SAY = re.compile(r";\s*notes say\b", re.I)
_SAID = re.compile(r"^(you|i)(?:ve|d)? (?:(?:had|have|already|just|once|also|first|did) )*(?:(asked|ask)|said|say|told|tell|mentioned|mention|wrote|write)\b ?(.*)$")
# What may stand between the verb and the quote. Function words only, so no second claim and no "not" fits there.
# Folding drops the apostrophe: "it's" is "its".
_SMALL = frozenset("me you us that thats if it its is was were are he hes she shes they theyre him her them his their the a an about".split())
_NOT = frozenset("not no never none nothing nobody nor neither cannot without if unless".split())
SMALL_WORDS = 4


def _words(text: str) -> list[str]:
    return fold_words(normalize(text))


def _denies(words: list[str]) -> bool:
    return any(w in _NOT or (len(w) > 3 and w.endswith("nt") and w[:-2] in ("do", "does", "did", "is", "are", "was", "were", "wo", "would", "ca", "could", "should", "has", "have", "had"))
               for w in words)


Quote = tuple[str, bool, list[str]]      # who said it as Orion would name them, whether it was a question, its words


def _quotes(block: Optional[str]) -> list[Quote]:
    out: list[Quote] = []
    for line, who, asked in _QUOTES:
        for q in line.findall(block or ""):
            words = _words(q.removesuffix("..."))
            out.append((who, asked, words[:-1] if q.endswith("...") else words))      # the last word of a quote that was cut may be half a word
    return [q for q in out if len(q[2]) >= WHOLE_QUOTE_WORDS]


def _quoted(sentence: str, quotes: list[Quote]) -> Optional[list[str]]:
    """The quoted part of a sentence of the one shape that counts, else None."""
    said = _SAID.match(" ".join(_words(sentence)))
    if said is None:
        return None
    who, asked, rest = said.group(1), bool(said.group(2)), said.group(3).split()
    for skip in range(min(SMALL_WORDS, len(rest)) + 1):
        if any(w not in _SMALL for w in rest[:skip]):
            return None
        part = rest[skip:]
        for speaker, question, quote in quotes:
            if (speaker, question) != (who, asked) or len(part) < min(RUN_WORDS, len(quote)):
                continue
            for at in range(len(quote) - len(part) + 1):
                if quote[at:at + len(part)] == part and not _denies(quote[:at] + quote[at + len(part):]):
                    return part
    return None


def _holds(words: list[str], part: list[str]) -> bool:
    return bool(part) and f" {' '.join(part)} " in f" {' '.join(words)} "


def backed_claim(note: str, draft_text: str, block: Optional[str]) -> bool:
    """Whether an "unsupported claim:" note is about earlier talk that a shown thread backs. A note whose words are in no sentence of the
    draft, or in one that is more than that talk, is not."""
    quotes = _quotes(block)
    if not quotes or not str(note).strip().lower().startswith(UNSUPPORTED):
        return False
    claim = _NOTES_SAY.split(str(note).strip()[len(UNSUPPORTED):], maxsplit=1)[0].strip().rstrip(".… ")
    named = [s for s in sentences(draft_text) if _holds(_words(s), _words(claim))]
    return bool(named) and all(_quoted(s, quotes) for s in named)


def lost_sentences(draft_text: str, final_text: str, block: Optional[str]) -> int:
    """How many sentences of the draft that said what was said earlier, backed by a shown thread, are not in the reply that was sent."""
    quotes, kept = _quotes(block), _words(final_text)
    parts = [part for s in sentences(draft_text) if (part := _quoted(s, quotes))]
    return sum(not _holds(kept, part) for part in parts)


__all__ = ["backed_claim", "lost_sentences"]
