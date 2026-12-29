"""Is this a sentence about earlier talk, in the words of a thread that Orion was shown? Pure.

The last check sees no earlier talk, so it can call a true sentence about it an "unsupported claim", and the repair then takes the sentence
out. A thread Orion was shown is evidence of what was said. It is evidence of nothing else: "the camera saw her" is not backed because a
thread names her. So all of this must hold, and what falls outside is judged as it was before:

- the sentence says that somebody said it ("you told me", "I asked you");
- it shares a run of four words with a quote of the shown block, or holds a whole quote of three or more;
- the claim adds little of its own, so that a second claim can not ride along in the same sentence.
"""

from __future__ import annotations

import re
from typing import Optional

from orion.memory.mesh_edge import fold_words, normalize, sentences

RUN_WORDS = 4
WHOLE_QUOTE_WORDS = 3
OWN_WORDS = 6
UNSUPPORTED = "unsupported claim:"
_QUOTE = re.compile(r'"([^"\n]+)"')
_NOTES_SAY = re.compile(r";\s*notes say\b", re.I)
# Who said it. Verbs of saying only: "I saw you" and "you were at the door" are claims about seeing.
_SAID = re.compile(r"\b(?:you|i) (?:(?:had|have|ve|already|just|once|also|first|did) )*(?:said|say|told|tell|asked|ask|mentioned|mention|wrote|write)\b")


def _words(text: str) -> list[str]:
    return fold_words(normalize(text))


def _runs(block: str) -> list[list[str]]:
    quotes = (_words(q.removesuffix("...")) for q in _QUOTE.findall(block or ""))
    return [q for q in quotes if len(q) >= WHOLE_QUOTE_WORDS]


def _shared(words: list[str], quotes: list[list[str]]) -> int:
    """The longest run of words shared with one quote, 0 when it is too short to count."""
    best = 0
    for q in quotes:
        need = min(RUN_WORDS, len(q))
        for i in range(len(words)):
            for j in range(len(q)):
                n = 0
                while i + n < len(words) and j + n < len(q) and words[i + n] == q[j + n]:
                    n += 1
                if n >= need:
                    best = max(best, n)
    return best


def _holds(words: list[str], part: list[str]) -> bool:
    return bool(part) and f" {' '.join(part)} " in f" {' '.join(words)} "


def _says_so(sentence: str) -> bool:
    return bool(_SAID.search(normalize(sentence)))


def backed_claim(note: str, draft_text: str, block: Optional[str]) -> bool:
    """Whether an "unsupported claim:" note is about earlier talk that a shown thread backs."""
    if not block or not str(note).strip().lower().startswith(UNSUPPORTED):
        return False
    claim = _NOTES_SAY.split(str(note).strip()[len(UNSUPPORTED):], maxsplit=1)[0]
    words = _words(claim)
    shared = _shared(words, _runs(block))
    if not shared or len(words) - shared > OWN_WORDS:
        return False
    # The note may leave out who said it. Then the sentence of the draft that it was cut from has to say so, word for word.
    return _says_so(claim) or any(_holds(_words(s), words) and _says_so(s) and len(_words(s)) - shared <= OWN_WORDS for s in sentences(draft_text))


def lost_sentences(draft_text: str, final_text: str, block: Optional[str]) -> int:
    """How many sentences of the draft that said what was said earlier, backed by a shown thread, are not in the reply that was sent."""
    quotes = _runs(block or "")
    kept = _words(final_text)
    lost = 0
    for s in sentences(draft_text):
        words = _words(s)
        mine = [q for q in quotes if _shared(words, [q])]
        lost += bool(mine and _says_so(s) and not _shared(kept, mine))
    return lost


__all__ = ["backed_claim", "lost_sentences"]
