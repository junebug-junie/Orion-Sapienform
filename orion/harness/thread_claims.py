"""Which sentences about earlier talk did a repair take out? Pure, and only for the record: nothing here changes a verdict.

The last check has no tool that shows earlier talk, so it can call a true sentence about it an "unsupported claim", and the repair then takes it
out. The prompt tells the judge not to (THREAD NOTES in harness_finalize_reflect.j2), and orion/harness/evals/thread_notes_eval.py measures that.

**There is no rule in code that puts such a sentence back.** Three were tried on 2026-12-29 and each let a made-up claim through. The last one
took only a whole quote by the right speaker, and still backed "You said it is his back left leg" when Juniper had said "I really doubt it is his
back left leg": the keeper may save a piece of a sentence, and the block does not show that it is one. A true sentence that is struck is a loss,
a false one that is let through is worse. A rule would first need the whole sentence kept beside each quote.
"""

from __future__ import annotations

import re
from typing import Optional

from orion.memory.mesh_edge import fold_words, normalize, sentences

RUN_WORDS = 4
_QUOTE = re.compile(r'"([^"\n]+)"')      # only the renderer of the block prints this mark (orion/memory/threads/block.py)
_SAID = re.compile(r"\b(?:you|i)(?:ve)? (?:(?:had|have|already|also) )?(?:said|told|asked|mentioned|wrote)\b")


def _words(text: str) -> list[str]:
    return fold_words(normalize(text))


def _shared(words: list[str], quotes: list[list[str]]) -> bool:
    """Whether they share four words in a row with one quote, or hold the whole of a quote of three."""
    text = f" {' '.join(words)} "
    return any(f" {' '.join(q[i:i + n])} " in text for q in quotes for n in [min(RUN_WORDS, len(q))] for i in range(len(q) - n + 1))


def lost_sentences(draft_text: str, final_text: str, block: Optional[str]) -> list[str]:
    """The sentences of the draft that say what was said earlier, in words of a shown thread, and are not in the reply that was sent.

    At least these: one that says it in other words than the thread is not found."""
    quotes = [q for q in (_words(x) for x in _QUOTE.findall(block or "")) if len(q) >= 3]
    kept, lost = _words(final_text), []
    for s in sentences(draft_text):
        words = _words(s)
        mine = [q for q in quotes if _shared(words, [q])]
        if mine and _SAID.search(" ".join(words)) and not _shared(kept, mine):
            lost.append(s)
    return lost


__all__ = ["lost_sentences"]
