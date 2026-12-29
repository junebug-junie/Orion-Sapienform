"""Could Juniper have read Orion's guess before she tapped? A check for copied words
(docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md).

It finds the guess's own words, not the same idea in other words. Two ways to count as copied:

* a run of five of the guess's words, two of them telling ones (a guess of four words: all of it, three telling), that is not
  on the card itself. The card's words are no sign of anything: she and the stranger were both shown them;
* right after a cue ("you'll say", "my guess", "I bet she"), the guess's words: all of it, or three in a row of a longer one, one of
  them telling. So "blue" alone never counts, and "my guess is blue" does. **A short guess is found only after a cue.**

Nothing here logs or returns a word.
"""
from __future__ import annotations

import re
from typing import Iterable, List

from orion.memory.mesh_edge import normalize, sentences

RUN_WORDS = 5
CUED_WORDS = 3
CUE_GAP = 5         # words that may stand between the cue and the guess, in one sentence
NEXT_GAP = 1        # and when a sentence or a line ends between them ("My guess? The blue one.")
_LEAD = re.compile(r"^(?:youll|you will|you are going to|youre going to) say(?: that)?\b")
_CUES = re.compile(
    r"\b(?:(?:you|she|juniper|they)(?:ll| will|d| would| might| may)|shell|shed|going to) "
    r"(?:say|answer|pick|choose|want|name|tell me|go for)\b(?: that)?\b"
    r"|\b(?:my|the|orions) (?:guess|prediction|bet|hunch)\b(?: is| was)?(?: that)?\b"
    r"|\bi(?:d| would)? (?:guess(?:ed)?|predict(?:ed)?|expect(?:ed)?)\b(?: that)?\b"
    r"|\bi(?:d| would)? (?:think|thought|bet|suspect) (?:that )?(?:you|she|juniper)(?: picks| chooses| says)?\b"
)
_COMMON = frozenset(
    "a about after all also always am an and any are as at be because been before but by can cant could did do does doesnt dont for "
    "from get go going good got had has have he her here hers him his how i id if ill im in into is isnt it its ive just know like "
    "lot make many maybe me more most much my never no not now of off often on one only or other our out over probably really said "
    "say she should so some something still such than that thats the their them then there these they thing things think this those "
    "time to too up us use very want was way we well were what when where which while who why will with would yes you youll your "
    "youre".split())


def _telling(words: List[str]) -> int:
    return len({w for w in words if w not in _COMMON})


def _runs(words: List[str], n: int) -> List[List[str]]:
    return [words[i:i + n] for i in range(len(words) - n + 1)]


def _has(run: List[str], text: str) -> bool:
    return f" {' '.join(run)} " in text


def guess_was_shown(guess: str, card: str, texts: Iterable[str]) -> bool:
    """Do ``texts`` hold the words of ``guess``? ``card`` is what the question card says."""
    words = _LEAD.sub("", normalize(guess)).split()
    if not words:
        return False
    n = min(RUN_WORDS, len(words))
    need = 2 if n == RUN_WORDS else 3
    on_card = f" {normalize(card)} "
    plain = [r for r in _runs(words, n) if _telling(r) >= need and not _has(r, on_card)]
    if len(words) <= CUED_WORDS:
        cued = [words]
    else:
        cued = [words, *(r for r in _runs(words, CUED_WORDS) if _telling(r))]
    for text in texts:
        folded = normalize(text)
        if any(_has(r, f" {folded} ") for r in plain):
            return True
        # Most texts end here: the search for a cue is the slow part. A source note like [person_fact:12] is left out of a
        # sentence and stays in the text as a whole, so a text with a bracket is looked at in full.
        if "[" not in text and not any(_has(r, f" {folded} ") for r in cued):
            continue
        said = [normalize(x) for x in sentences(text)]
        if _after_a_cue(folded, cued, NEXT_GAP) or any(_after_a_cue(x, cued, CUE_GAP) for x in said):
            return True
    return False


def _after_a_cue(folded: str, runs: List[List[str]], gap: int) -> bool:
    for cue in _CUES.finditer(folded):
        after = folded[cue.end():].split()
        for r in runs:
            near = gap if len(r) > 1 else NEXT_GAP    # one word may be any word: it has to follow almost at once
            if any(after[i:i + len(r)] == r for i in range(min(near, len(after)) + 1)):
                return True
    return False


__all__ = ["guess_was_shown"]
