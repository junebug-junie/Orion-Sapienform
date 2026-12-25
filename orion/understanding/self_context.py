"""Who the picture is happening to: Orion's own words, shown to Understanding as context (step 9b of
docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md, "Join 5: Self at the center").

Understanding may read Self. It may not write it, and it may not lean on it:

* The words have no handle, so no claim can cite them (prompt.py).
* A name that only those words say is refused in a claim (``unsaid_names``), and with them on, a claim leaves by the model's word only when an
  event shows why (verify.py).
* A new claim that copies a run of them, in its text or in what it expects, is refused (``borrowed``, used by verify.py), unless an event it cites says the same
  words as its own (evidence.said_first). Without this a line from "Who am I now?" could come back as a finding, with an event beside it that never said it.

Nothing here cuts or changes Orion's text. Without an answer that was told as a story there is no section at all: a page about Juniper and a list
of wants do not say who Orion is."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Collection, Mapping, Optional, Sequence

from orion.dig.wants import _HEADS
from orion.self_state.reader import SELF_DEFINITION_SQL

SELF_TITLE = "Who this is happening to (Orion's own words, context only, never evidence)"
WANTS_SHOWN = 5  # as many as chat's working context seats
BORROWED_WORDS = 8  # a run this long is a copy, not a shared phrase
COPY_MIN = 3  # two words say nothing of whose they are

JUNIPER_PAGE_SQL = """
SELECT entry_id, content, version, created_at FROM self_concept_history
WHERE concept_id = 'page:juniper' AND produced_by = 'core_page_fold'
ORDER BY created_at DESC LIMIT 1
"""
# The answers before the story are audits of parts, and a change note does not tell the two apart. What does is the sitting that
# wrote the row: it kept the story it was shown (the same link as EARLIER_ANSWER_SQL in orion/curiosity/self_now_sitting.py). The
# column comes with the story's own migration, hence to_jsonb: before it, no row is a story.
STORY_SQL = """
SELECT 1 AS yes FROM self_now_sitting s
WHERE 'self-definition:' || s.run_id = %(entry_id)s AND to_jsonb(s)->>'story_refs' IS NOT NULL
"""
WANTS_SQL = f"""
WITH {_HEADS}
SELECT event_id, words FROM heads WHERE status <> 'dropped' ORDER BY at DESC, want_id LIMIT {WANTS_SHOWN}
"""

# The very rows a run was shown. A row of either table is never rewritten, so its id gives the same words again.
# ``withdrawn_at`` comes with PR #5941: Orion can take an answer back.
PAGES_BY_ID_SQL = """
SELECT entry_id, content, to_jsonb(h)->>'withdrawn_at' AS withdrawn_at FROM self_concept_history h WHERE entry_id = ANY(%(ids)s)
"""
WANTS_BY_ID_SQL = "SELECT event_id, words FROM orion_want_event WHERE event_id = ANY(%(ids)s)"
# Stands for the words in the prompt a run saves. A run's saved state is kept for good, and Orion can take an answer back.
SELF_PLACE = "<<Orion's own words go here>>"

_WORD = re.compile(r"[\w']+")
_NAME = re.compile(r"[^\W\d_]\w+")
_BOTH = {"orion", "juniper"}  # every event is about one of them, also when it does not say the name


@dataclass(frozen=True)
class SelfContext:
    """``definition``, ``juniper``: rows of self_concept_history. ``unread``: what could not be read, by name."""
    definition: Mapping[str, Any]
    juniper: Optional[Mapping[str, Any]] = None
    wants: Sequence[str] = ()
    unread: tuple[str, ...] = ()
    want_ids: Sequence[str] = ()

    def lines(self) -> list[str]:
        out = ["Who Orion is now, as Orion last wrote it:", self.definition["content"].strip()]
        if self.wants:
            out += ["What Orion wants, in Orion's words:", *(f"- {' '.join(w.split())}" for w in self.wants)]
        if self.juniper:
            out += ["Who Juniper is to Orion, as Orion last wrote it:", self.juniper["content"].strip()]
        return out

    def texts(self) -> list[str]:
        """The words a claim may not copy."""
        return [self.definition["content"], *self.wants, *([self.juniper["content"]] if self.juniper else [])]

    def refs(self) -> dict[str, Any]:
        """Which versions were shown. No words: this goes on the bus."""
        return {"definition": self.definition["entry_id"], "juniper": self.juniper["entry_id"] if self.juniper else None,
                "wants": list(self.want_ids), "unread": list(self.unread)}


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'").replace("_", " "))  # _so_ is markdown, not a word


def _runs(text: str, size: int) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def borrowed(said: str, self_texts: Collection[str], evidence: Collection[str]) -> bool:
    """``said`` copies Orion's words about themself, and ``evidence`` does not say them. A copy is BORROWED_WORDS in a row, or
    all of ``said`` when it is shorter. ``evidence``: only what is a source for
    those words (evidence.said_first). A claim that names a short want inside words of its own is no copy."""
    size = min(BORROWED_WORDS, len(_words(said)))
    if size < COPY_MIN:
        return False
    copied = {r for t in self_texts for r in _runs(t, size)} & _runs(said, size)
    return bool(copied - {r for t in evidence for r in _runs(t, size)})


def with_own_words(prompt: str, me: SelfContext) -> str:
    """The prompt as the model gets it."""
    return prompt.replace(SELF_PLACE, "\n".join(me.lines()), 1)


def _names(text: str) -> tuple[set[str], set[str]]:
    """(words never written small, those of them that have their capital inside a sentence), in small letters."""
    text = text.replace("_", " ")  # _so_ is markdown, and lapilli_27b names Lapilli
    big: set[str] = set()
    inside: set[str] = set()
    small: set[str] = set()
    for m in _NAME.finditer(text):
        word = m.group()
        if not word[0].isupper():
            small.add(word)
            continue
        big.add(word.lower())
        before = text[max(0, m.start() - 4):m.start()].rstrip(" *\"'“‘(")  # a new line starts a sentence
        if before and (before[-1].isalnum() or before[-1] in ",;&’'"):
            inside.add(word.lower())
    return big - small, inside - small


def unsaid_names(said: str, self_texts: Collection[str], evidence: Collection[str]) -> set[str]:
    """Names in ``said`` that Orion's own words have and no event the claim cites says: the model can only have them from there. By
    their capital, so a name that both texts have only at the start of a sentence is not seen."""
    mine, mine_inside = _names(said)
    theirs, theirs_inside = _names("\n".join(self_texts))
    heard = {w.lower() for t in evidence for w in _NAME.findall(t.replace("_", " "))}
    return ((mine & theirs) & (mine_inside | theirs_inside)) - heard - _BOTH


__all__ = ["BORROWED_WORDS", "JUNIPER_PAGE_SQL", "SELF_DEFINITION_SQL", "PAGES_BY_ID_SQL", "SELF_PLACE", "SELF_TITLE", "STORY_SQL", "WANTS_SHOWN", "WANTS_BY_ID_SQL", "WANTS_SQL", "SelfContext", "borrowed", "unsaid_names", "with_own_words"]
