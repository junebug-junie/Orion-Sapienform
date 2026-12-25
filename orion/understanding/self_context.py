"""Who the picture is happening to: Orion's own words, shown to Understanding as context (step 9b of
docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md, "Join 5: Self at the center").

Understanding may read Self. It may not write it, and it may not lean on it:

* The words have no handle, so no claim can cite them (prompt.py).
* A new claim that copies a run of them, in its text or in what it expects, is refused (``borrowed``, used by verify.py), unless the event it cites says the same
  words. Without this a line from "Who am I now?" could come back as a finding, with an event beside it that never said it.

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
SELECT want_id, words FROM heads WHERE status <> 'dropped' ORDER BY at DESC, want_id LIMIT {WANTS_SHOWN}
"""

_WORD = re.compile(r"[\w']+")


@dataclass(frozen=True)
class SelfContext:
    """``definition``, ``juniper``: rows of self_concept_history. ``unread``: what could not be read, by name."""
    definition: Mapping[str, Any]
    juniper: Optional[Mapping[str, Any]] = None
    wants: Sequence[str] = ()
    unread: tuple[str, ...] = ()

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
                "wants": len(self.wants), "unread": list(self.unread)}


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'").replace("_", " "))  # _so_ is markdown, not a word


def _runs(text: str, size: int) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def borrowed(said: str, self_texts: Collection[str], evidence: Collection[str]) -> bool:
    """``said`` copies Orion's words about themself, and no event the claim cites says them. A copy is BORROWED_WORDS in a row, or
    all of ``said`` when it is shorter. A claim that names a short want inside words of its own is no copy."""
    size = min(BORROWED_WORDS, len(_words(said)))
    if size < COPY_MIN:
        return False
    copied = {r for t in self_texts for r in _runs(t, size)} & _runs(said, size)
    return bool(copied - {r for t in evidence for r in _runs(t, size)})


__all__ = ["BORROWED_WORDS", "JUNIPER_PAGE_SQL", "SELF_DEFINITION_SQL", "SELF_TITLE", "STORY_SQL", "WANTS_SHOWN", "WANTS_SQL", "SelfContext", "borrowed"]
