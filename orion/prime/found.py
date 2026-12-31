"""What a run found, in Orion's own words: one line at the end of its reply (orion/prime/gate.py asks for it).

One parser for everyone who shows it: Prime's hand-back and act note, Orion's event history, their now, and the email to Juniper.
Text only, and no import of the rest of Prime, so all of them can use it.
"""

from __future__ import annotations

import re
from typing import Optional

FOUND_MARK = "FOUND:"
FOUND_CHARS = 600
# How the close note of a concern that Prime let go is built (``let_go_note``): code's prefix, then Prime's own reason.
LET_GO_PREFIX = "dropped unresolved:"
NO_REASON = "no reason given"   # what the note says when Prime gave none
# Between an act's own note and the finding (``with_found``).
IN_NOTE = " | found: "
# Said in front of the start of a reply that has no FOUND line. It is not a summary, and nobody should read it as one.
NO_LINE = "(no FOUND line; the reply begins:) "
_BEGINS_CHARS = 400
# The line is asked for at the end. A NEEDS_JUNIPER line, and a signature, can still come after it.
_TAIL_LINES = 4
_FOUND = re.compile(r"^[\s>*_`#-]*FOUND\s*:[\s*_`]*(.*?)[\s*_`]*$")
_PASS = re.compile(r"^(?:none|n/?a|-+)?[.!]?$", re.IGNORECASE)


def cut(text: str, limit: int) -> str:
    """One line of at most ``limit`` characters, cut between words."""
    said = " ".join((text or "").split())
    if len(said) <= limit:
        return said
    head = said[: max(1, limit - 1)]
    space = head.rfind(" ")
    return (head[:space] if space > limit // 2 else head).rstrip() + "…"


def found_line(text: str) -> Optional[str]:
    """What the reply's own FOUND line says, or None."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    for line in reversed(lines[-_TAIL_LINES:]):
        got = _FOUND.match(line)
        if got:
            return None if _PASS.match(got.group(1)) else cut(got.group(1), FOUND_CHARS)
    return None


def finding(text: str) -> Optional[str]:
    """The FOUND line; without one the start of the reply, and it says that it is only that. None for an empty reply."""
    said = found_line(text)
    if said:
        return said
    begins = cut(text, _BEGINS_CHARS)
    return f"{NO_LINE}{begins}" if begins else None


def with_found(note: str, found: Optional[str], limit: int) -> str:
    """The act's note with the finding after it. Too long: the finding is kept, and the note gives way down to a third."""
    note = note.replace(IN_NOTE, "; found: ")   # the first mark in a stored note is always ours
    if not found:
        return note[:limit]
    room = max(limit // 3, limit - len(IN_NOTE) - len(found))
    head = note if len(note) <= room else cut(note, room)
    return f"{head}{IN_NOTE}{cut(found, limit - len(IN_NOTE) - len(head))}"


def split_found(note: str) -> tuple[str, Optional[str]]:
    """(the note without it, the finding or None)."""
    head, mark, found = (note or "").partition(IN_NOTE)
    return (head, found.strip() or None) if mark else (note or "", None)


def let_go_note(why: str) -> str:
    """The only writer of a note that starts with LET_GO_PREFIX. Everything after the prefix is Prime's own reason."""
    return f"{LET_GO_PREFIX} {(why or '')[:200] or NO_REASON}"


def own_words(note: Optional[str]) -> Optional[str]:
    """What Orion wrote in one of Prime's close notes, without the part code wrote. The two builders in this file are the only ones that
    put Orion's words in a note, so every other note is code's from end to end: None. The view orion_scope.grammar_acts takes the same
    part out in SQL (scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql); a test runs both on the same notes."""
    note = note or ""
    said = note[len(LET_GO_PREFIX) + 1:] if note.startswith(f"{LET_GO_PREFIX} ") else (split_found(note)[1] or "")
    said = said.strip()
    return None if said in ("", NO_REASON) else said


__all__ = ["FOUND_CHARS", "FOUND_MARK", "IN_NOTE", "LET_GO_PREFIX", "NO_LINE", "NO_REASON", "cut", "finding", "found_line", "let_go_note",
           "own_words", "split_found", "with_found"]
