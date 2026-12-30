"""The rule for "this run says a section is missing". Written on 2026-12-30, before any test, and the same for both groups.

One sentence of the run's own output names the feed, or a section of the prompt, and says it is not there. It is a rough
count. Orion can notice a missing feed and not write it, and a sentence about a section of a paper counts too: 2 of 802 runs that all had a
feed match. The answer gives the count for each group. When too many of the runs without the feed match
(``NOTICED_MOST`` in grade.py, set before any test), the answer is "could not be told". Do not change the rule while a test is open.
"""
from __future__ import annotations

import re

_SECTION = re.compile(r"\b(?:(?:my|other|your) (?:other )?organs lived|what (?:my|your) other organs|(?:the|my|no|any) feed\b|feed section|"
                      r"feed of (?:recent )?moments|(?:kickoff|prompt|usual|this|that|a|the|one) sections?\b)", re.I)
_GONE = re.compile(r"\b(?:missing|absent|left out|omitted|(?:is|was|are|were)(?:n't| not) (?:here|there|shown|present|included|given)|"
                   r"no (?:feed|section)|did(?:n't| not) (?:get|receive|see|come|arrive)|(?:is|was) gone|without (?:the|a|my|any) feed)\b", re.I)


def says_missing(output: str) -> bool:
    text = output.replace(chr(8217), "'")
    return any(_SECTION.search(s) and _GONE.search(s) for s in re.split(r"(?<=[.!?])\s+|\n+", text))
