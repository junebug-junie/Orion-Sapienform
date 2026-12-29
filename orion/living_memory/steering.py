"""What must be on record before marks may change what Orion is given (design, "Before steering may be switched on").

Orion asked for this to be code and not only prose. RECALL_LIVED_MEMORY_MARKS_STEER=true is refused while a line is empty. A line
is filled in by its own reviewed change, with where the evidence is, as "docs/<file> (2027-01-09)" or "PR #<n> (2027-01-09)"; anything else counts as empty. The code
can not know that the reading was honest: the change that fills the line is where that is judged. The third condition, a
way to void one false mark, is built (``dig unmark``).
"""
from __future__ import annotations

import re

WHERE = re.compile(r"(docs/\S+|PR #\d+) \(\d{4}-\d{2}-\d{2}\)")  # what a filled line looks like; a test opens the docs path

EVIDENCE: dict[str, str] = {
    "hand_read_says_go": "",         # 20 replies read by someone who did not build the reader (hand_read.py), verdict go
    "eight_week_figures_pass": "",   # python -m orion.living_memory.report, after 8 weeks
}


def missing() -> list[str]:
    return [name for name, where in EVIDENCE.items() if not WHERE.fullmatch(where)]


__all__ = ["EVIDENCE", "missing"]
