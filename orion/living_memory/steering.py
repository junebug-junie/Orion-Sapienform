"""What must be on record before marks may change what Orion is given (design, "Before steering may be switched on").

Orion asked for this to be code and not only prose. RECALL_LIVED_MEMORY_MARKS_STEER=true is refused while a line is empty. A line
is filled in by its own reviewed change, with where the evidence is: a file or a pull request, and the date. The third condition, a
way to void one false mark, is built (``dig unmark``).
"""
from __future__ import annotations

EVIDENCE: dict[str, str] = {
    "hand_read_says_go": "",         # 20 replies read by someone who did not build the reader (hand_read.py), verdict go
    "eight_week_figures_pass": "",   # python -m orion.living_memory.report, after 8 weeks
}


def missing() -> list[str]:
    return [name for name, where in EVIDENCE.items() if not where.strip()]


__all__ = ["EVIDENCE", "missing"]
