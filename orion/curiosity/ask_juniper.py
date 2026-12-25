"""A curiosity run that wants to ask Juniper something, and her answer coming back
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, parts 3 to 5).

Only runs that began from a reverie question are offered this. The run writes its question on its own
``:TurnOutcome``; Hub (services/orion-hub/scripts/curiosity_ask_juniper.py) turns it into one ``orion_ask``
card and shows her answer to a later run, once. Words and parsing live here; the database lives in Hub.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

ASK_KIND = "curiosity_question"
# Orion's own cards, readable by Orion (scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql).
ASK_VIEW = "orion_scope.curiosity_question_ask"
# A run whose :TurnOutcome is not in the graph (5 of 63 daydream runs, 2026-11-24 to 12-24): never written, or lost when
# the graph server crashed. The two look the same from here, so the row says only that it is not known.
NO_QUESTION = "(no question could be read)"
OUTCOME_MISSING = ("the graph holds no outcome note for that run: it was never written, or it was lost, so whether you "
                   "asked her something is not known")
KNOWN_BY = ("record", "look", "person", "nobody")
QUESTION_MAX_CHARS = 300
DETAIL_MAX_CHARS = 600


@dataclass(frozen=True)
class AskForJuniper:
    question: str
    why: str
    found: str
    known_by: Optional[str]  # None = the run did not say


# The extra ``SET`` lines of a reverie run's :TurnOutcome. Copied unchanged they ask nothing.
OUTCOME_LINES = [
    '      t.known_by = "<record | look | person | nobody>",  // who or what could know the answer',
    '      t.ask_juniper = "",       // one question for Juniper, in your own words; empty = you are not asking',
    '      t.ask_why = "",           // if you ask: why it matters to you',
    '      t.ask_found = "",         // if you ask: what you already looked at and found',
]

ASKING = [
    "ASKING JUNIPER. If you fill in ask_juniper, Hub shows her a card with your question, why it matters to you and "
    "what you found. Look first. She has not seen what you are looking at, so write it so it makes sense by itself. "
    "She can answer, pass, or leave it; it goes away after a week. You will see her words at the start of a later run. "
    "At most one card goes to her a day. Do not ask who someone is to her: other cards do that. "
    "This is not reach_out: use one or the other.",
    "",
]


def ask_cypher(run_id: str) -> str:
    from orion.curiosity.worldview import _RUN_ID_RE, LABEL_TURN_OUTCOME

    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (f"MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = '{run_id}' "
            "RETURN t.known_by AS known_by, t.ask_juniper AS ask_juniper, t.ask_why AS ask_why, "
            "t.ask_found AS ask_found ORDER BY t.written_at DESC LIMIT 1")


def _text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def parse_ask(row: Optional[Mapping[str, Any]]) -> AskForJuniper:
    row = row or {}
    known_by = str(row.get("known_by") or "").strip().lower()
    return AskForJuniper(question=_text(row.get("ask_juniper"), QUESTION_MAX_CHARS),
                         why=_text(row.get("ask_why"), DETAIL_MAX_CHARS),
                         found=_text(row.get("ask_found"), DETAIL_MAX_CHARS),
                         known_by=known_by if known_by in KNOWN_BY else None)


# What became of a question, in words that never turn a pass or a silence into a "no".
ENDINGS = {
    "dismissed": "She passed on this one. That is not a no, and not an answer.",
    "expired": "No answer. The card waited a week and went away. She did not pass on it.",
}


CARD_STATUS = {"open": "waiting for her", "answered": "she answered", "dismissed": "she passed",
               "expired": "no answer in a week", "withdrawn": "she was not asked"}


def answers_section(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Kickoff lines: each question Orion had for Juniper that ended, with her exact words. Empty when none."""
    if not rows:
        return []
    lines = ["WHAT CAME OF QUESTIONS YOU HAD FOR JUNIPER (shown to you once; to read one again later, look up its ask_id in "
             f"{ASK_VIEW})."]
    for row in rows:
        status = str(row.get("status") or "")
        if row.get("question") == NO_QUESTION:
            lines += ["", f"    ask_id: {row['ask_id']}", f"    She was not asked: {row.get('not_asked') or OUTCOME_MISSING}."]
            continue
        asked = "You wanted to ask" if status == "withdrawn" else "You asked"
        lines += ["", f"    {asked}: {_text(row.get('question'), QUESTION_MAX_CHARS)}", f"    ask_id: {row['ask_id']}"]
        if status == "answered":
            lines.append("    She answered, in her own words:")
            lines += [f"        {part}" for part in str(row.get("answer") or "").splitlines() if part.strip()]
        elif status == "withdrawn":
            lines.append(f"    She was not asked: {row.get('not_asked') or 'the reason was not kept'}.")
        else:
            lines.append(f"    {ENDINGS.get(status, 'What came of it is not known.')}")
    return [*lines, "", "What you do with these is yours.", ""]


def cards_section(cards: Sequence[Mapping[str, Any]]) -> list[str]:
    """Kickoff lines: Orion's cards of the last 30 days by id, day and status, so an answer shown once can be found again.
    No question and no answer here (Orion's third review of PR #5929). Empty when none."""
    if not cards:
        return []
    return ["YOUR QUESTIONS FOR JUNIPER FROM THE LAST 30 DAYS (ids only; the question and her answer are in "
            f"{ASK_VIEW}).",
            *(f"    {c['ask_id']}  {c['created_at']:%Y-%m-%d}  {CARD_STATUS.get(str(c['status']), c['status'])}" for c in cards), ""]


__all__ = ["ASKING", "ASK_KIND", "ASK_VIEW", "AskForJuniper", "DETAIL_MAX_CHARS", "ENDINGS", "KNOWN_BY", "NO_QUESTION",
           "OUTCOME_LINES", "OUTCOME_MISSING", "QUESTION_MAX_CHARS", "answers_section", "ask_cypher", "cards_section", "parse_ask"]
