"""A curiosity run that wants to ask Juniper something, and her answer coming back
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, parts 3 to 5).

Only runs that began from a reverie question are offered this. The run writes its question on its own
``:TurnOutcome``; Hub (services/orion-hub/scripts/curiosity_ask_juniper.py) turns it into one ``orion_ask``
card and shows her answer to a later run, once. Words and parsing live here; the database lives in Hub.

Since 2026-12-29 (docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md) the run may also write down
what it thinks she will say. A model that sees only the card guesses too (``stranger_prompt``). A later run is shown
both what she said and how the guess did, and may write one line on what it took from that.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

ASK_KIND = "curiosity_question"
# Orion's own cards, readable by Orion (scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql).
ASK_VIEW = "orion_scope.curiosity_question_ask"
# Orion's guesses. sealed = true: she has not answered and tapped yet, so she must not hear the guess
# (scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql).
GUESS_VIEW = "orion_scope.juniper_guess"
# A run whose :TurnOutcome is not in the graph (5 of 63 daydream runs, 2026-11-24 to 12-24): never written, or lost when
# the graph server crashed. The two look the same from here, so the row says only that it is not known.
NO_QUESTION = "(no question could be read)"
OUTCOME_MISSING = ("the graph holds no outcome note for that run: it was never written, or it was lost, so whether you "
                   "asked her something is not known")
KNOWN_BY = ("record", "look", "person", "nobody")
QUESTION_MAX_CHARS = 300
DETAIL_MAX_CHARS = 600
GUESS_MAX_WORDS = 25
GUESS_MAX_CHARS = 240
TOOK_MAX_CHARS = 300
_GUESS_START = re.compile(r"you['’]ll say\b", re.IGNORECASE)
_ASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}")


@dataclass(frozen=True)
class AskForJuniper:
    question: str
    why: str
    found: str
    known_by: Optional[str]  # None = the run did not say
    guess: str = ""  # what the run thinks she will say; "" = none, or not in the agreed form
    because: str = ""
    rests_on: str = ""
    written_ms: Optional[int] = None    # when the run wrote it down, by its own note: which model that was hangs on it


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

GUESS_LINES = [
    '      t.ask_guess = "",         // if you ask: what you think she will say; empty = no guess',
    '      t.ask_guess_because = "", // if you guess: why you think so',
    '      t.ask_guess_rests_on = "",// if you guess: the id of the belief or memory it rests on, if there is one',
]

GUESSING = [
    f"GUESSING HER ANSWER. If you ask, you may write down what you think she will say. ask_guess is one sentence of at most "
    f"{GUESS_MAX_WORDS} words that starts with \"You'll say\". Any other form is not kept. She is told there is a guess and "
    "does not see it until she has answered. Then she sees it beside a guess made without your memories, no "
    "names on either, and taps the closer one. Being wrong is useful too: you will be shown how it went. Do not guess about "
    "her health or about people close to her; leave ask_guess empty then. No guess is fine, and the card goes out all the "
    "same. Until she has answered and tapped, keep the guess in those three fields only: not in hop notes, not in your findings, "
    f"not in your closing text. Hub shows her those. {GUESS_VIEW} marks a guess she could still be swayed by as sealed = true; "
    "do not tell her one of those in chat either.",
    "",
]

TOOK_LINES = [
    '      t.ask_took = "",          // one line on one answer of hers shown above: what surprised you, or what you think now',
    '      t.ask_took_id = "",       // the ask_id of that answer',
]

TAKING = [
    "WHAT YOU TOOK FROM HER ANSWER. This run was shown an answer of hers. If it surprised you or changed what you think, you "
    "may write one line in ask_took and that answer's ask_id in ask_took_id. She sees it on the page of past questions. It is "
    "kept as your view, never as her words. If it moves a belief you hold, test that belief in the usual way. "
    "Writing nothing is fine.",
    "",
]


def ask_cypher(run_id: str) -> str:
    from orion.curiosity.worldview import _RUN_ID_RE, LABEL_TURN_OUTCOME

    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (f"MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = '{run_id}' "
            "RETURN t.known_by AS known_by, t.ask_juniper AS ask_juniper, t.ask_why AS ask_why, "
            "t.ask_found AS ask_found, t.ask_guess AS ask_guess, t.ask_guess_because AS ask_guess_because, "
            "t.ask_guess_rests_on AS ask_guess_rests_on, t.written_at AS written_at ORDER BY t.written_at DESC LIMIT 1")


def took_cypher(run_id: str) -> str:
    from orion.curiosity.worldview import _RUN_ID_RE, LABEL_TURN_OUTCOME

    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (f"MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = '{run_id}' "
            "RETURN t.ask_took AS ask_took, t.ask_took_id AS ask_took_id ORDER BY t.written_at DESC LIMIT 1")


def _text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def parse_ask(row: Optional[Mapping[str, Any]]) -> AskForJuniper:
    row = row or {}
    known_by = str(row.get("known_by") or "").strip().lower()
    return AskForJuniper(question=_text(row.get("ask_juniper"), QUESTION_MAX_CHARS),
                         why=_text(row.get("ask_why"), DETAIL_MAX_CHARS),
                         found=_text(row.get("ask_found"), DETAIL_MAX_CHARS),
                         known_by=known_by if known_by in KNOWN_BY else None,
                         guess=clean_guess(row.get("ask_guess")),
                         because=_text(row.get("ask_guess_because"), DETAIL_MAX_CHARS),
                         rests_on=_text(row.get("ask_guess_rests_on"), TOOK_MAX_CHARS), written_ms=_written_ms(row.get("written_at")))


def _written_ms(value: Any) -> Optional[int]:
    from orion.curiosity.worldview import _stamp_ms

    ms = _stamp_ms(value)
    return ms if ms is not None and 0 < ms < 4_000_000_000_000 else None    # Orion writes it by hand: a wrong one is no time at all


def clean_guess(value: Any) -> str:
    """The guess when it has the agreed form, else "". One rule for both guesses: a longer one, or one that starts another
    way, would give away who wrote it. Never cut to fit: half a guess is not what was meant."""
    text = " ".join(str(value or "").split())
    if len(text) > 1 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1].strip()
    fits = _GUESS_START.match(text) and len(text.split()) <= GUESS_MAX_WORDS and len(text) <= GUESS_MAX_CHARS
    return text if fits and len(text.split()) > 2 else ""


def stranger_prompt(question: str, why: str = "", found: str = "") -> str:
    """All the stranger is told: the card's own words and the form of the answer. No name, no Orion, no memory."""
    card = [f"Question: {question}"]
    if why:
        card.append(f"Why it is asked: {why}")
    if found:
        card.append(f"What was already found: {found}")
    return "\n".join([
        "Someone is about to answer the card below. Guess what they will say.", "", *card, "",
        f"Write one sentence of at most {GUESS_MAX_WORDS} words that starts with \"You'll say\". Write nothing else.",
    ])


def parse_took(row: Optional[Mapping[str, Any]]) -> Optional[tuple[str, str]]:
    """(ask_id, the line), or None when the run wrote none or did not say which answer it is about."""
    row = row or {}
    ask_id, line = str(row.get("ask_took_id") or "").strip(), _text(row.get("ask_took"), TOOK_MAX_CHARS)
    return (ask_id, line) if line and _ASK_ID.fullmatch(ask_id) else None


# What became of a question, in words that never turn a pass or a silence into a "no".
ENDINGS = {
    "dismissed": "She passed on this one. That is not a no, and not an answer.",
    "expired": "No answer. The card waited a week and went away. She did not pass on it.",
}


CARD_STATUS = {"open": "waiting for her", "answered": "she answered", "dismissed": "she passed",
               "expired": "no answer in a week", "withdrawn": "she was not asked",
               "taken_back": "she answered and then took it back; the words are gone"}

# What she tapped, once both guesses were open.
PICKS = {
    "orion": "She tapped your guess as the closer one.",
    "stranger": "She tapped the other guess as closer (made without your memories).",
    "both": "She said both guesses were close.",
    "neither": "She said neither guess was close.",
    "skip": "She did not say which guess was closer.",
}


def _how_the_guess_did(row: Mapping[str, Any]) -> list[str]:
    lines = []
    if row.get("guess_waits"):   # this prompt is stored, and Hub shows it: the guess is not in it before her tap
        lines.append("    You guessed what she would say. She has not said yet which guess was closer, so yours is left out here: "
                     "she can read this prompt. Once she has, a later run is shown your guess and how it did.")
    if row.get("guess"):
        lines.append(f"    Before you asked, you guessed: {row['guess']}")
        if row.get("because"):
            lines.append(f"    Your reason: {row['because']}")
        if row.get("rests_on"):
            lines.append(f"    It rested on: {row['rests_on']}")
        if row.get("pick"):
            lines.append(f"    {PICKS.get(str(row['pick']), PICKS['skip'])}")
        else:   # a pair she has not tapped comes as guess_waits
            lines.append("    There was no second guess to set it against.")
    if row.get("took"):
        lines.append(f"    What you took from it: {row['took']}")
    if row.get("correction"):
        lines.append("    She corrected you, in her own words:")
        lines += [f"        {part}" for part in str(row["correction"]).splitlines() if part.strip()]
    return lines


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
            lines += _how_the_guess_did(row)
            if row.get("news"):
                lines.append("    You were shown this answer before; her tap or her correction is new.")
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
           "OUTCOME_LINES", "OUTCOME_MISSING", "QUESTION_MAX_CHARS", "GUESSING", "GUESS_LINES", "GUESS_MAX_WORDS", "PICKS",
           "TAKING", "TOOK_LINES", "TOOK_MAX_CHARS", "answers_section", "ask_cypher", "cards_section", "clean_guess", "parse_ask",
           "parse_took", "stranger_prompt", "took_cypher"]
