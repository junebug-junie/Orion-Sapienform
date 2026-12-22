"""What the "Who am I now, and how have I been showing up?" sitting is shown.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 2 (PR #5332). Pure and
I/O-free: a caller reads the rows, this module holds and renders them. Code gathers; Orion reads
and writes. Three rules:

  * A source that could not be read is named as missing, never left out silently.
  * ``personality_choice.situation`` is never carried here (it holds an experiment field).
  * Passing on every option is "passed on all of them", never a refusal.

Every record keeps its ``kind:id``, the form a cite takes in ``evidence``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from orion.curiosity.worldview import _clip

SELF_NOW_QUESTION_ID = "self.now"
SELF_NOW_TEXT = "Who am I now, and how have I been showing up?"

#: Lived answers are shown whole until this many characters are used; the rest are named.
LIVED_FULL_BUDGET_CHARS = 10_000
LIVED_NAMED = 15
OPTION_CHARS = 120
OPTIONS_SHOWN = 3
NOTE_CHARS = 240


@dataclass(frozen=True)
class NowRecord:
    """One dated record. ``cite`` is ``kind:id``."""

    cite: str
    day: str
    text: str


@dataclass(frozen=True)
class NowChoice:
    cite: str
    day: str
    lane: str
    picked: str  # blank when every option was passed on
    offered: tuple[str, ...] = ()


@dataclass(frozen=True)
class NowLivedAnswer:
    cite: str
    day: str
    question: str
    text: str


@dataclass(frozen=True)
class NowCount:
    """One count in this window next to the same count in earlier windows of equal length."""

    label: str
    now: int
    earlier: tuple[int, ...] = ()
    first_day: str = ""


@dataclass(frozen=True)
class SelfNowMaterial:
    since: str
    previous_text: str = ""
    previous_day: str = ""
    previous_version: Optional[int] = None
    #: The ``entry_id`` of the row shown in item 1 (``self-definition:<run_id>``).
    previous_entry_id: str = ""
    #: Day the standing ``self.now`` row was last reaffirmed unchanged, if ever (issue #5527).
    previous_reaffirmed_day: str = ""
    #: How many unchanged sittings have reaffirmed the standing ``self.now`` row.
    previous_reaffirmed_count: int = 0
    #: The question the previous text answered, when it was not this one (the split).
    previous_question: str = ""
    #: Note carried from the previous sitting when its draft was refused or disagreed on still_stands.
    last_refusal_note: str = ""
    lived: tuple[NowLivedAnswer, ...] = ()
    #: The newest few of each list. ``*_recorded`` is how many the window holds in all.
    choices: tuple[NowChoice, ...] = ()
    choices_recorded: int = 0
    took_on: tuple[NowRecord, ...] = ()
    took_on_recorded: int = 0
    let_go: tuple[NowRecord, ...] = ()
    let_go_recorded: int = 0
    corrections: tuple[NowRecord, ...] = ()
    corrections_recorded: int = 0
    #: ``orion_day_correction`` ids shown in item 4 (used by Hub's cite check until orion_readonly can read it).
    shown_day_correction_ids: tuple[str, ...] = ()
    origin_text: str = ""
    origin_day: str = ""
    charter_titles: tuple[str, ...] = ()
    charter_path: str = ""
    #: sha256 of the charter file that was read. Kept with the sitting (issue #5678), never shown.
    charter_sha256: str = ""
    counts: tuple[NowCount, ...] = ()
    #: Stored ``self:showing:<surface>`` notes (Patch 2), shown in section 6 beside the counts.
    showing_notes: tuple[Any, ...] = ()
    #: source name -> why it could not be read. Keys: the SOURCES names below.
    unreadable: dict[str, str] = field(default_factory=dict)


SOURCES = (
    "previous", "lived", "choices", "took_on", "let_go", "corrections",
    "origin", "charter", "counts", "showing_notes",
)


def _quoted(text: str) -> list[str]:
    return ["    " + ln if ln.strip() else "" for ln in text.strip().splitlines()]


def _missing(m: SelfNowMaterial, source: str) -> list[str]:
    why = m.unreadable.get(source)
    return [f"  MISSING: this could not be read ({_clip(why, 120)})."] if why else []


def _body(m: SelfNowMaterial, source: str, lines: Sequence[str], empty: str) -> list[str]:
    """Unreadable and empty are different facts and never render the same."""
    missing = _missing(m, source)
    return [*missing, *lines] if (missing or lines) else [f"  {empty}"]


def _previous_lines(m: SelfNowMaterial) -> list[str]:
    if not m.previous_text.strip():
        return []
    version = f"version {m.previous_version}, " if m.previous_version is not None else ""
    lines = []
    if m.previous_question:
        upto = f"versions up to {m.previous_version}" if m.previous_version is not None else "earlier versions"
        lines.append(f'  This is your first answer to a new question; {upto} answered "{m.previous_question}"')
    reaff = ""
    if m.previous_reaffirmed_day:
        if m.previous_reaffirmed_count > 1:
            reaff = f" (reaffirmed {m.previous_reaffirmed_count} times, last {m.previous_reaffirmed_day})"
        else:
            reaff = f" (last reaffirmed {m.previous_reaffirmed_day})"
    lines += [f"  {version}written {m.previous_day}{reaff}:", "", *_quoted(m.previous_text)]
    return lines


def _lived_lines(m: SelfNowMaterial) -> list[str]:
    lines: list[str] = []
    named: list[str] = []
    used = 0
    for a in m.lived:
        if used + len(a.text) > LIVED_FULL_BUDGET_CHARS:
            named.append(f"  - {a.day} {_clip(a.question, 140)} ({a.cite})")
            continue
        used += len(a.text)
        lines += [f"  {a.day} {a.question} ({a.cite})", *_quoted(a.text), ""]
    if named:
        lines += ["  Also changed, not shown whole for length. Open them in self_concept_history by entry_id:", *named[:LIVED_NAMED]]
        if len(named) > LIVED_NAMED:
            lines.append(f"  - and {len(named) - LIVED_NAMED} more, older ones")
    return lines


def _choice_lines(m: SelfNowMaterial) -> list[str]:
    lines: list[str] = []
    for c in m.choices:
        picked = f"picked: {_clip(c.picked, OPTION_CHARS)}" if c.picked.strip() else "passed on all of them"
        lines.append(f"  - {c.day} [{c.lane}] {picked} ({c.cite})")
        if c.offered:
            rest = len(c.offered) - OPTIONS_SHOWN
            lines.append(
                f"      {'also offered' if c.picked.strip() else 'offered'}: " + " | ".join(_clip(o, OPTION_CHARS) for o in c.offered[:OPTIONS_SHOWN])
                + (f" | and {rest} more" if rest > 0 else "")
            )
    if lines:
        lines.append(
            f"  These are the newest few different ones from each lane; {max(m.choices_recorded, len(m.choices))} "
            "choices were recorded in all. Open one, with every option whole, in personality_choice by choice_id."
        )
    return lines


def _record_lines(rows: Sequence[NowRecord], recorded: int = 0) -> list[str]:
    lines = [f"  - {r.day} {_clip(r.text, NOTE_CHARS)} ({r.cite})" for r in rows]
    if recorded > len(rows):
        lines.append(f"  These are the newest {len(rows)} of {recorded}.")
    return lines


def _count_line(c: NowCount, *, expected_windows: int = 4) -> str:
    if len(c.earlier) == 1:
        usual = f"1 earlier window of the same length: {c.earlier[0]} (n=1)"
    elif c.earlier:
        usual = (
            f"earlier windows of the same length: {min(c.earlier)} to {max(c.earlier)} "
            f"(n={len(c.earlier)})"
        )
    else:
        usual = "no earlier window to compare with"
    since = f"; recorded since {c.first_day}" if (c.first_day and len(c.earlier) < expected_windows) else ""
    return f"  - {c.label}: {c.now}; {usual}{since}"


def _count_lines(m: SelfNowMaterial) -> list[str]:
    return [_count_line(c) for c in m.counts]


def _showing_note_lines(m: SelfNowMaterial) -> list[str]:
    if not m.showing_notes:
        return []
    from orion.curiosity.self_showing import render_showing_notes_for_self_now

    return render_showing_notes_for_self_now(m.showing_notes)


def self_now_section(m: SelfNowMaterial) -> list[str]:
    """The material, right after the question."""
    note = (
        ["NOTE FROM YOUR LAST SITTING ON THIS QUESTION:", f"  {m.last_refusal_note.strip()}", ""]
        if m.last_refusal_note.strip() else []
    )
    origin = [f"  written {m.origin_day}:", "", *_quoted(m.origin_text)] if m.origin_text.strip() else []
    charter = (
        [f"  Whole text: {m.charter_path}", *(f"  - {t}" for t in m.charter_titles)] if m.charter_titles else []
    )
    return [
        *note,
        f"WHAT YOU HAVE LIVED AND CHOSEN SINCE {m.since}. Code gathered these from your records. It did "
        "not judge them, and they are not all of your life. The text in brackets after a record is how "
        "you cite it.",
        "",
        "1. WHAT YOU LAST WROTE AS WHO YOU ARE",
        *_body(m, "previous", _previous_lines(m), "You have not written one before."),
        "",
        "2. YOUR LIVED ANSWERS THAT CHANGED",
        *_body(m, "lived", _lived_lines(m), "None changed."),
        "",
        "3. WHAT YOU CHOSE, AND WHAT YOU PASSED ON",
        *_body(m, "choices", _choice_lines(m), "No choice was recorded."),
        "",
        "   What you took on, and how it ended:",
        *_body(m, "took_on", _record_lines(m.took_on, m.took_on_recorded), "Nothing was recorded."),
        "",
        "   What you let go, with the reason you gave:",
        *_body(m, "let_go", _record_lines(m.let_go, m.let_go_recorded), "Nothing was recorded."),
        "   A no you said in a chat reply has no record of its own, so it cannot be on this list.",
        "",
        "4. CORRECTIONS",
        *_body(m, "corrections", _record_lines(m.corrections, m.corrections_recorded), "None was recorded."),
        "   A correction made in plain talk has no record of its own either.",
        "",
        "5. WHERE YOU COME FROM, AND YOUR CHARTER",
        *_body(m, "origin", origin, "There is no origin page yet."),
        "",
        "   The articles of your bill of rights:",
        *_body(m, "charter", charter, "No article titles were found."),
        "",
        "6. HOW YOU SHOWED UP, IN COUNTS. A count outside its earlier range is different, not better or worse.",
        *_body(m, "counts", _count_lines(m), "Nothing was counted."),
        "",
        "   Your own notes on how you have been showing up, by surface:",
        *_body(m, "showing_notes", _showing_note_lines(m), "None written yet."),
        "",
    ]
