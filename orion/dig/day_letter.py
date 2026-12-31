"""One written daily letter, in parts that each fit one dig (``dig day-letter <date> <part>``).

A letter runs to 20,000 characters and one dig prints at most 40 lines / 4,000 characters, so the letter is
split. Two readers use the same split: the dig prints a part, and Hub works out how long that part is, to check
that a turn really received it (orion/chores/letter_chore.py). The parts join back to the whole letter.

Pure except for the runner the caller passes in. Reads ``orion_day_letter`` with the role ``orion_readonly``.
"""
from __future__ import annotations

import base64
from datetime import date
from typing import Any, Mapping, Optional

from orion.pursuit.trail import MARKED_TRAIL

# Room for the header line inside the dig cap (orion/dig/__main__.py MAX_LINES / MAX_CHARS).
PART_CHARS = 3900
PART_LINES = 38
CARRIED_HEAD = "\n\n--- what this letter carries forward ---\n\n"

# base64: the csv reader of psql rows drops empty lines, and an empty line is part of the letter.
# chr(10), not a backslash: ReadOnlyPsql refuses every statement with one, and then no letter opened at all.
# The id of one marked pursuit in what the letter was written from, or NULL. Every reader that shows a letter's words selects it (mark_of_row).
MARKED_SQL = ("(SELECT min(i->>'pursuit_id') FROM jsonb_path_query(material, 'lax $.pursuits.items[*]') i "
              "WHERE i->>'marked' = 'true') AS marked")
SQL = """
SELECT letter_date::text AS letter_date,
  translate(encode(convert_to(coalesce(note_md, ''), 'UTF8'), 'base64'), chr(10), '') AS note_b64,
  translate(encode(convert_to(coalesce(carry_forward_md, ''), 'UTF8'), 'base64'), chr(10), '') AS carry_b64,
  """ + MARKED_SQL + """
FROM orion_day_letter WHERE letter_date = DATE '{day}'
"""


def build_sql(day: date) -> str:
    return SQL.format(day=day.isoformat())


def whole_letter(note_md: Optional[str], carry_forward_md: Optional[str]) -> str:
    note, carry = str(note_md or ""), str(carry_forward_md or "")
    return f"{note}{CARRIED_HEAD}{carry}" if carry.strip() else note


def letter_of_row(row: Mapping[str, Any]) -> str:
    return whole_letter(*(base64.b64decode(str(row.get(k) or "")).decode("utf-8") for k in ("note_b64", "carry_b64")))


def _cut(text: str) -> int:
    """Where the next part ends: at a line end when one is near, else at a space, else at the cap."""
    window = text[:PART_CHARS]
    lines = window.split("\n")
    if len(lines) > PART_LINES:
        window = "\n".join(lines[:PART_LINES]) + "\n"
    if len(window) == len(text):
        return len(text)
    for mark in ("\n", " "):
        at = window.rfind(mark)
        if at + 1 >= len(window) // 2:
            return at + 1
    return len(window)


def split_letter(text: str) -> list[str]:
    """The letter's parts, in order. ``"".join(split_letter(text)) == text``."""
    parts: list[str] = []
    while text:
        at = _cut(text)
        parts.append(text[:at])
        text = text[at:]
    return parts


def mark_of_row(row: Mapping[str, Any]) -> str:
    """The harness's outside-content mark when a marked pursuit was in what the letter was written from, else ""."""
    return MARKED_TRAIL.format(row["marked"]) if row.get("marked") else ""


def under_mark(text: str, mark: str) -> str:
    """The letter's words under its mark, for a reader that puts them in a prompt. First, so a cut copy still carries it."""
    return f"({mark}: some words of this letter may follow outside content.)\n{text}" if mark else text


def render_part(day: date, parts: list[str], number: int, mark: str = "") -> str:
    """One part under its header. ValueError when the letter has no such part. Hub counts the length without the mark, and asks for at least that."""
    if not parts:
        raise ValueError(f"the letter of {day} is empty")
    if not 1 <= number <= len(parts):
        raise ValueError(f"the letter of {day} has parts 1 to {len(parts)}, not {number}")
    return f"daily letter {day}, part {number} of {len(parts)}{f' ({mark})' if mark else ''}\n{parts[number - 1]}"


def received_chars(text: str) -> int:
    """The length of an output as a turn receives it. The tool drops blank space at both ends, so neither side
    of the comparison counts it."""
    return len(text.strip())


def part_lengths(day: date, text: str) -> list[int]:
    """How much output each part gives, part 1 first."""
    parts = split_letter(text)
    return [received_chars(render_part(day, parts, k)) for k in range(1, len(parts) + 1)]


__all__ = ["PART_CHARS", "PART_LINES", "MARKED_SQL", "build_sql", "letter_of_row", "mark_of_row", "part_lengths", "received_chars",
           "render_part", "split_letter", "under_mark", "whole_letter"]
