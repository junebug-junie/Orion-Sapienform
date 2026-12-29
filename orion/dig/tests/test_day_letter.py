"""``dig day-letter <date> <part>``: the parts fit one dig each and join back to the whole letter."""
from __future__ import annotations

import base64
import csv
import io
from datetime import date

import pytest

from orion.dig import __main__ as dig
from orion.dig import day_letter

DAY = date(2026, 12, 19)


def letter(chars: int = 21_097) -> str:
    """Long paragraphs, empty lines and one paragraph longer than a part, like a real letter (invented words)."""
    out, n = [], 0
    while sum(map(len, out)) < chars:
        n += 1
        out.append(f"## Part {n}\n\n" + "The gate read the wrong folder and passed. " * (120 if n == 3 else 9) + "\n\n")
    return "".join(out)[:chars]


class Psql:
    """Answers like psql --csv, which is why the letter travels as base64 (empty lines are dropped on the way)."""

    def __init__(self, note=None, carry="", marked=""):
        self.note, self.carry, self.marked, self.sql = note, carry, marked, ""

    def run(self, sql, flags):
        self.sql = sql
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["letter_date", "note_b64", "carry_b64", "marked"])
        if self.note is not None:
            w.writerow([DAY.isoformat(), *(base64.b64encode(t.encode()).decode() for t in (self.note, self.carry)), self.marked])
        return buf.getvalue(), 0


def body(text: str) -> str:
    return text.split("\n", 1)[1]


def test_the_parts_join_back_to_the_whole_letter_and_each_fits_one_dig():
    note, carry = letter(), "- one thread\n\n- another"
    assert len(note) == 21_097
    runner = Psql(note, carry)
    first = dig.cmd_day_letter(DAY, "1", runner=runner)
    n = int(first.splitlines()[0].rsplit(" ", 1)[1])
    assert n >= 6 and first.startswith(f"daily letter 2026-12-19, part 1 of {n}\n")
    printed = [dig.cmd_day_letter(DAY, str(k), runner=runner) for k in range(1, n + 1)]
    assert "".join(map(body, printed)) == day_letter.whole_letter(note, carry)
    for text in printed:
        assert dig.capped(text.split("\n"), tail=None) == text  # inside the cap: nothing is cut
        assert len(text) <= dig.MAX_CHARS and len(text.split("\n")) <= dig.MAX_LINES


def test_a_letter_written_from_a_marked_pursuit_marks_every_turn_that_opens_a_part():
    from orion.harness.working_notes import outside_content_reasons

    note, pid = letter(9_000), "pursuit_aaaaaaaaaaaa"
    for k, need in enumerate(day_letter.part_lengths(DAY, note), start=1):
        said = dig.cmd_day_letter(DAY, str(k), runner=Psql(note, marked=pid))
        assert dig.capped(said.split("\n"), tail=None) == said and day_letter.received_chars(said) >= need
        result = {"message": {"content": [{"type": "tool_result", "tool_use_id": "u", "content": said}]}}
        assert outside_content_reasons([result]) == [f"trail:{pid}"]


def test_a_letter_of_many_short_lines_is_split_by_lines():
    text = "\n".join(f"line {i}" for i in range(200))
    parts = day_letter.split_letter(text)
    assert "".join(parts) == text and len(parts) >= 5
    assert all(len(day_letter.render_part(DAY, parts, k).split("\n")) <= dig.MAX_LINES for k in range(1, len(parts) + 1))


def test_one_paragraph_with_no_break_still_joins_back():
    text = "x" * 9000
    assert "".join(day_letter.split_letter(text)) == text


@pytest.mark.parametrize("args", [["2026-12-19", "9"], ["2026-12-19", "0"], ["2026-12-19", "one"], ["2026-12-32", "1"],
                                  ["2026-12-19"]])
def test_a_wrong_part_or_date_exits_non_zero_and_prints_no_letter(args, monkeypatch, capsys):
    monkeypatch.setattr("orion.evals.model_replay.sandbox.ReadOnlyPsql", lambda **_kw: Psql("A short letter."))
    assert dig.main(["day-letter", *args]) != 0
    assert "A short letter" not in capsys.readouterr().out


def test_a_day_with_no_letter_exits_non_zero(monkeypatch, capsys):
    monkeypatch.setattr("orion.evals.model_replay.sandbox.ReadOnlyPsql", lambda **_kw: Psql(None))
    assert dig.main(["day-letter", "2026-12-19", "1"]) == 1
    assert "no letter was written" in capsys.readouterr().err


def test_the_command_prints_the_part_and_the_length_hub_expects(monkeypatch, capsys):
    note = letter(9_000)
    monkeypatch.setattr("orion.evals.model_replay.sandbox.ReadOnlyPsql", lambda **_kw: Psql(note))
    lengths = day_letter.part_lengths(DAY, note)
    for k, need in enumerate(lengths, start=1):
        assert dig.main(["day-letter", "2026-12-19", str(k)]) == 0
        assert day_letter.received_chars(capsys.readouterr().out) == need


def test_the_read_only_door_accepts_the_statement():
    """ReadOnlyPsql refuses any backslash. The fake above never asked it, so no letter opened live (found 2026-12-23)."""
    from orion.evals.model_replay.sandbox import psql_meta_refusal

    assert psql_meta_refusal(day_letter.build_sql(DAY)) is None
