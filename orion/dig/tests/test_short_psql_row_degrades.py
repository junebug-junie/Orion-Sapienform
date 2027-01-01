"""A short psql row must read as an error line in the dig commands of ``orion/dig/__main__.py``,
never a bare traceback.

``psql_rows`` raises RuntimeError on a short row since PR #5956. ``main()`` catches only DigError, so a
command that let the RuntimeError through would print a traceback into Orion's turn (Orion's review
question 2 on that PR). Each command here gets a runner whose data row is short.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from orion.body_atlas.reminiscence import ReminiscenceError
from orion.dig import __main__ as dig
from orion.dig.tests.test_dig import world  # noqa: F401  (fixture)

DAY = date(2026, 12, 20)
SHORT = "short psql row"


class ShortRowPsql:
    role = "orion_readonly"

    def __init__(self, empty_first: int = 0) -> None:
        self.reads, self.empty_first = 0, empty_first  # the first reads answer with no rows

    def run(self, sql: str, flags: list[str]) -> tuple[str, int]:
        self.reads += 1
        return ("a,b\n" if self.reads <= self.empty_first else "a,b\n1\n"), 0


def _no_network(*_a, **_k):
    raise OSError("no network in this test")


# name -> (call(out, runner, tmp_path), does the command stop with a DigError?)
COMMANDS = {
    "body car": (lambda out, r, tmp: dig.cmd_body_car([], out, runner=r), True),
    "body places": (lambda out, r, tmp: dig.cmd_body_places([], out, runner=r), True),
    "mind now": (lambda out, r, tmp: dig.cmd_mind_now(out, runner=r, get=_no_network), True),
    "thread": (lambda out, r, tmp: dig.cmd_thread("t1", out, runner=r, get=_no_network), True),
    "watch": (lambda out, r, tmp: dig.cmd_watch(["status"], out, runner=r), True),
    "shown": (lambda out, r, tmp: dig.cmd_shown([], out, runner=r), False),
    "round": (lambda out, r, tmp: dig.cmd_round([], out, runner=r), True),
    "self-test": (lambda out, r, tmp: dig.cmd_self_test([], out, runner=r), True),
    "days": (lambda out, r, tmp: dig.cmd_days(DAY, DAY, out, runner=r, get_json=_no_network), True),
    "days memories": (lambda out, r, tmp: dig.cmd_days_memories(DAY, DAY, out, runner=r), True),
    "consult": (lambda out, r, tmp: dig.cmd_consult(None, out, runner=r), True),
    "play": (lambda out, r, tmp: dig.cmd_play(out, runner=r, get_json=_no_network), True),
    "gpt": (lambda out, r, tmp: dig.cmd_gpt([], out, runner=r), True),
    "attention": (lambda out, r, tmp: dig.cmd_attention(None, None, out, runner=r), True),
    "turn-steps": (lambda out, r, tmp: dig.cmd_turn_steps("s1", "1", out, runner=r), True),
    "day-letter": (lambda out, r, tmp: dig.cmd_day_letter(DAY, "1", runner=r), True),
    "feelings": (lambda out, r, tmp: dig.cmd_feelings(out, runner=r), True),
    "take-ons": (lambda out, r, tmp: dig.cmd_take_ons("1", out, runner=r, find=lambda *a, **k: []), True),
    # these keep printing and name the unread part in the text
    "organs": (lambda out, r, tmp: dig.cmd_organs(DAY, DAY, out, runner=r), False),
    "digs": (lambda out, r, tmp: dig.cmd_digs(DAY, out, runner=r, claude_home=tmp), False),
    "dream-day": (lambda out, r, tmp: dig.cmd_dream_day(DAY, out, runner=r, claude_home=tmp), False),
    "look-back": (lambda out, r, tmp: dig.cmd_look_back([], out, runner=r), False),
}


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_a_short_row_is_an_error_line_never_a_traceback(name, world, tmp_path):  # noqa: F811
    call, stops = COMMANDS[name]
    runner = ShortRowPsql()
    out = dig.Out("t")
    if stops:
        with pytest.raises(dig.DigError) as caught:
            call(out, runner, tmp_path)
        assert SHORT in str(caught.value)
    else:
        text = call(out, runner, tmp_path)
        assert SHORT in text and "UNREAD" in text
    assert runner.reads >= 1  # the command really reached Postgres


def test_days_keeps_printing_when_only_the_memories_read_is_short(world):  # noqa: F811
    """The week's three own reads succeed; the fourth (memories) is short and is said, not raised."""
    runner = ShortRowPsql(empty_first=3)
    text = dig.cmd_days(DAY, DAY, dig.Out("t"), runner=runner, get_json=_no_network)
    assert runner.reads == 4 and SHORT in text


def test_reminiscence_reads_raise_reminiscence_error_on_a_short_row():
    """The two reminiscence reads raise their own error type, never the raw RuntimeError."""
    with pytest.raises(ReminiscenceError, match=SHORT):
        dig._memory_fact("00000000-0000-0000-0000-000000000000", runner=ShortRowPsql())
    with pytest.raises(ReminiscenceError, match=SHORT):
        dig._lived_day("chat", "x", runner=ShortRowPsql())


def test_every_psql_rows_caller_in_dig_main_is_named_here():
    """A new top-level function in ``orion/dig/__main__.py`` that calls psql_rows by name fails here until
    it is listed, which is the prompt to add its case above. It does not see readers in other modules
    (``look.py`` wraps its own read) or new callers of ``_memory_rows``."""
    import ast

    tree = ast.parse(Path(dig.__file__).read_text(encoding="utf-8"))
    readers = set()
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and any(
                isinstance(n, ast.Call) and getattr(n.func, "id", "") == "psql_rows" for n in ast.walk(fn)):
            readers.add(fn.name)
    covered = {
        "cmd_body_car", "cmd_body_places", "_cmd_mind", "cmd_watch", "cmd_days", "_memory_rows", "cmd_consult", "cmd_gpt",
        "cmd_attention", "cmd_turn_steps", "cmd_day_letter", "cmd_take_ons", "cmd_organs", "_read_digs",
        "cmd_dream_day", "_lived_day", "cmd_play", "_look_back_covered", "cmd_shown",
        "cmd_self_test", "cmd_round", "_feelings_rows",
        "_look_back_told",      # its failed read is said as UNREAD: test_look_back_cmd.py
    }
    assert readers == covered, f"uncovered or stale: {sorted(readers ^ covered)}"
