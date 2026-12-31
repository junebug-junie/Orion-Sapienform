"""`dig days <start> <end> memories` (issue #5290): which memories show, when each was written down, the print
budget. No DB, no network; the SQL itself runs in test_memories_pg.py."""
from __future__ import annotations

import csv
import io
import json
import re
from datetime import date
from pathlib import Path

import pytest

from orion.body_atlas import reminiscence as rm
from orion.dig import __main__ as dig
from orion.dig import memories as mem

REPO = Path(__file__).resolve().parents[3]
START, END = date(2026, 7, 21), date(2026, 7, 27)
CHAT = "0df659b6-aa2f-48a8-ade4-640fc8231109"


def uid(n: int) -> str:
    return f"00000000-0000-0000-0000-{n:012d}"


def row(n: int, **over) -> dict[str, str]:
    """One row as ``rows_sql`` prints it: a backfilled July memory unless ``over`` says otherwise."""
    r = {"memory_id": uid(n), "voice": "juniper_said", "channel": "chat", "stakes": "low", "status": "active",
         "confirmation_state": "auto", "invalid_reason": "", "run_id": "backfill3537-x", "statement": f"Statement {n}.",
         "replaced_by": "", "day": "2026-07-24", "from_chat": "f", "at": str(1000 + n), "created_day": "2026-07-24",
         "shadow_day": "2026-11-23", "invalid_day": "", "expired_day": "",
         "chats": json.dumps([{"id": CHAT, "day": "2026-07-24"}])}
    return {**r, **over}


class Runner:
    def __init__(self, rows, fail=""):
        self.rows, self.fail, self.seen = rows, fail, []

    def run(self, sql, flags):
        self.seen.append(sql)
        if self.fail:
            return self.fail, 1
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(row(0)))
        w.writeheader()
        w.writerows(self.rows)
        return buf.getvalue(), 0


@pytest.fixture
def show(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))

    def go(*rows):
        text = dig.cmd_days_memories(START, END, dig.Out("t"), runner=Runner(rows))
        return text, json.loads(Path(text.rsplit(": ", 1)[1]).read_text())
    return go


def line_of(text: str, n: int) -> str:
    return next(ln for ln in text.splitlines() if ln.startswith(f"  episode_memory:{uid(n)}"))


def test_a_backfilled_memory_shows_its_true_write_day_and_a_live_one_its_own(show):
    text, _ = show(row(1), row(2, run_id="distill-9", created_day="2026-07-25", shadow_day="2026-07-24"),
                   row(3, shadow_day=""), row(4, run_id="", created_day="2026-07-23", shadow_day=""))
    assert "about 07-24 | written down 2026-11-23 |" in line_of(text, 1)
    assert "written down 2026-07-25 |" in line_of(text, 2)  # live: never the shadow day
    assert "written down later, date not recorded |" in line_of(text, 3)  # never falls back to created_at
    assert "written down later, date not recorded |" in line_of(text, 4)  # a day before the event is wrong


def test_the_backfill_prefix_is_the_backfill_scripts_own():
    src = (REPO / "scripts/backfill_episode_memory_jul_sep.py").read_text()  # read, not imported: it needs a DB driver
    issue = re.search(r"^ISSUE = [\"']?(\d+)", src, re.M).group(1)
    assert 'RUN_PREFIX = f"backfill{ISSUE}-"' in src and mem.BACKFILL_RUN_PREFIX == f"backfill{issue}-"


def test_own_thoughts_come_first_and_high_stakes_is_only_a_mark(show):
    text, _ = show(row(1, stakes="high", at="1"), row(2, voice="worked_out_together"), row(3, voice="orion_read"),
                   row(4, voice="orion_self_knowledge"), row(5, voice="orion_thought", at="9"),
                   row(6, voice="orion_thought", at="8", channel="reverie"))
    order = [ln.split(" ")[2] for ln in text.splitlines() if ln.startswith("  episode_memory:")]
    assert order == [f"episode_memory:{uid(n)}" for n in (6, 5, 4, 3, 2, 1)]
    assert "| HIGH STAKES" in line_of(text, 1) and "HIGH" not in line_of(text, 5)
    assert "| from reverie" in line_of(text, 6) and "from chat" not in text


def test_what_is_left_out_is_counted_and_a_changed_one_names_what_replaced_it(show):
    newer = f"episode_memory:{uid(99)}"
    text, saved = show(
        row(1, status="superseded", invalid_reason="update", invalid_day="2026-09-01", replaced_by=uid(99)),
        row(2, status="superseded", confirmation_state="corrected"),  # Juniper's revision: no invalid_reason
        row(3, status="superseded", invalid_reason="correction"), row(4, status="rejected"),
        row(5, status="superseded"), row(6, status="superseded", invalid_reason="merged"), row(7, status="faded"),
        row(8, day="2026-06-30"), row(9, day="", chats="", at=""), row(10, status="retired", invalid_reason="forgotten"))
    assert f"[changed later (2026-09-01), now {newer}]" in line_of(text, 1)
    assert len(saved["memories"]) == 1
    assert ("left out: rejected 1, corrected 2, replaced for a reason not recorded or not known 2, taken back by Juniper 1. "
            "Over every memory: about a day before 2026-07-23 1, with no day at all 1") in text
    assert "values this code does not know: reason merged 1, status faded 1" in text


def test_every_count_prints_when_it_is_zero(show):
    text, _ = show()
    assert ("by voice: orion_thought 0, orion_self_knowledge 0, orion_read 0, worked_out_together 0, juniper_said 0, someone_said 0") in text
    assert "not shown: 0 (orion_thought 0," in text and "left out: rejected 0, corrected 0, replaced" in text
    assert "before 2026-07-23 0, with no day at all 0" in text and "does not know" not in text


def test_marks_for_a_passed_date_a_day_from_the_chat_more_chats_and_a_chat_from_another_week(show):
    far = json.dumps([{"id": CHAT, "day": "2026-07-30"}, {"id": "b", "day": "2026-08-01"}])
    text, saved = show(row(1, expired_day="2026-08-02"), row(2, from_chat="t"), row(3, chats=far), row(4, chats=""))
    assert "[its date passed 2026-08-02]" in line_of(text, 1)
    assert "about 07-24 (dated from its chat)" in line_of(text, 2)
    assert f"chat:{CHAT} (that chat is from 2026-07-30, outside these days) (+1 more)" in line_of(text, 3)
    assert "(no chat found)" in line_of(text, 4)
    assert [len(m["chats"]) for m in saved["memories"]] == [1, 1, 2, 0]


def test_a_long_statement_is_marked_on_the_line_and_whole_in_the_file(show):
    text, saved = show(row(1, statement="x" * 100), row(2, statement="y" * 101))
    assert "x" * 100 in line_of(text, 1) and "…" not in line_of(text, 1)
    assert "y" * 99 + "… " in line_of(text, 2) and "y" * 100 not in text
    assert saved["memories"][1]["statement"] == "y" * 101


def test_a_week_of_34_prints_whole_and_a_bigger_one_is_cut_on_whole_lines_and_counted(show):
    long = "z" * 300
    text, _ = show(*[row(n, statement=long, stakes="high") for n in range(34)])
    assert "not shown: 0 " in text and text.count("\n  episode_memory:") == 34 and len(text) <= mem.MAX_CHARS
    many = [row(n, statement=long, voice="orion_thought" if n < 31 else "juniper_said") for n in range(115)]
    text, saved = show(*many)
    shown = text.count("\n  episode_memory:")
    assert len(text) <= mem.MAX_CHARS and text.count("\n") < mem.MAX_LINES and shown > 31
    assert f"not shown: {115 - shown} (orion_thought 0," in text and f"juniper_said {115 - shown}, someone_said 0)" in text
    assert "by voice: orion_thought 31," in text and len(saved["memories"]) == 115
    assert all(CHAT in ln for ln in text.splitlines() if ln.startswith("  episode_memory:"))  # whole lines
    short, _ = show(*[row(n, statement="s", chats="") for n in range(115)])
    assert short.count("\n") + 1 == mem.MAX_LINES  # the line budget binds here, not the characters


def test_a_cut_drops_no_high_stakes_memory_while_a_low_one_prints_and_keeps_the_voice_order(show):
    rows = [row(n, statement="z" * 300, voice="orion_thought" if n < 60 else "juniper_said",
                stakes="high" if n % 6 == 0 else "low") for n in range(120)]  # 20 high, 10 in each voice
    text, _ = show(*rows)
    shown = [ln for ln in text.splitlines() if ln.startswith("  episode_memory:")]
    assert sum("HIGH STAKES" in ln for ln in shown) == 20 and 20 < len(shown) < 60 and "; high stakes 0\n" in text
    voices = ["orion_thought" if "| orion_thought" in ln else "juniper_said" for ln in shown]
    assert voices == sorted(voices, reverse=True) and voices.count("juniper_said") == 10
    text, _ = show(*[{**r, "stakes": "high"} for r in rows])  # all high: own thoughts first
    assert "juniper_said:" not in text.replace("by voice", "") and "| juniper_said" not in text


def test_a_failed_read_says_unread_in_the_list_and_in_the_week_view(tmp_path, monkeypatch):
    from orion.dig.tests import test_days

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    with pytest.raises(dig.DigError, match="memories UNREAD: needs GRANT SELECT ON episode_memory"):
        dig.cmd_days_memories(START, END, dig.Out("t"),
                              runner=Runner([], fail="ERROR: permission denied for table episode_memory"))

    class NoMemories(test_days.Runner):
        def run(self, sql, flags):
            return ("ERROR: boom", 1) if "episode_memory" in sql else super().run(sql, flags)

    text = dig.cmd_days(START, END, dig.Out("t"), runner=NoMemories(), get_json=None)
    assert "distilled memories about these days: UNREAD (ERROR: boom)" in text and "what you wrote (1" in text


def test_the_week_view_counts_the_memories_and_names_the_command_but_prints_none(tmp_path, monkeypatch):
    from orion.dig.tests import test_days

    class Both(test_days.Runner):
        def run(self, sql, flags):
            if "episode_memory" in sql:
                return Runner([row(1), row(2), row(3, status="rejected")]).run(sql, flags)
            return super().run(sql, flags)

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    out = dig.Out("t")
    text = dig.cmd_days(START, END, out, runner=Both(), get_json=None)
    assert ("distilled memories about these days: 2. Opening them is your choice: "
            "`dig days 2026-07-23 2026-07-27 memories`") in text
    assert "episode_memory:" not in text and "Statement" not in text
    dig.cmd_days_memories(START, END, out, runner=Both())
    assert sorted(p.name for p in out.dir.iterdir()) == ["days-2026-07-23-2026-07-27-1.json",
                                                         "memories-2026-07-23-2026-07-27-1.json"]


def test_the_check_reads_one_memory_by_id_and_fails_closed():
    fact = dig._memory_fact(uid(1), runner=Runner([row(1)]))
    assert fact == rm.MemoryFact(day=date(2026, 7, 24), written=date(2026, 11, 23), stands=True, why="",
                                 voice="juniper_said", channel="chat")
    assert dig._memory_fact(uid(1), runner=Runner([])) is None
    untouched = Runner([row(1)])
    assert dig._memory_fact("x' or '1", runner=untouched) is None and untouched.seen == []
    with pytest.raises(rm.ReminiscenceError, match="could not connect"):
        dig._memory_fact(uid(1), runner=Runner([], fail="psql: could not connect"))
    with pytest.raises(rm.ReminiscenceError, match="a memory row could not be read"):  # a bad row is UNREAD too
        dig._memory_fact(uid(1), runner=Runner([row(1, chats="{not json")]))


@pytest.mark.parametrize("over, stands, why", [
    ({"expired_day": "2026-08-02"}, True, "its date passed 2026-08-02"),
    ({"status": "superseded", "invalid_reason": "update", "invalid_day": "2026-09-01", "replaced_by": uid(9)}, True,
     f"changed later (2026-09-01), now episode_memory:{uid(9)}"),
    ({"status": "superseded", "confirmation_state": "corrected", "replaced_by": uid(9)}, False,
     f"corrected, it was never true; see episode_memory:{uid(9)}"),
    ({"status": "superseded", "confirmation_state": "corrected", "invalid_reason": "update"}, False,
     "corrected, it was never true"),
    ({"status": "superseded"}, False, "replaced, reason not recorded"),
    ({"status": "superseded", "invalid_reason": "merged"}, False, "replaced, reason not known (merged)"),
    ({"status": "rejected"}, False, "rejected, it was judged not true"),
    ({"status": "faded"}, False, "status not known (faded)"),
])
def test_where_a_memory_stands(over, stands, why):
    fact = mem.fact(mem.parse([row(1, **over)])[0])
    assert (fact.stands, fact.why) == (stands, why)


def test_the_command_line_takes_the_word_memories_and_nothing_else(monkeypatch, capsys):
    monkeypatch.setattr(dig, "cmd_days_memories", lambda a, b, out: f"list {a} {b}")
    assert dig.main(["days", "2026-07-21", "2026-07-27", "memories"]) == 0
    assert "list 2026-07-21 2026-07-27" in capsys.readouterr().out
    assert dig.main(["days", "2026-07-21", "2026-07-27", "memory"]) != 0


def test_the_sql_is_a_plain_read_and_refuses_a_bad_id():
    from orion.evals.model_replay.sandbox import is_sql_write, psql_meta_refusal

    for sql in (mem.rows_sql(), mem.rows_sql(start=START, end=END), mem.rows_sql(memory_id=uid(1))):
        assert psql_meta_refusal(sql) is None and not is_sql_write(sql)
    with pytest.raises(ValueError):
        mem.rows_sql(memory_id="x'; --")
