"""`dig look-back`: read, save today's answer, choose an act (orion/dig/look_back.py)."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from orion.dig import __main__ as dig
from orion.look_back import core
from orion.look_back.tests.fake import act
from orion.schemas.look_back_run import LOOK_BACK_RECEIPT_RE

TODAY = datetime.now(dig.ZONE).date()
SAID = ["--worth", "PARTLY", "--why", "It's half done.", "--changed", "I know where the leak is.", "--rests", "1", "--differently", "Nothing"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    sheet = core.SheetV1(kind="a painting you made", when="2027-03-15", meant="a lit window", came="a lit window",
                         after=[core.AfterRecordV1(n=1, ref="journal:j1", at="t", text="It stayed with me.")])
    core.save_day(tmp_path / "self", core.LookBackDayV1(day=TODAY.isoformat(), seed="s", drawn_at="t", cover_until="t", items=[
        core.DayItemV1(n=1, act_id="act_00000001", family="painting", act_at="t", chosen_by="random", sheet=sheet,
                       first=core.FirstAnswerV1(text="WORTH: YES", worth="yes", model="m", at="t"))]))
    return tmp_path


def run(capsys, *argv):
    code = dig.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_write_prints_the_receipt_and_read_shows_the_words(home, capsys):
    code, out, err = run(capsys, "look-back", "write", "1", *SAID)
    assert code == 0, err
    m = LOOK_BACK_RECEIPT_RE.search(out)
    assert m and m.group(1) == "1"
    code, out, _ = run(capsys, "look-back")
    assert code == 0 and "It's half done." in out and "journal:j1" in out and "PARTLY" in out
    assert run(capsys, "look-back", TODAY.isoformat())[1].splitlines()[:-1] == out.splitlines()[:-1]
    assert "no look-back answers" in run(capsys, "look-back", (TODAY - timedelta(days=1)).isoformat())[1]


@pytest.mark.parametrize("argv,words", [
    (["write"], "number first"), (["write", "1"], "missing --worth"), (["write", "9", *SAID], "no number 9"),
    (["write", "1", *SAID, "loose"], "unexpected"), (["write", "1", *SAID, "--why", "x"], "twice"),
    (["write", "1", *SAID[:-1]], "no words after"), (["what"], "look-back forms"), (["choose"], "one act id"),
    (["write", "1", "--worth", "YES, PARTLY", *SAID[2:]], "more than one"), (["write", "1", *SAID[:7], "4", *SAID[8:]], "4")])
def test_a_refusal_says_why_and_saves_nothing(home, capsys, argv, words):
    code, _, err = run(capsys, "look-back", *argv)
    assert code == 1 and words in err
    assert not (home / "self" / core.LEDGER_FILE).exists()


def test_choose_reads_the_act_and_keeps_its_id_only(home, capsys, monkeypatch):
    class Out:
        def write(self, *a):
            return "x"
    text = dig.cmd_look_back(["choose", "act_00000007"], Out(), find=lambda i: act(7, "curiosity"))
    assert "act_00000007" in text and [c.act_id for c in core.load_choices(home / "self")] == ["act_00000007"]
    assert "waiting to be asked, your choice: act_00000007" in run(capsys, "look-back")[1]
    code, _, err = run(capsys, "look-back", "choose", "not an id")
    assert code == 1 and "look-back" in err


def test_help_names_it(capsys):
    assert "look-back [<date>]" in dig.HELP and "look-back write <n>" in run(capsys, "look-back", "help")[1]
