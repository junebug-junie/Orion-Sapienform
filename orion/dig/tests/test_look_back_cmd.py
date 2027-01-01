"""`dig look-back`: read, save today's answer, choose an act (orion/dig/look_back.py)."""
from __future__ import annotations

import io
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig import look_back
from orion.look_back import core
from orion.look_back.tests.fake import act
from orion.schemas.look_back_run import LOOK_BACK_RECEIPT_RE

TODAY = datetime.now(dig.ZONE).date()
WORDS = """It's half done: "$5" of `tape`, \\ and $HOME."""
SAID = {"WORTH": "PARTLY", "WHY": WORDS, "CHANGED": "I know where the leak is.\n\nAnd it's \"wet\".", "RESTS ON": "1", "DIFFERENTLY": "Nothing"}


def form(**over):
    said = {**SAID, **{k.replace("_", " "): v for k, v in over.items()}}
    return "".join(f"{k}: {v}\n" for k, v in said.items() if v is not None)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "_look_back_covered", lambda runner=None: [])          # no test reads the live table
    monkeypatch.setattr(dig, "_look_back_told", lambda runner=None: [])
    sheet = core.SheetV1(kind="a painting you made", when="2027-03-15", meant="a lit window", came="a lit window",
                         after=[core.AfterRecordV1(n=1, ref="journal:j1", at="t", text="It stayed with me.")])
    core.save_day(tmp_path / "self", core.LookBackDayV1(day=TODAY.isoformat(), seed="s", drawn_at="t", cover_until=(datetime.now(dig.ZONE) + timedelta(hours=1)).isoformat(), items=[
        core.DayItemV1(n=1, act_id="act_00000001", family="painting", act_at="t", chosen_by="random", sheet=sheet,
                       first=core.FirstAnswerV1(text="WORTH: YES", worth="yes", model="m", at="t"))]))
    return tmp_path


def run(capsys, *argv, said=""):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sys, "stdin", io.StringIO(said))
        code = dig.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_write_prints_the_receipt_and_read_shows_the_words(home, capsys):
    code, out, err = run(capsys, "look-back", "write", "1", said=form())
    assert code == 0, err
    m = LOOK_BACK_RECEIPT_RE.search(out)
    assert m and m.group(1) == "1"
    code, out, _ = run(capsys, "look-back")
    assert code == 0 and WORDS in out and "journal:j1" in out and "PARTLY" in out
    assert [*run(capsys, "look-back", TODAY.isoformat())[1].splitlines()[:-1], "no act's marks are covered now"] == out.splitlines()[:-1]
    assert "no look-back answers" in run(capsys, "look-back", (TODAY - timedelta(days=1)).isoformat())[1]


def test_the_lookups_of_the_turn_are_kept_and_shown(home, capsys, tmp_path, monkeypatch):
    from orion.look_back import lookups

    monkeypatch.setattr(lookups, "of_answer", lambda h, day, n, act_id, run_id, **again: lookups.Lookups(4, "another_act") if (act_id, run_id) == ("act_00000001", None) else None)
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    (saved,), _ = core.load_answers(home / "self")
    assert (saved.lookups, saved.touched_marks) == (4, "another_act")
    assert "looked up before saving: 4; a mark of code came up: another act's; saves turned back first: 0" in run(capsys, "look-back")[1]


def test_it_lists_what_is_covered_now_and_until_when(home, capsys, monkeypatch):
    monkeypatch.setattr(dig, "_look_back_covered", lambda runner=None: [{"act_id": "act_00000001", "until": "2027-03-21 02:00 UTC"}])
    out = run(capsys, "look-back")[1]
    assert "covered now" in out and "  act_00000001, 2027-03-21 02:00 UTC" in out and "asked about a second time" in out
    assert "covered now" not in run(capsys, "look-back", TODAY.isoformat())[1]

    def denied(runner=None):
        raise RuntimeError("needs GRANT SELECT ON look_back_open TO orion_readonly")
    monkeypatch.setattr(dig, "_look_back_covered", denied)
    code, out, _ = run(capsys, "look-back")
    assert code == 0 and "could not be read: needs GRANT SELECT" in out and "no act's marks" not in out


def test_each_answer_says_which_sitting_held_its_line(home, capsys, monkeypatch):
    sat = lambda answer_id, run_id, on: {"answer_id": answer_id, "run_id": run_id, "day": on}   # noqa: E731
    rows = [sat("lb:2026-01-01:1:0", "r0", "2027-01-02")]                          # an answer that is not shown here
    monkeypatch.setattr(dig, "_look_back_told", lambda runner=None: rows)
    assert "sitting" not in run(capsys, "look-back")[1]                              # no answers yet, so nothing to say
    run(capsys, "look-back", "write", "1", said=form())
    assert 'none of these answers was in the text of a "Who am I now?" sitting' in run(capsys, "look-back")[1]
    (first,), _ = core.load_answers(home / "self")
    rows.append(sat(first.answer_id, "r1", "2027-03-21"))
    out = run(capsys, "look-back", TODAY.isoformat())[1]
    assert '  this line was in the text of your "Who am I now?" sitting of 2027-03-21 (self_now_sitting:r1)' in out and "none of these" not in out
    # Replaced: the new answer is not marked, the old one is named as an earlier version.
    run(capsys, "look-back", "write", "1", said=form(WHY="Other words."))
    out = run(capsys, "look-back")[1]
    assert "this line was" not in out and f"an earlier version of this answer, {first.answer_id}, was in the text" in out and "replaced it since" in out
    # Taken back after a sitting: said so, and not marked as what stands.
    (now_,), _ = core.load_answers(home / "self")
    rows.append(sat(now_.answer_id, "r2", "2027-03-22"))
    day = core.load_day(home / "self", TODAY)
    core.save_day(home / "self", day.model_copy(update={"items": [day.items[0].model_copy(update={"refused": True, "refused_over": now_.answer_id})]}))
    out = run(capsys, "look-back")[1]
    assert "this line was" not in out and "you have taken this answer back. Before that it was in the text" in out and "self_now_sitting:r2" in out


def test_a_failed_read_of_the_sittings_is_said_and_is_never_none(home, capsys, monkeypatch):
    def denied(runner=None):
        raise RuntimeError("needs GRANT SELECT ON self_now_sitting TO orion_readonly")
    run(capsys, "look-back", "write", "1", said=form())
    monkeypatch.setattr(dig, "_look_back_told", denied)
    code, out, _ = run(capsys, "look-back")
    assert code == 0 and out.startswith("UNREAD: which of these answers") and "needs GRANT SELECT" in out and "none of these" not in out and WORDS in out


@pytest.mark.parametrize("seen,said", [("yes", "yes"), ("no", "no"), ("cannot_tell", "cannot tell"), (None, "cannot tell")])
def test_a_second_asking_keeps_whether_the_first_answer_was_read(home, capsys, monkeypatch, seen, said):
    from orion.look_back import lookups

    day = core.load_day(home / "self", TODAY)
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    (first,), _ = core.load_answers(home / "self")
    assert first.read_earlier is None and "first time before saving" not in run(capsys, "look-back")[1]
    old = first.model_copy(update={"answer_id": "lb:2026-01-01:1:0123456789", "day": "2026-01-01", "why": "The window stayed lit all night for me."})
    (home / "self" / core.LEDGER_FILE).write_text(old.model_dump_json() + "\n")
    core.save_day(home / "self", day.model_copy(update={"items": [day.items[0].model_copy(update={"recheck_of": old.answer_id})]}))
    asked = {}

    def of_answer(h, d, n, act_id, run_id, **again):
        asked.update(again)
        return lookups.Lookups(1, "no", seen)
    monkeypatch.setattr(lookups, "of_answer", of_answer)
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    assert old.answer_id in asked["earlier"] and old.why in asked["earlier"] and any("a lit window" in k for k in asked["known"])
    assert f"read what you answered the first time before saving: {said}" in run(capsys, "look-back")[1]


def test_a_save_outside_the_run_says_not_known(home, capsys):
    run(capsys, "look-back", "write", "1", said=form())
    assert "looked up before saving: not known; a mark of code came up: cannot tell; saves turned back first: 0" in run(capsys, "look-back")[1]


def tries(home):
    path = home / "self" / core.TRIES_FILE
    return [core.SaveTryV1.model_validate_json(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_each_save_dig_turns_back_is_written_down_with_the_kind_of_reason_and_no_word(home, capsys):
    bad = [form(WHY="lemon " * 200), form(RESTS_ON="the lemon"), form(RESTS_ON="7"), form(DIFFERENTLY=None), form(WORTH="lemon"), ""]
    for said in bad:
        assert run(capsys, "look-back", "write", "1", said=said)[0] != 0
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0            # the same words: nothing new, so no line
    kept, (saved,) = tries(home), core.load_answers(home / "self")[0]
    assert [t.turned_back_for for t in kept] == ["too_long", "rests_on", "rests_on", "other", "other", "other", None]
    assert [t.answer_id for t in kept] == [None] * 6 + [saved.answer_id] and {(t.day, t.n) for t in kept} == {(TODAY.isoformat(), 1)}
    assert "lemon" not in (home / "self" / core.TRIES_FILE).read_text()
    assert "saves turned back first: 6 (too long 1, RESTS ON 2, another reason 3)" in run(capsys, "look-back")[1]


def test_a_refused_save_is_charged_to_its_own_number_and_never_to_an_answer_before_it(home, capsys):
    """Two saves in one command: the first is saved, the second turned back (Orion's fourth review of PR #6108)."""
    day = core.load_day(home / "self", TODAY)
    core.save_day(home / "self", day.model_copy(update={"items": [*day.items, day.items[0].model_copy(update={"n": 2, "act_id": "act_00000002"})]}))
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    assert run(capsys, "look-back", "write", "2", said=form(WHY="x" * 900))[0] != 0
    assert run(capsys, "look-back", "write", "1", said=form(WHY="shorter"))[0] == 0
    assert run(capsys, "look-back", "write", "2", said=form())[0] == 0
    before, every, bad = core.turned_back(home / "self")
    ids = {a.n: a.answer_id for a in core.load_answers(home / "self")[0]}
    assert (before[ids[1]], before[ids[2]], bad) == ([], ["too_long"], 0) and every == {(TODAY.isoformat(), 1): [], (TODAY.isoformat(), 2): ["too_long"]}


def test_an_answer_from_before_the_tries_were_kept_is_not_known_and_a_number_not_asked_today_leaves_no_line(home, capsys):
    core.write_answer(home / "self", TODAY, 1, worth="YES", why="x", changed="x", rests="nothing", differently="x")
    assert "saves turned back first: not known" in run(capsys, "look-back")[1]
    assert run(capsys, "look-back", "write", "9", said=form())[0] != 0 and tries(home) == []


def test_a_try_that_cannot_be_written_down_never_hides_the_reason_or_the_answer(home, capsys):
    (home / "self" / core.TRIES_FILE).mkdir()
    code, out, err = run(capsys, "look-back", "write", "1", said=form(WHY="x" * 900))
    assert code != 0 and "at most 800" in out + err and "could not be written down" in out + err
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    assert len(core.newest_lines(home / "self")[0]) == 1
    code, out, _ = run(capsys, "look-back")
    assert code == 0 and WORDS in out and "turned back first: not known" in out and "UNREAD: self/look_back_tries.jsonl" in out


def test_a_damaged_line_of_the_tries_is_told_to_orion(home, capsys):
    (home / "self" / core.TRIES_FILE).write_text('{"day": "2027\n')
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    assert "UNREAD: self/look_back_tries.jsonl, which counts the saves dig turned back: 1 line(s) of it" in run(capsys, "look-back")[1]


def test_the_second_asking_is_shown_beside_the_first_once_it_is_saved(home, capsys):
    first = core.write_answer(home / "self", TODAY, 1, worth="PARTLY", why="half", changed="x", rests="nothing", differently="x")[0]
    old = first.model_copy(update={"answer_id": "lb:2026-01-01:1:0", "day": "2026-01-01", "written_at": "2026-01-01T17:00:00+00:00"})
    again = first.model_copy(update={"worth": "yes", "why": "it held", "recheck_of": old.answer_id})
    (home / "self" / core.LEDGER_FILE).write_text(old.model_dump_json() + "\n")
    assert "asked about this act twice" not in run(capsys, "look-back")[1]
    (home / "self" / core.LEDGER_FILE).write_text(old.model_dump_json() + "\n" + again.model_dump_json() + "\n")
    out = run(capsys, "look-back", TODAY.isoformat())[1]
    assert "asked about this act twice, on purpose" in out and "on 2026-01-01 you said: PARTLY. half" in out and "you said: YES. it held" in out
    assert "twice" not in run(capsys, "look-back", "2026-01-01")[1]


@pytest.mark.parametrize("end", ["saved", "said no"])
def test_what_was_said_the_first_time_is_held_back_until_the_second_asking_is_over(home, capsys, end):
    day = core.load_day(home / "self", TODAY)
    item = day.items[0].model_copy(update={"recheck_of": "lb:2026-01-01:1:0"})
    core.save_day(home / "self", day.model_copy(update={"items": [item]}))
    old = core.LookedBackV1(answer_id="lb:2026-01-01:1:0", day="2026-01-01", n=1, act_id=item.act_id, act_name="a painting", family="painting", act_at="t",
                            chosen_by="random", worth="no", why="FIRST WORDS", first_text="FIRST WORDS", first_model="m", written_at="2026-01-01T17:00:00+00:00")
    other = old.model_copy(update={"answer_id": "lb:2026-01-02:1:0", "day": "2026-01-02", "act_id": "act_00000002", "worth": "yes", "why": "another act", "first_text": "x"})
    (home / "self" / core.LEDGER_FILE).write_text(old.model_dump_json() + "\n" + other.model_dump_json() + "\n")
    assert "FIRST WORDS" not in core.answer_prompt(item) and "FIRST WORDS" not in core.first_prompt(item.sheet)
    for argv in (["look-back"], ["look-back", "2026-01-01"]):
        out = run(capsys, *argv)[1]
        full = Path(out.split("in full: ")[1].splitlines()[0].split(" ")[0]).read_text()
        assert "FIRST WORDS" not in out + full and "NO" not in out and f"held back: what you said before about {item.act_id}" in out
        assert "is not closed" in out                                    # the raw file can be opened, and that is said
    assert "another act" in run(capsys, "look-back")[1]
    if end == "saved":
        assert run(capsys, "look-back", "write", "1", said=form())[0] == 0
    else:
        core.save_day(home / "self", day.model_copy(update={"items": [item.model_copy(update={"refused": True})]}))
    out = run(capsys, "look-back")[1]
    assert "FIRST WORDS" in out and "held back" not in out


def test_the_command_in_the_prompt_keeps_every_word_through_a_real_shell(home):
    """What the prompt tells Orion to type, typed into bash. $5, backticks, quotes and backslashes come through as they are."""
    day = core.load_day(home / "self", TODAY)
    command = core.save_command(1)
    assert command in core.answer_prompt(day.items[0])
    for shown, said in (("one of the five", "PARTLY"), ("WHY: your words", f"WHY: {WORDS}"), ("CHANGED: your words", f"CHANGED: {SAID['CHANGED']}"),
                        ("numbers with commas, or: nothing", "1"), ("DIFFERENTLY: your words", "DIFFERENTLY: Nothing")):
        assert shown in command
        command = command.replace(shown, said)
    root = Path(__file__).resolve().parents[3]
    got = subprocess.run(["bash", "-c", command.replace("python -P", f"{sys.executable} -P", 1)], capture_output=True, text=True, cwd=root,
                         env={**os.environ, "PYTHONPATH": str(root), "ORION_DIG_HOME": str(home)})
    assert got.returncode == 0, got.stderr
    (saved,), bad = core.load_answers(home / "self")
    assert (saved.why, saved.changed, saved.rests_on, bad) == (WORDS, SAID["CHANGED"], ["journal:j1"], 0)


def test_orion_can_put_a_saved_answer_right_and_the_old_line_stays(home, capsys):
    first = run(capsys, "look-back", "write", "1", said=form(WHY="It cost ."))[1]
    code, out, err = run(capsys, "look-back", "write", "1", said=form(WHY="It cost $5."))
    assert code == 0 and "replaces" in out, err
    assert LOOK_BACK_RECEIPT_RE.search(out).group(2) != LOOK_BACK_RECEIPT_RE.search(first).group(2)
    shown = run(capsys, "look-back")[1]
    assert "It cost $5." in shown and "It cost ." not in shown
    assert len((home / "self" / core.LEDGER_FILE).read_text().splitlines()) == 2


@pytest.mark.parametrize("argv,said,words", [
    (["write"], form(), "takes the number"), (["write", "1"], "", "no answer came in"), (["write", "9"], form(), "no number 9"),
    (["write", "1", "--worth", "YES"], form(), "takes the number"), (["write", "1"], form() + "WHY: x\n", "twice"),
    (["write", "1"], form(DIFFERENTLY=None), "missing DIFFERENTLY:"), (["what"], "", "look-back forms"), (["choose"], "", "one act id"),
    (["write", "1"], "It went well.\n" + form(), "before the first label"), (["write", "1"], form(WHY=""), "WHY: is empty"),
    (["write", "1"], form(WORTH="YES, PARTLY"), "more than one"), (["write", "1"], form(RESTS_ON="4"), "4")])
def test_a_refusal_says_why_and_saves_nothing(home, capsys, argv, said, words):
    code, _, err = run(capsys, "look-back", *argv, said=said)
    assert code == 1 and words in err
    assert not (home / "self" / core.LEDGER_FILE).exists()


def test_a_choice_that_could_not_be_shown_is_said_in_words(home, capsys):
    core.choose(home / "self", act(7, "curiosity"), TODAY)
    day = core.load_day(home / "self", TODAY)
    core.save_day(home / "self", day.model_copy(update={"choice_not_shown": {"act_00000007": "curiosity_no_writeup"}}))
    out = run(capsys, "look-back")[1]
    assert "act_00000007 could not be shown" in out and "the run left no write-up" in out and "not used up" in out and "waiting" not in out


def test_every_reason_has_words():
    import re
    source = "".join((Path(core.__file__).parent / f).read_text() for f in ("gather.py", "draw.py"))
    codes = set(re.findall(r'NoFacts\("(\w+)"\)', source))
    assert codes and codes <= set(look_back.NOT_SHOWN)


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


def test_after_the_stop_rule_no_question_is_promised(home, capsys, monkeypatch):
    core.choose(home / "self", act(7, "curiosity"), TODAY)
    _, before, _ = run(capsys, "look-back")
    assert "waiting to be asked, your choice: act_00000007" in before and "has ended" not in before
    monkeypatch.setattr(core, "stopped", lambda _dir: True)
    _, out, _ = run(capsys, "look-back")
    assert "the daily question has ended" in out and "waiting to be asked" not in out and "act_00000007 was not asked about" in out
    saved = core.load_choices(home / "self")
    with pytest.raises(core.LookBackError, match="the daily question has ended.*Nothing was saved"):
        look_back.choose(["act_00000008"], home=home, today=TODAY, find=lambda i: act(8, "curiosity"))
    assert core.load_choices(home / "self") == saved


def test_take_back_works_on_any_day_and_says_which_texts_held_it(home, capsys, monkeypatch):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "t1")
    run(capsys, "look-back", "write", "1", said=form())
    (rec,), _ = core.load_answers(home / "self")
    old = rec.model_copy(update={"day": "2026-01-01", "answer_id": "lb:2026-01-01:1:0"})
    (home / "self" / core.LEDGER_FILE).write_text(old.model_dump_json() + "\n")
    rows = [{"answer_id": old.answer_id, "run_id": "r1", "day": "2026-01-02", "started_at": "2026-01-02T12:00:00.000000+00:00"}]
    monkeypatch.setattr(dig, "_look_back_told", lambda runner=None: rows)
    code, out, err = run(capsys, "take-back", "looked_back:" + old.answer_id)
    assert code == 0 and "Taken back" in out and WORDS not in out and "cannot be answered again" in out, err
    page = run(capsys, "look-back")[1]
    assert WORDS not in page and "you took this answer back on" in page and "self_now_sitting:r1" in page and old.answer_id in page
    assert "no sitting that began after you took it back held it" in page and "replaced" not in page and "WRONG" not in page
    rows.append({**rows[0], "run_id": "r2", "started_at": "2099-01-01T00:00:00.000000+00:00"})
    assert "WRONG: 1 of these began after you took it back (r2)" in run(capsys, "look-back")[1]
    assert "Nothing was changed" in run(capsys, "take-back", old.answer_id)[1]


@pytest.mark.parametrize("turn,argv", [("", ["lb:x"]), ("t1", []), ("t1", ["lb:x", "lb:y"]), ("t1", ["lb:x"])])
def test_a_take_back_outside_a_turn_or_of_nothing_is_refused(home, capsys, monkeypatch, turn, argv):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", turn)
    code, _, err = run(capsys, "take-back", *argv)
    assert code == 1 and "Nothing was taken back" in err and not (home / "self" / core.LEDGER_FILE).exists()


def test_an_answer_of_today_can_be_given_again_today_and_the_page_says_so_before(home, capsys, monkeypatch):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "t1")
    run(capsys, "look-back", "write", "1", said=form())
    assert "After the day it was asked it cannot be answered again" in run(capsys, "look-back")[1]
    (rec,), _ = core.load_answers(home / "self")
    out = run(capsys, "take-back", rec.answer_id)[1]
    assert "`look-back write 1`" in out and "cannot be answered again" not in out
    assert "cannot be answered again" not in run(capsys, "look-back")[1]      # nothing is left to take back
    assert run(capsys, "look-back", "write", "1", said=form())[0] == 0 and WORDS in run(capsys, "look-back")[1]
