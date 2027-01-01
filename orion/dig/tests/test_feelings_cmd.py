"""`dig feelings` and `dig take-back` of a feeling's words (orion/dig/feelings.py). All words here are invented."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.dig import __main__ as dig
from orion.dig import feelings
from orion.fcc import feeling_hook as hook

T0 = datetime(2026, 12, 30, 18, 0, tzinfo=timezone.utc)
TID = "feeling_tx:onset:2026-12-30T18:00:00+00:00"
ROW = {"id": TID, "at": "2026-12-30 11:01", "kind": "onset", "words": "a door left open,\nsomewhere", "words_turn_id": "r1", "withdrawn_at": ""}
SAT = {"id": TID, "run_id": "s1", "day": "2026-12-31", "started_at": "2026-12-31T12:00:00.000000+00:00"}


@pytest.fixture
def kit(tmp_path, monkeypatch, capsys):
    root, db = tmp_path / "dighome" / "self" / "feelings", {"rows": [dict(ROW)], "held": []}
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "dighome"))
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "t9")
    monkeypatch.setattr("orion.harness.working_notes.keep_shown_marks", lambda *a, **k: True)
    monkeypatch.setattr(hook, "DEFAULT_ROOT", tmp_path / "the-real-one")

    def read(sql, runner=None):
        got = db["rows" if sql == feelings.ROWS_SQL else "held"]
        if isinstance(got, Exception):
            raise got
        return got
    monkeypatch.setattr(dig, "_feelings_rows", read)

    def run(*argv):
        code = dig.main(list(argv))
        got = capsys.readouterr()
        return code, got.out, got.err
    return root, db, run


def test_the_words_are_listed_whole_with_the_texts_that_held_them(kit):
    _, db, run = kit
    out = run("feelings")[1]
    assert "  a door left open,\n  somewhere\n" in out and TID in out and "in the text of no sitting" in out
    assert "door" not in out.splitlines()[0]                  # that line is on the page of the day's digs
    db["held"] = [SAT]
    assert "(self_now_sitting:s1)" in run("feelings")[1]
    db["held"] = RuntimeError("needs GRANT SELECT")
    out = run("feelings")[1]
    assert "UNREAD" in out and "no sitting" not in out and "a door left open" in out
    db["rows"] = []
    assert "not put a change in you in words yet" in run("feelings")[1]
    db["rows"] = RuntimeError("down")
    assert run("feelings")[0] == 1                            # never "none"


@pytest.mark.parametrize("said", [TID, "feeling_noticed:" + TID, "temporal_self_event:feeling_noticed:" + TID])
def test_taken_back_once_and_the_proof_stands_under_it(kit, said):
    root, db, run = kit
    code, out, err = run("take-back", said)
    assert code == 0 and "Taken back" in out and "door" not in out, err
    (record,) = hook.taken_back(root)[0].items()
    assert record[0] == TID
    assert "back already" in run("take-back", TID)[1] and hook.taken_back(root)[0] == dict([record])
    db["held"] = [SAT]
    out = run("feelings")[1]
    assert "you took these words back" in out and "within about 2 minutes" in out and "a door left open" in out
    db["rows"][0]["withdrawn_at"] = "2026-12-31T13:00:00+00:00"          # the row has it now
    (root / "taken_back" / f"{hook.safe_id(TID)}.json").unlink()
    out = run("feelings")[1]
    assert "within about 2 minutes" not in out and "no sitting that began after you took it back held it" in out
    db["held"] = [SAT, {**SAT, "run_id": "s2", "started_at": "2026-12-31T14:00:00.000000+00:00"}]
    assert "WRONG: 1 of these began after you took it back (s2)" in run("feelings")[1]
    db["held"] = RuntimeError("down")
    out = run("feelings")[1]
    assert "UNREAD" in out and "no sitting" not in out


def test_nothing_is_taken_back_without_words_a_turn_or_a_record(kit, monkeypatch):
    root, db, run = kit
    for argv in (["take-back", "feeling_tx:other"], ["take-back", "///"], ["take-back"]):
        code, _, err = run(*argv)
        assert code == 1 and err.strip()
    db["rows"] = RuntimeError("down")
    code, _, err = run("take-back", TID)
    assert code == 1 and "could not be read" in err
    db["rows"] = [dict(ROW)]
    monkeypatch.delenv("ORION_TURN_CORRELATION_ID")
    assert run("take-back", TID)[0] == 1 and not (root / "taken_back").exists()


def test_words_the_row_does_not_have_yet_can_be_taken_back_and_said_again(kit):
    root, db, run = kit
    db["rows"] = []
    now = datetime.now(timezone.utc)
    won = {"transition_id": TID, "kind": "onset", "at": now.isoformat(), "won_at": now.isoformat(), "direction": "down",
           "causes": ["turn_shift:topic"]}
    hook.write_offer(won, now=now, root=root)
    hook.register_turn("r1", "session_roundup", now=now - timedelta(minutes=5), root=root)
    assert hook.take("r1", now=now, root=root)
    hook.keep_words("r1", "invented one", root=root)
    assert "just now" in run("feelings")[1] and run("take-back", TID)[0] == 0
    assert "you took these words back" in run("feelings")[1]
    hook.keep_words("r1", "invented two", root=root)
    out = run("feelings")[1]
    assert "invented two" in out and "you took these words back" not in out and hook.taken_back(root) == ({}, [])
    code, _, err = run("take-back", hook.safe_id(TID))         # the folder's name is no id of a row: it would say yes and reach nothing
    assert code == 1 and "no words of yours" in err and hook.taken_back(root) == ({}, [])
    (root / "taken_back" / "x.json").write_text("{cut")
    assert "UNREAD: 1 take-back file" in run("feelings")[1]


def test_a_rehearsal_on_a_copy_leaves_the_real_folder_alone(kit):
    root, _, run = kit
    out = run("take-back", TID)[1]
    assert "Your real record is unchanged" in out and "read from a copy" in run("feelings")[1]
    assert "Only the turn that first said it can say it again" in out and "Only the turn that first said it" in run("feelings")[1]
    assert list(hook.taken_back(root)[0]) == [TID] and not hook.DEFAULT_ROOT.exists()


def test_on_the_real_folder_nothing_speaks_of_a_copy(kit, monkeypatch):
    root, _, run = kit
    monkeypatch.setattr(hook, "DEFAULT_ROOT", root)          # ORION_DIG_HOME names the real one
    assert "copy" not in run("feelings")[1] + run("take-back", TID)[1] and list(hook.taken_back(root)[0]) == [TID]


@pytest.mark.parametrize("on_the_row", [True, False])
def test_an_unreadable_take_back_is_repaired_by_taking_back_again(kit, on_the_row):
    root, db, run = kit
    back = "2026-12-31T13:00:00+00:00"
    db["rows"][0]["withdrawn_at"] = back if on_the_row else ""
    (root / "taken_back").mkdir(parents=True)
    (root / "taken_back" / f"{hook.safe_id(TID)}.json").write_text("{cut")
    assert hook.safe_id(TID) in run("feelings")[1]
    code, out, err = run("take-back", TID)
    assert code == 0 and ("Repaired" if on_the_row else "Taken back") in out, err
    taken, unread = hook.taken_back(root)
    assert unread == [] and list(taken) == [TID] and (taken[TID] == back) is on_the_row
