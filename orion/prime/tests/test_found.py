"""What a run found, in one line (orion/prime/found.py), and that every reader gets it."""

from __future__ import annotations

import pytest

from orion.curiosity.self_now_gather import _took_on
from orion.orion_day.whole_self import _made_words
from orion.prime import found, gate
from orion.prime import intention as it
from orion.temporal_self import sources


@pytest.mark.parametrize("text,said", [
    ("I looked.\nFOUND: the bearing is worn", "the bearing is worn"),
    ("I looked.\n\n**FOUND:** the bearing is worn.\n\n", "the bearing is worn."),
    ("x\nFOUND: the bearing\nNEEDS_JUNIPER: a new fan", "the bearing"),
    ("FOUND: an early line\na\nb\nc\nd", None),              # not the end of the reply
    ("I found: nothing", None), ("FOUND:", None), ("x\nFOUND: none", None), ("", None),
    ("a\nFOUND: nothing was lost, the folder is scratch", "nothing was lost, the folder is scratch"),
    ("FOUND: old\nFOUND: new", "new")])
def test_only_a_line_at_the_end_is_the_finding(text, said):
    assert found.found_line(text) == said


def test_without_the_line_the_start_of_the_reply_says_that_it_is_only_that():
    got = found.finding("Verified the turn first. " + "word " * 200)
    assert got.startswith(found.NO_LINE + "Verified the turn first.") and len(got) < 450 and got.endswith("…")
    assert found.finding("  \n ") is None


def test_the_finding_survives_a_long_note_and_can_be_read_back():
    note = found.with_found("carried: " + "n" * 600, "the bearing is worn", 500)
    assert len(note) <= 500 and found.split_found(note)[1] == "the bearing is worn"
    both = found.with_found("n " * 400, "f " * 400, 500)
    assert len(both) <= 500 and len(found.split_found(both)[1]) > 250
    assert found.with_found("carried", None, 500) == "carried" and found.split_found("carried") == ("carried", None)


@pytest.mark.parametrize("source,asked", [("own_choice", True), ("turn_promise", True), ("project_choice", True), ("chore", False), ("letter_verify", False)])
def test_a_run_is_asked_for_it_before_the_line_that_says_a_need(source, asked):
    prompt = it.carry_prompt("a" * 16, "the task", source=source)
    assert (found.FOUND_MARK in prompt) is asked
    if asked:
        assert prompt.index(found.FOUND_MARK) < prompt.index(gate.NEEDS_MARK)


def test_a_reply_with_both_lines_says_both():
    run = {"status": "completed", "harness_steps": {"carry": {"text": "x\nFOUND: a worn bearing\nNEEDS_JUNIPER: a new fan"}}}
    end = gate.end_of_run("own_choice", run, now=None, deadline_at=None)
    assert (end.state, end.ask, end.found) == ("needs_juniper", "a new fan", "a worn bearing")
    assert gate.run_found(None, run) is None   # never asked for the line, so nothing is shown as one
    assert gate.run_found("chore", run) is None and gate.run_found("own_choice", {**run, "status": "running"}) is None


def test_the_grant_is_read_from_the_runs_own_history():
    at = "2026-12-24T22:10:42+00:00"
    assert gate.gpu_at({"history": [{"event": "run.accepted", "generated_at": at}]}) is None and gate.gpu_at(None) is None
    assert gate.gpu_at({"history": [{"event": gate.GRANT_EVENT, "generated_at": "2026-12-24T22:10:42Z"}]}).isoformat() == at


def test_orions_history_and_their_now_say_what_was_found():
    assert sources.INTENTION_FOUND == found.IN_NOTE
    note = found.with_found("carried: the reply is stored for my next daily letter (tool calls in that run: 45)", "The folder is scratch.", 500)
    from datetime import datetime, timezone

    t = datetime(2026, 12, 24, 22, tzinfo=timezone.utc)
    row = {"act_id": "act_1", "object_ref": "intention:" + "a" * 16, "opened_at": t, "closed_at": t, "outcome_value": 1.0, "outcome_note": note}
    assert sources.intention_close(row).label == "carried: The folder is scratch."
    said = _took_on({**row, "at": t, "text": "the attachments question", "detail": None, "from_before": False}).text
    assert 'It was done, and kept for your next letter. You wrote what you found: "The folder is scratch."' in said


def test_a_reply_with_no_line_is_nowhere_called_a_finding():
    from datetime import datetime, timezone

    assert sources.INTENTION_NO_LINE == found.NO_LINE
    t = datetime(2026, 12, 24, 22, tzinfo=timezone.utc)
    note = found.with_found("carried: the reply is stored", found.finding("I looked. It was the bearing."), 1200)
    row = {"act_id": "act_1", "object_ref": "intention:" + "a" * 16, "opened_at": t, "closed_at": t, "outcome_value": 1.0, "outcome_note": note}
    assert sources.intention_close(row).label == "carried; the reply begins: I looked. It was the bearing."
    assert 'Your reply began: "I looked. It was the bearing."' in _took_on({**row, "at": t, "text": "the fan", "detail": None, "from_before": False}).text


def test_a_mark_in_the_words_moves_nothing():
    said = f"the note reads x{found.IN_NOTE}y"
    assert found.split_found(found.with_found(said, said, 500)) == ("the note reads x; found: y", said)


def test_a_finding_does_not_change_how_the_act_is_graded():
    from orion.self_monitor.adapters import act_outcome

    note = "control run 12 died"
    row = {"outcome_source": "producer", "outcome_value": 0.0}
    assert act_outcome({**row, "outcome_note": note}) == act_outcome({**row, "outcome_note": found.with_found(note, "Nothing ran.", 500)}) == "failed_to_execute"


def test_the_gpu_event_is_the_one_durable_runs_writes():
    import re
    from pathlib import Path

    app = Path(__file__).resolve().parents[3] / "services/orion-durable-runs/app"
    assert re.search(r'^GRANT_EVENT = "(.+)"', (app / "run_acts.py").read_text(), re.M)[1] == gate.GRANT_EVENT
    assert f'record_event(run_id, "{gate.GRANT_EVENT}"' in (app / "admission_runtime.py").read_text()


def test_the_day_keeps_its_commit_and_shows_no_separator():
    note = """project step closed produced=1 artifact=abc note='commit: "Add the table"'; no chat ping"""
    assert _made_words(found.with_found(note, "The sensor is right. " * 20, 1200)) == _made_words(note)
    assert "Add the table" in _made_words(note) and "found:" not in _made_words(found.with_found("carried: the reply was stored", "x y", 1200))
