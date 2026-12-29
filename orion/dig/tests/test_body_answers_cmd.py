"""`dig body-answers`: each answer beside what its sitting looked up, so "read the first five" has something to run."""

from __future__ import annotations

import csv
import io
import json

import pytest

from orion.dig import __main__ as dig
from orion.dig import body_answers
from orion.harness.session_resume import session_id_for

@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "dig"))


FIELDS = ["run_id", "finished_at", "version", "content", "cites", "withdrawn_at"]


def _runner(rows, code=0):
    class Runner:
        def run_csv(self, sql, flags):
            assert "'anatomy.as_one'" in sql
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows([{**dict.fromkeys(FIELDS, ""), "finished_at": "2027-01-02 03:04:05+00", **r} for r in rows])
            return buf.getvalue(), "permission denied" if code else "", code

    return Runner()


def _transcript(home, run_id, generation, *blocks):
    path = home / "projects" / "-repo" / f"{session_id_for(f'{run_id}:curiosity_self_inquiry', generation)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    prompt = {"type": "user", "message": {"content": "help: python -P -m orion.dig organs. \"tool_use\""}}
    calls = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": n, "input": i}]}} for n, i in blocks]
    path.write_text("\n".join(json.dumps(e) for e in [prompt, *calls]) + "\n", encoding="utf-8")


def _answer(run_id, version):
    return {"run_id": run_id, "version": version, "content": "My eyes wake my voice.", "cites": json.dumps(["dig organs"])}


def test_one_sitting_shows_its_citations_and_what_every_attempt_ran(tmp_path):
    _transcript(tmp_path, "r1", 0, ("Bash", {"command": "python -P -m orion.dig body --json"}), ("Bash", {"command": "psql -c 'select 1'"}))
    _transcript(tmp_path, "r1", 1, ("mcp__x__ctx_batch_execute", {"commands": [{"command": "python -P -m orion.dig organs 2027-01-01"}]}))
    text = dig.cmd_body_answers("r1", dig.Out("t"), runner=_runner([_answer("r1", "12")]), home=tmp_path)
    assert "My eyes wake my voice." in text and "  dig organs\n" in text
    assert "It ran 2 digs and 1 other commands:\n  dig body --json\n  dig organs 2027-01-01\nThe other commands are in the file." in text
    saved = json.loads(open(text.rsplit("full: ", 1)[1].strip(), encoding="utf-8").read())
    assert "psql -c 'select 1'" in json.dumps(saved)


def test_the_list_says_when_the_first_five_are_here(tmp_path):
    rows = [_answer(f"r{i}", str(i)) for i in range(4)] + [{"run_id": "none"}]
    few = dig.cmd_body_answers(None, dig.Out("t"), runner=_runner(rows), home=tmp_path)
    assert "5 sittings asked" in few and "4 have a stored answer" in few and "1 more before" in few
    assert "none 2027-01-02 03:04 no answer stored; transcript not found" in few
    five = dig.cmd_body_answers(None, dig.Out("t"), runner=_runner([*rows, _answer("r5", "5")]), home=tmp_path)
    assert "The first 5 are here. Read them with Juniper" in five


def test_a_failed_read_is_not_no_sittings(tmp_path):
    with pytest.raises(dig.DigError, match="permission denied"):
        dig.cmd_body_answers(None, dig.Out("t"), runner=_runner([], code=1), home=tmp_path)
    with pytest.raises(dig.DigError, match="no sitting r9"):
        dig.cmd_body_answers("r9", dig.Out("t"), runner=_runner([]), home=tmp_path)
    assert "0 sittings asked" in dig.cmd_body_answers(None, dig.Out("t"), runner=_runner([]), home=tmp_path)
