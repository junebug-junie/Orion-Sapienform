"""The daily trial check says each change once, on issue #5679 (issue #5704)."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from datetime import timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod, gate = _load("post_self_now_gate_changes"), _load("check_self_now_gate")
START = gate.NEW_KIND_SINCE


def _trial(days, rows=(), **meta):
    """What the real check says, so a renamed key or kind breaks this test."""
    return json.loads(json.dumps(gate.evaluate(list(rows), now=START + timedelta(days=days), meta=meta)))


def _row(day, outcome):
    return {"run_id": f"r{day}", "started_at": (START + timedelta(days=day)).isoformat(), "outcome": outcome,
            "unreadable": {}, "outcome_reason": None, "landed": True, "new_kind": True}


class Issue:
    """Issue #5679 on GitHub: what is posted is what the next run reads back."""

    def __init__(self, monkeypatch):
        self.reason, self.comments, self.fail_post = None, [], False
        monkeypatch.setattr(mod, "gh", self.gh)

    def gh(self, args, stdin=None):
        if "POST" in args:
            if self.fail_post:
                raise RuntimeError("HTTP 502")
            self.add(json.loads(stdin)["body"])
            return "{}"
        if args == ["api", mod.ISSUE]:
            return json.dumps({"state": "closed" if self.reason else "open", "state_reason": self.reason})
        assert "--paginate" in args and "--slurp" in args
        half = len(self.comments) // 2
        return json.dumps([self.comments[:half], self.comments[half:]])

    def add(self, body, login=mod.BOT):
        self.comments.append({"body": body, "user": login and {"login": login}})


@pytest.fixture
def issue(monkeypatch):
    return Issue(monkeypatch)


@pytest.fixture
def run(monkeypatch, issue):
    def go(trial, *argv):
        monkeypatch.setattr(mod, "read_trial", lambda: trial)
        count = len(issue.comments)
        code = mod.main(list(argv))
        return code, [c["body"] for c in issue.comments[count:]]
    return go


def test_the_first_run_says_it_has_started(run):
    """So the post is proven on day one, not on the day a problem needs it (Orion's review of PR #5833)."""
    code, said = run(_trial(1))
    assert code == 0 and len(said) == 1 and "has started. The trial has no problem today" in said[0]
    assert run(_trial(2)) == (0, [])


def test_a_problem_is_said_once_and_so_is_its_end(run):
    run(_trial(1))
    code, said = run(_trial(3.1))
    assert code == 0 and len(said) == 1
    assert said[0].startswith("@junebug-junie 2") and "has a problem" in said[0]
    assert "New: no whole answer for 3 days; no sitting has a row yet" in said[0]
    assert run(_trial(4.1)) == (0, [])  # "4 days" now: other words, the same problem
    code, said = run(_trial(4.2, hub_can_write=False))
    assert "New: Hub may not write" in said[0] and "Still there: no whole answer for 4 days" in said[0]
    code, said = run(_trial(5, [_row(4.5, "stored")]))
    assert "no problem any more" in said[0]
    assert "Gone: `hub_cannot_write`" in said[0] and "Gone: `no_whole_answer`" in said[0]
    assert run(_trial(5.1, [_row(4.5, "stored")])) == (0, [])


def test_the_counts_being_met_is_said_once(run):
    rows = [_row(d, "stored") for d in range(5)] + [_row(5, "reaffirmed"), _row(6, "reaffirmed")]
    code, said = run(_trial(15, rows))
    assert len(said) == 1 and "has met its counts" in said[0] and "waiting for" not in said[0]
    assert run(_trial(16, rows)) == (0, [])


def test_only_the_bots_own_comments_are_the_memory(run, issue):
    issue.add("<!-- self-now-gate:no_whole_answer -->", login="somebody")
    issue.add("<!-- self-now-gate:no_whole_answer -->", login=None)  # a deleted account
    said = run(_trial(3.1))[1]
    assert len(said) == 1
    run(_trial(3.2, hub_can_write=False))
    issue.add("For the record, it said:\n\n" + said[0])  # a coding session posts as the same account
    assert run(_trial(3.3, hub_can_write=False)) == (0, [])


def test_a_failed_post_is_tried_again(run, issue, capsys):
    issue.fail_post = True
    assert run(_trial(3.1)) == (1, [])
    assert "failed: HTTP 502" in capsys.readouterr().out
    issue.fail_post = False
    assert len(run(_trial(4.1))[1]) == 1


def test_the_pass_names_every_kind_that_is_held(run, monkeypatch):
    """Orion asked: three kinds are held, and the comment named one (PR #5941)."""
    rows = [_row(d, "stored") for d in range(5)] + [_row(5, "reaffirmed"), _row(6, "reaffirmed")]
    text = mod.comment_text(_trial(15, rows), set(), "2027-01-10")
    assert mod.held_from_curiosity() and all(f"`{kind}`" in text for kind in mod.held_from_curiosity())
    monkeypatch.setattr(mod, "held_from_curiosity", lambda: [])
    assert "HELD_FROM_READERS" not in mod.comment_text(_trial(15, rows), set(), "2027-01-10")


def test_a_hold_that_outlives_the_trial_is_said_once(run, issue, monkeypatch):
    monkeypatch.setattr(mod, "held_from_curiosity", lambda: ["a_kind", "b_kind"])
    issue.reason = "completed"
    code, said = run(_trial(20))
    assert code == 0 and len(said) == 1 and "`a_kind`, `b_kind`" in said[0] and "still there" in said[0]
    assert run(_trial(21)) == (0, [])


def test_the_way_rounds_holds_are_lifted_with_the_others(run, issue, monkeypatch, tmp_path):
    """The way round, 6a and 6b: no stored words and no linked seats in curiosity's now while the trial runs."""
    assert mod.way_round_holds() == ["WORDS_HELD_FROM", "ABOUT_HELD_FROM"]
    monkeypatch.setattr(mod, "held_from_curiosity", lambda: [])
    issue.reason = "completed"
    [said] = run(_trial(20))[1]
    assert "`WORDS_HELD_FROM`, `ABOUT_HELD_FROM` (`orion/way_round/holds.py`)" in said and "HELD_FROM_READERS" not in said
    lifted = tmp_path / "holds.py"
    lifted.write_text('WORDS_HELD_FROM: frozenset[str] = frozenset({"play"})\n')
    monkeypatch.setattr(mod, "HOLDS_FILE", lifted)
    assert mod.way_round_holds() == []
    lifted.write_text("OTHER = 1\n")
    with pytest.raises(RuntimeError, match="was found"):
        mod.way_round_holds()


def test_a_hold_list_that_cannot_be_found_is_not_an_empty_one(monkeypatch, tmp_path):
    (tmp_path / "now.py").write_text("OTHER = {}\n")
    monkeypatch.setattr(mod, "NOW_FILE", tmp_path / "now.py")
    with pytest.raises(RuntimeError, match="was not found"):
        mod.held_from_curiosity()


def test_a_dry_run_and_a_finished_issue_post_nothing(run, issue, capsys, monkeypatch):
    assert run(_trial(3.1), "--dry-run") == (0, [])
    assert "would post" in capsys.readouterr().out
    monkeypatch.setattr(mod, "held_from_curiosity", lambda: [])
    monkeypatch.setattr(mod, "way_round_holds", lambda: [])
    issue.reason = "completed"
    assert run(_trial(3.1)) == (0, [])
    issue.reason = "not_planned"  # the stale-ticket sweep closed it: the trial still runs
    assert len(run(_trial(3.1))[1]) == 1


def test_a_check_that_cannot_run_is_a_problem_after_three_tries(monkeypatch, run, capsys):
    calls, waits = [], []

    def broken(cmd, **_kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 2, "", "CANNOT CHECK: no such container secret-host")

    read = mod.read_trial
    monkeypatch.setattr(mod.subprocess, "run", broken)
    monkeypatch.setattr(mod.time, "sleep", waits.append)
    trial = read()
    assert (len(calls), waits) == (3, [600, 600])
    assert "secret-host" in capsys.readouterr().out
    code, said = run(trial)
    assert "could not be read" in said[0] and "secret-host" not in said[0]  # the issue is public
    assert run(trial) == (0, [])


def test_a_day_that_cannot_be_read_takes_nothing_back(run):
    unread = {"met": False, "problem_kinds": ["cannot_check"], "problems": ["could not be read"], "waiting_for": []}
    run(_trial(3.1))
    said = run(unread)[1]
    assert len(said) == 1 and "New: could not be read" in said[0] and "Gone" not in said[0]
    said = run(_trial(5.1))[1]
    assert "Still there: no whole answer for 5 days" in said[0] and "New" not in said[0]
    assert "Gone: `cannot_check`" in said[0] and said[0].count("Gone") == 1


def test_every_kind_fits_the_mark():
    """A kind the mark cannot hold would be read back as nothing, and posted again every day."""
    same = {**_row(1, "stored"), "same_text": True, "version": 2, "retest_outcome": "moved"}
    gone = {**_row(2, "stored"), "prior_missing": True, "version": 3, "retest_outcome": "moved"}
    asked = (START + timedelta(days=8)).isoformat()
    trial = _trial(9, [same, gone], hub_can_write=False, last_asked_at=asked)
    assert len(trial["problem_kinds"]) == len(trial["problems"]) == 5
    draft = {**_row(1, None), "draft_state": "waiting", "finished_at": START.isoformat()}
    kinds = trial["problem_kinds"] + _trial(9, [draft])["problem_kinds"]
    in_source = re.findall(r'problems\["(.*?)"\] = ', (ROOT / "scripts" / "check_self_now_gate.py").read_text())
    assert sorted(in_source) == sorted(kinds)  # a new kind must be added to this test
    assert all(re.fullmatch(r"\w+", kind) for kind in in_source)
    text = mod.comment_text(trial, set(), "2026-12-23")
    assert set(mod.MARK.fullmatch(text).group(1).split(",")) == set(trial["problem_kinds"])


def test_gh_acts_as_the_bot_from_cron(monkeypatch):
    """Without CLAUDECODE the shim is Juniper's login: her name on the comment, and no notice to her."""
    seen = {}
    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.setattr(
        mod.subprocess, "run", lambda cmd, **kw: seen.update(kw) or subprocess.CompletedProcess(cmd, 0, "{}", ""))
    mod.gh(["api", mod.ISSUE])
    assert seen["env"]["CLAUDECODE"] == "1"


def test_the_cron_runs_it_once_a_day():
    text = (ROOT / "scripts" / "install_self_now_gate_cron.sh").read_text()
    assert 'LINE="53 15 * * * ' in text and "scripts/post_self_now_gate_changes.py >>" in text


def test_gh_runs_inside_the_repo_wherever_cron_starts(tmp_path, monkeypatch):
    # The bot reads its repo from the git remote of the working directory; cron starts in the home directory.
    seen = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **kw: seen.update(kw) or subprocess.CompletedProcess(a, 0, "{}", ""))
    mod.gh(["api", "x"])
    assert Path(seen["cwd"]).resolve().is_relative_to(ROOT)
