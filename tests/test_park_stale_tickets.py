"""The daily sweep closes only what Juniper agreed to close."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.consult import ticket

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("park_stale_tickets", ROOT / "scripts" / "park_stale_tickets.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)


def _issue(number=1, *, days=20, labels=("follow-up",), body="", state="OPEN", prs=(), author="orion-claude-bot"):
    return {
        "number": number, "title": f"t{number}", "body": body, "state": state,
        "author": author and {"login": author},
        "updatedAt": (NOW - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels": {"nodes": [{"name": name} for name in labels]},
        "closedByPullRequestsReferences": {"nodes": [{"state": s} for s in prs]},
    }


class FakeGitHub:
    """Answers the script's reads from `issues` and records every write."""

    def __init__(self, issues, *, page=50, labels=(*mod.SPARED_LABELS, mod.PARKED), fail_on=(), charter=None):
        self.charter = charter
        self.issues = sorted(issues, key=lambda i: i["updatedAt"])
        self.page, self.labels, self.fail_on, self.writes, self.lists = page, set(labels), fail_on, [], 0

    def __call__(self, args, stdin=None):
        if args[-1].endswith("/contents/docs/charter/orion-bill-of-rights.md?ref=main"):
            if self.charter is None:
                raise RuntimeError("404")
            return self.charter
        if args[1] != "graphql":
            number = int(args[3].split("/issues/")[1].split("/")[0])
            if (args[2], number) in self.fail_on:
                raise RuntimeError("502")
            self.writes.append((args[2], number, json.loads(stdin)))
            return "{}"
        query = args[3]
        assert ("$after:String" in query) == (query.count("$after") > 1), "GitHub refuses an unused variable"
        if "label(name:" in query:
            repo = {f"l{i}": {"name": n} if n in self.labels else None
                    for i, n in enumerate((*mod.SPARED_LABELS, mod.PARKED))}
        elif "issue(number:" in query:
            number = int(query.split("issue(number:")[1].split(")")[0])
            repo = {"issue": next(i for i in self.issues if i["number"] == number)}
        else:
            self.lists += 1
            start = int(args[5].split("=")[1]) if len(args) > 5 else 0
            end = start + self.page
            repo = {"issues": {"nodes": self.issues[start:end],
                               "pageInfo": {"hasNextPage": end < len(self.issues), "endCursor": str(end)}}}
        return json.dumps({"data": {"repository": repo}})


def _run(monkeypatch, github, *argv, spared=()):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    if spared is not None:
        monkeypatch.setattr(mod, "spared_numbers", lambda: set(spared))
    monkeypatch.setattr(mod, "gh", github)
    monkeypatch.setattr(mod, "datetime", Clock)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    return mod.main(list(argv))


@pytest.mark.parametrize("issue, parks", [
    (_issue(), True),
    (_issue(labels=()), True),
    (_issue(days=14), True),
    (_issue(days=13), False),
    (_issue(labels=("follow-up", "bug")), False),
    (_issue(labels=("needs-juniper",)), False),
    (_issue(labels=("keep-open",)), False),
    (_issue(state="CLOSED"), False),
    (_issue(prs=("OPEN",)), False),
    (_issue(prs=("MERGED", "CLOSED")), True),
    (_issue(author="orion-sapienform"), False),
    (_issue(author="orion-sapienform", labels=()), False),
    (_issue(author=None), True),
])
def test_what_is_parked(issue, parks):
    assert mod.should_park(issue, NOW) is parks


def test_a_ticket_from_junipers_yes_is_never_parked():
    """The real consult ticket: its only label is follow-up, so the text has to save it."""
    title, body, labels = ticket.issue_for(
        {"consult_id": "c1", "decision": "yes", "brief_json": {"proposal": "Try it."}}, clean=lambda text: text)
    assert not set(labels) & set(mod.SPARED_LABELS)
    assert mod.should_park(_issue(labels=labels, body=body), NOW) is False


def test_parking_closes_labels_and_explains(monkeypatch):
    github = FakeGitHub([_issue(5, labels=("follow-up", "area:hub"))])
    assert _run(monkeypatch, github) == 0
    (patch, comment) = github.writes
    assert patch == ("PATCH", 5, {"state": "closed", "state_reason": "not_planned",
                                  "labels": ["area:hub", "follow-up", "parked"]})
    assert comment[:2] == ("POST", 5) and "14 days" in comment[2]["body"]


def test_dry_run_writes_nothing(monkeypatch, capsys):
    github = FakeGitHub([_issue(5)])
    assert _run(monkeypatch, github, "--dry-run") == 0
    assert github.writes == []
    assert "would park issue #5" in capsys.readouterr().out


def test_every_page_is_read_until_the_fresh_ones(monkeypatch):
    stale = [_issue(n, days=30 - n) for n in range(1, 6)]
    fresh = [_issue(n, days=1) for n in range(10, 20)]
    github = FakeGitHub(stale + fresh, page=2)
    assert _run(monkeypatch, github) == 0
    assert [n for verb, n, _ in github.writes if verb == "PATCH"] == [1, 2, 3, 4, 5]
    assert github.lists == 3


def test_a_ticket_touched_after_the_list_was_read_is_left_alone(monkeypatch):
    github = FakeGitHub([_issue(5)])
    listed = mod.stale_issues

    def then_touched(now):
        monkeypatch.setattr(mod, "gh", github)
        found = listed(now)
        github.issues = [_issue(5, days=0)]
        return found

    monkeypatch.setattr(mod, "stale_issues", then_touched)
    assert _run(monkeypatch, github) == 0
    assert github.writes == []


def test_a_missing_label_stops_the_run(monkeypatch, capsys):
    github = FakeGitHub([_issue(5)], labels=("bug", "needs-juniper", "parked"))
    assert _run(monkeypatch, github) == 1
    assert github.writes == []
    assert "keep-open" in capsys.readouterr().out


def test_one_failure_does_not_stop_the_rest_and_shows_in_the_exit_code(monkeypatch):
    github = FakeGitHub([_issue(5, days=30), _issue(6)], fail_on={("PATCH", 5)})
    assert _run(monkeypatch, github) == 1
    assert {n for _, n, _ in github.writes} == {6}


def test_a_ticket_closed_without_its_comment_is_named_in_the_log(monkeypatch, capsys):
    github = FakeGitHub([_issue(5)], fail_on={("POST", 5)})
    assert _run(monkeypatch, github) == 1
    assert "issue #5: it is closed and labelled parked, but the comment saying why failed" in capsys.readouterr().out


def _hub(monkeypatch, **board):
    import io

    full = {"order_error": None, "issues_error": None, "orion_overrode": [], "outside_ranks": {"orion": [], "juniper": []}}
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(json.dumps({**full, **board}).encode()))


def test_orions_rights_and_orions_ranks_are_spared(monkeypatch):
    """The real bill of rights (issue #4775 is the work on Article 7), plus a ticket only main's copy names yet."""
    charter = (ROOT / mod.BILL_OF_RIGHTS).read_text(encoding="utf-8") + "\nissue #99001\n"
    _hub(monkeypatch, orion_overrode=[7], outside_ranks={"orion": [8], "juniper": [9]})
    github = FakeGitHub([_issue(n) for n in (4775, 4225, 99001, 7, 8, 9)], charter=charter)
    assert _run(monkeypatch, github, spared=None) == 0
    assert {n for _, n, _ in github.writes} == {9}


def test_an_unreadable_chore_board_parks_nothing(monkeypatch, capsys):
    _hub(monkeypatch, order_error="Redis is down")
    github = FakeGitHub([_issue(5)], charter="issue #4775")
    assert _run(monkeypatch, github, spared=None) == 1
    assert github.writes == []
    assert "Redis is down" in capsys.readouterr().out


@pytest.mark.parametrize("charter", [None, "no ticket named here"])
def test_an_unreadable_bill_of_rights_parks_nothing(monkeypatch, capsys, charter):
    _hub(monkeypatch)
    github = FakeGitHub([_issue(5)], charter=charter)
    assert _run(monkeypatch, github, spared=None) == 1
    assert github.writes == []
    assert "Parked nothing" in capsys.readouterr().out


def test_one_run_is_capped(monkeypatch, capsys):
    github = FakeGitHub([_issue(n) for n in range(1, mod.MAX_PER_RUN + 4)])
    assert _run(monkeypatch, github) == 0
    assert sum(verb == "PATCH" for verb, _, _ in github.writes) == mod.MAX_PER_RUN
    assert "left_for_tomorrow=3" in capsys.readouterr().out


CRON_INSTALLERS = (
    "install_park_stale_tickets_cron.sh", "install_orion_review_keepup_cron.sh", "install_orion_readonly_blind_gate_cron.sh",
    "install_self_now_gate_cron.sh")


def _install(tmp_path, script, read, *argv):
    """Run the real installer against a fake crontab whose `-l` does what `read` says."""
    table = tmp_path / "table"
    fake = tmp_path / "crontab"
    fake.write_text(f'#!/bin/bash\nif [ "$1" = "-l" ]; then {read}; else cat > "{table}"; fi\n'.replace("TABLE", str(table)))
    fake.chmod(0o755)
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    for name in ("park_stale_tickets.py", "orion_review_keepup.py", "run_orion_readonly_blind_between_deploys.py",
                 "post_self_now_gate_changes.py"):
        (repo / "scripts" / name).write_text("")
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "ORION_PRIMARY_CHECKOUT": str(repo)}
    done = subprocess.run(["bash", str(ROOT / "scripts" / script), *argv], env=env, capture_output=True, text=True)
    return done, table


@pytest.mark.parametrize("script", CRON_INSTALLERS)
@pytest.mark.parametrize("argv", [(), ("--remove",)])
def test_an_unreadable_crontab_is_never_overwritten(tmp_path, script, argv):
    done, table = _install(tmp_path, script, 'echo "crontab: cannot open: Permission denied" >&2; exit 1', *argv)
    assert done.returncode != 0
    assert not table.exists()


@pytest.mark.parametrize("script", CRON_INSTALLERS)
def test_other_cron_lines_survive_and_a_second_install_adds_nothing(tmp_path, script):
    (tmp_path / "table").write_text("# note\n5 * * * * other job\n")
    for _ in range(2):
        done, table = _install(tmp_path, script, 'cat "TABLE"')
        assert done.returncode == 0, done.stderr
    lines = table.read_text().splitlines()
    assert lines[:2] == ["# note", "5 * * * * other job"] and len([line for line in lines if line]) == 3
    done, table = _install(tmp_path, script, 'cat "TABLE"', "--remove")
    assert [line for line in table.read_text().splitlines() if line] == ["# note", "5 * * * * other job"]


@pytest.mark.parametrize("script", CRON_INSTALLERS)
def test_a_user_with_no_crontab_yet_gets_one(tmp_path, script):
    done, table = _install(tmp_path, script, 'echo "no crontab for athena" >&2; exit 1')
    assert done.returncode == 0, done.stderr
    assert len(table.read_text().split("\n")) >= 1 and "scripts/" in table.read_text()


def test_the_cron_runs_the_sweep_once_a_day():
    text = (ROOT / "scripts" / "install_park_stale_tickets_cron.sh").read_text()
    assert "scripts/park_stale_tickets.py" in text
    assert 'LINE="41 13 * * * ' in text
