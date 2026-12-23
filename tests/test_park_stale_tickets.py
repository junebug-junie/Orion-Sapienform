"""The daily sweep closes only what Juniper agreed to close."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.consult import ticket

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("park_stale_tickets", ROOT / "scripts" / "park_stale_tickets.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)


def _issue(number=1, *, days=20, labels=("follow-up",), body="", state="OPEN", prs=()):
    return {
        "number": number, "title": f"t{number}", "body": body, "state": state,
        "updatedAt": (NOW - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels": {"nodes": [{"name": name} for name in labels]},
        "closedByPullRequestsReferences": {"nodes": [{"state": s} for s in prs]},
    }


class FakeGitHub:
    """Answers the script's reads from `issues` and records every write."""

    def __init__(self, issues, *, page=50, labels=(*mod.SPARED_LABELS, mod.PARKED), fail_on=None):
        self.issues = sorted(issues, key=lambda i: i["updatedAt"])
        self.page, self.labels, self.fail_on, self.writes, self.lists = page, set(labels), fail_on, [], 0

    def __call__(self, args, stdin=None):
        if args[1] != "graphql":
            number = int(args[3].split("/issues/")[1].split("/")[0])
            if number == self.fail_on:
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


def _run(monkeypatch, github, *argv):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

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
    github = FakeGitHub([_issue(5, days=30), _issue(6)], fail_on=5)
    assert _run(monkeypatch, github) == 1
    assert {n for _, n, _ in github.writes} == {6}


def test_one_run_is_capped(monkeypatch, capsys):
    github = FakeGitHub([_issue(n) for n in range(1, mod.MAX_PER_RUN + 4)])
    assert _run(monkeypatch, github) == 0
    assert sum(verb == "PATCH" for verb, _, _ in github.writes) == mod.MAX_PER_RUN
    assert "left_for_tomorrow=3" in capsys.readouterr().out


def test_the_cron_runs_the_sweep_once_a_day():
    text = (ROOT / "scripts" / "install_park_stale_tickets_cron.sh").read_text()
    assert "scripts/park_stale_tickets.py" in text
    assert 'LINE="41 13 * * * ' in text
