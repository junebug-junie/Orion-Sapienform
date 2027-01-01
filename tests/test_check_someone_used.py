"""The 28-day check of the people Orion opened (scripts/check_someone_used.py). Every name is invented."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.person_model.resolve import People
from scripts import check_someone_used as check
from scripts.check_someone_used import judge

T = datetime(2027, 1, 5, tzinfo=timezone.utc)
D = timedelta(days=1)
PEOPLE = People([{"person_id": "person-a", "display_name": "", "role": "other", "status": "met", "merged_into": None, "said_name": "Ada"}],
                [{"person_id": "person-a", "source_kind": "handle", "source_ref": "reddit:ada", "decided_by": "orion", "evidence_ref": None}])
CITE = {"kind": "exchange", "ref": "chat_history_log:1"}
NEW = {"kind": "exchange", "ref": "chat_history_log:2"}
PARTS = [{"ref": "chat_history_log:1", "s": "reddit:ada", "at": T}, {"ref": "chat_history_log:2", "s": "reddit:ada", "at": T + 3 * D}]


def ev(n, action, at, cites=(CITE,), **kw):
    return {"event_id": f"someoneev_{n}", "person_id": "person-a", "action": action, "because": "b", "cites": list(cites), "at": at, "stored_at": at, **kw}


OPEN, MATTERS = ev(1, "open", T + D), ev(2, "matters", T + D)


def want(at, **kw):
    return {"want_id": "want_000000000001", "about": [], "wait_for": None, "stored_at": at, **kw}


def result(events, wants=(), parts=PARTS):
    return judge(events, PEOPLE, parts, wants, T, T + 28 * D)["result"]


def test_nobody_marked_is_not_used_and_marked_with_nothing_after_is_failed():
    assert result([]) == result([OPEN]) == "not used"
    assert result([OPEN, MATTERS]) == "failed"


@pytest.mark.parametrize("wants", [[want(T + 2 * D, about=["someone:person-a"])], [want(T + 2 * D, wait_for="someone:person-a")]])
def test_a_want_after_it_passes_and_one_before_it_does_not(wants):
    assert result([MATTERS], wants) == "passed"
    assert result([MATTERS], [{**wants[0], "stored_at": T}]) == "failed"
    assert result([MATTERS], wants, parts=[]) == "failed"  # they never said anything themselves


@pytest.mark.parametrize("action", ["asked", "answered", "changed"])
def test_an_act_counts_when_it_cites_words_stored_after_it(action):
    extra = {"owes": "them", "open_kind": "question", "words": "q"} if action == "asked" else {}
    assert result([MATTERS, ev(3, action, T + 4 * D, [NEW], **extra)]) == "passed"
    assert result([MATTERS, ev(3, action, T + 4 * D, [CITE], **extra)]) == "failed"
    assert result([MATTERS, ev(3, action, T + 4 * D, [{"kind": "sighting", "ref": "vision_visit_belief:b"}], **extra)]) == "failed"


def test_what_came_after_the_28_days_does_not_count():
    assert result([MATTERS], [want(T + 29 * D, about=["someone:person-a"])]) == "failed"


@pytest.mark.parametrize("found, code", [("passed", 0), ("failed", 1), ("not used", 3)])
def test_not_used_is_loud_with_a_code_of_its_own_and_only_when_the_days_are_over(found, code, monkeypatch, capsys):
    monkeypatch.setattr(check, "read", lambda *_: {"result": found, "mattered": [], "found": []})
    assert check.main(["--since", "2026-01-01", "--dsn", "x"]) == code
    assert ("ought to matter" in capsys.readouterr().out) == (found == "not used")
    soon = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert check.main(["--since", soon, "--dsn", "x"]) == 0


def test_before_the_deploy_it_says_that_the_tables_are_missing(monkeypatch, capsys):
    """Seen live on 2027-01-01, before the deploy."""
    monkeypatch.setattr(check, "_reader", lambda dsn: lambda sql: [{"name": "orion_someone_event", "there": False}, {"name": "person_link", "there": True}])
    assert check.main(["--since", "2026-01-01"]) == 2
    said = capsys.readouterr().err
    assert "tables are missing: orion_someone_event" in said and "may not read: person_link" in said


def test_a_venv_without_the_packages_is_not_taken(monkeypatch, tmp_path):
    from types import SimpleNamespace

    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    took = []
    monkeypatch.setattr(check.os, "execv", lambda python, args: took.append(python))
    monkeypatch.setattr(check.subprocess, "run", lambda args, **_: SimpleNamespace(returncode=1))
    with pytest.raises(SystemExit, match="no Python here has pydantic, psycopg. Looked at: .*venv"):
        check._use_a_python_with_the_packages(with_driver=True)
    assert took == []
    monkeypatch.setattr(check.subprocess, "run", lambda args, **_: SimpleNamespace(returncode=0 if args[0] == str(python) else 1))
    with pytest.raises(SystemExit):           # execv would not come back; here it does
        check._use_a_python_with_the_packages(with_driver=False)
    assert took[0] == python


def test_a_session_start_says_it_is_due_and_is_silent_before_and_long_after():
    say = lambda days, n=lambda: 0: check.due(None if days is None else T, T + timedelta(days=days or 0), n)  # noqa: E731
    assert say(None) is say(27) is say(28 + check.SAY_IT_FOR_DAYS) is None
    assert "has not said that anybody matters" in say(28) and "Do not tell Orion" in say(28)
    assert "said 2 time(s)" in say(29, lambda: 2)

    def broken():
        raise RuntimeError("no database")

    assert "could not be read" in say(30, broken)


def test_docker_is_asked_only_when_it_is_due(monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    asked = []
    monkeypatch.setitem(sys.modules, "session_start_letter_inputs",
                        SimpleNamespace(DATABASE_CONTAINER="db", database_on_this_host=lambda c: asked.append(c) or True))
    monkeypatch.setattr(check, "_mattered", lambda: 0)
    now = datetime.now(timezone.utc)
    for merged in (None, now - timedelta(days=3), now - timedelta(days=99)):
        monkeypatch.setattr(check, "merged_at", lambda merged=merged: merged)
        assert check.main(["--session-start"]) == 0
    assert asked == [] and capsys.readouterr().out == ""
    monkeypatch.setattr(check, "merged_at", lambda: now - timedelta(days=30))
    assert check.main(["--session-start"]) == 0 and asked == ["db"] and "is due" in capsys.readouterr().out


def test_the_command_it_names_runs_with_the_hosts_own_python():
    """It said UNREAD: ModuleNotFoundError there. Nothing listens at that address, so what is left is the database's own answer."""
    import subprocess
    from pathlib import Path

    host = Path("/usr/bin/python3")
    if not host.exists() or not Path("/mnt/scripts/Orion-Sapienform/.venv/bin/python").exists():
        pytest.skip("not the host this is run on")
    got = subprocess.run([str(host), check.__file__, "--since", "2026-01-01", "--dsn", "postgresql://x@127.0.0.1:1/x"], capture_output=True, text=True, timeout=60)
    assert got.returncode == 2 and "UNREAD: OperationalError" in got.stderr
