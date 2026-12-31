"""Orion's projects card: the two routes against a fake asyncpg pool and real project folders, and the card in node.

The node driver renders the route's own output, so the server shape and the page agree. The queries themselves run
against a real Postgres in test_projects_routes_pg.py. Made-up projects only.
"""
from __future__ import annotations

import asyncio
import json
import re
import os
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.prime.project_concerns import concern_id_for  # noqa: E402
from scripts import projects_routes as pr  # noqa: E402

JS = HUB_ROOT / "static" / "js" / "projects.js"
NOW = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc)
PID, OLD_PID = "proj_111111111111", "proj_222222222222"
RUN, TURN = "intention-" + "a" * 16, "turn-a"
HOSTILE = '<img src=x onerror="alert(1)">'


def _project(**over):
    return {"project_id": PID, "title": "Ridge", "why": "map the ridge well", "status": "active", "workdir": "",
            "opened_at": "2026-12-08T16:00:00+00:00", "closed_at": None, **over}


def _step(**over):
    return {"step_id": "step_1", "project_id": PID, "correlation_id": "corr-1", "produced": 1, "artifact": "b" * 40,
            "note": "commit: \"one\"", "closed_at": "2026-12-15T07:56:46+00:00", "n_all": 1, "n_produced": 1,
            "plan_updated": True, "review_verdict": None, "review_quote": None, "review_refused": None, **over}


def _run(**over):
    return {"run_id": RUN, "control": None, "terminal": None, "created_at": NOW - timedelta(minutes=12),
            "updated_at": NOW, "correlation_id": "corr-2", "quote_ref": "orion_project:" + PID, "head_before": None,
            "head_before_ok": None, "timeout_sec": "3600.0", "last_event": "run.started",
            "last_event_at": NOW - timedelta(minutes=9), "error": None, "started_at": NOW - timedelta(minutes=9),
            "turn_id": TURN, **over}


def _prime(**over):
    return {"ok": True, "held": {}, "waiting": {}, "open": [], "done": [], **over}


def _held(**over):
    return {PID: {"id": "c1", "at": "2026-12-16T00:01:00+00:00", "graded": None, **over}}


def _line(steps=(), runs=(), prime=None, folder_problem=None, steps_on=True, project=None):
    return pr.state_line(project or _project(), steps=None if steps is None else list(steps),
                         runs=None if runs is None else list(runs), prime=prime or _prime(),
                         folder_problem=folder_problem, now=NOW, steps_on=steps_on)


# --- what is happening now ----------------------------------------------------------------------


def test_a_running_step_says_since_when_even_if_one_closed_today():
    got = _line(steps=[_step(closed_at=NOW.isoformat())], runs=[_run()])
    assert got["code"] == "running" and got["text"] == "A step is running since 2026-12-16 19:51 UTC."
    moved = _line(runs=[_run(last_move_at=NOW - timedelta(minutes=1))])["text"]
    assert moved.endswith("The last thing recorded from it was at 2026-12-16 19:59 UTC.")


def test_a_step_past_its_time_limit_is_stuck_not_running():
    got = _line(runs=[_run(started_at=NOW - timedelta(minutes=61))])
    assert got["code"] == "stuck" and "longer than its limit of 60 minutes" in got["text"]
    assert _line(runs=[_run(timeout_sec="abc")])["code"] == "running"


def test_a_paused_run_is_neither_running_nor_stuck():
    got = _line(runs=[_run(control="paused", started_at=NOW - timedelta(hours=5))])
    assert got["code"] == "held_up" and got["text"].endswith("It is paused.")
    assert _line(runs=[_run(control="cancelled")])["text"].endswith("It was cancelled and is closing.")


@pytest.mark.parametrize("event, started, code, words", [
    ("run.waiting_resource", None, "queued", "It waits for a free GPU."),
    ("run.accepted", None, "queued", "It has not started yet."),
    ("run.waiting_resource", NOW - timedelta(hours=3), "queued", "did not finish; it waits to go on"),
    ("run.retrying", NOW - timedelta(minutes=2), "retrying", "One try failed, and it will try again."),
    ("run.running", NOW - timedelta(minutes=9), "finishing", "A step's work is done"),
    (None, None, "queued", "It has not started yet."),
])
def test_an_open_run_that_is_not_working_says_why(event, started, code, words):
    got = _line(runs=[_run(last_event=event, started_at=started)])
    assert got["code"] == code and words in got["text"]


@pytest.mark.parametrize("event", ["run.preempted", "run.waiting_resource"])
@pytest.mark.parametrize("started", [None, NOW - timedelta(minutes=9)])
def test_a_run_paused_for_an_urgent_one_says_so(event, started):
    got = _line(runs=[_run(last_event=event, started_at=started, preempted_at=NOW - timedelta(minutes=2))])
    assert got["code"] == "queued"
    assert "It was paused at 2026-12-16 19:58 UTC for a more urgent run, and has waited for a GPU since then." in got["text"]


def test_an_old_pause_is_not_told_once_the_run_started_again():
    old = NOW - timedelta(minutes=20)
    assert _line(runs=[_run(preempted_at=old)])["code"] == "running"
    later_wait = _line(runs=[_run(last_event="run.waiting_resource", preempted_at=old)])["text"]
    assert "urgent" not in later_wait and "did not finish; it waits to go on" in later_wait


def test_a_step_closed_today_names_when_the_next_can_start():
    got = _line(steps=[_step(correlation_id="corr-2", closed_at="2026-12-16T07:00:00+00:00")],
                runs=[_run(terminal="completed", last_event="run.completed")], prime=_prime(held=_held()))
    assert got["code"] == "done_today"
    assert got["text"] == "A step was already closed today, at 2026-12-16 07:00 UTC. The next one can start after 00:00 UTC at the earliest."


def test_a_step_closed_yesterday_waits_for_orion():
    got = _line(steps=[_step()], runs=[_run(correlation_id="corr-1", terminal="completed")],
                prime=_prime(held=_held()))
    assert got["code"] == "waiting"
    assert got["text"] == ("Waiting for Orion to take the next step. It is one of their open concerns since "
                           "2026-12-16 00:01 UTC.")
    assert "free place" in _line(prime=_prime(waiting=_held()))["text"]


@pytest.mark.parametrize("held, done", [(dict(graded="settled"), []), ({}, [{"concern_id": "c1", "outcome": "not_carried"}])])
def test_a_concern_that_was_already_used_is_not_waiting_for_orion(held, done):
    # Prime refuses to take such a concern on, and opens no new one while it is on the list.
    got = _line(steps=[_step()], runs=[_run(correlation_id="corr-1", terminal="completed")],
                prime=_prime(held=_held(**held), done=done))
    assert got["code"] == "resting" and "Waiting" not in got["text"]


def test_a_failed_run_today_is_stuck_with_its_reason_and_yesterdays_is_still_said():
    failed = _run(terminal="failed", last_event="run.failed", error="HarnessStepFailed: empty reply.")
    got = _line(runs=[failed])
    assert got["code"] == "stuck" and "ended failed at 2026-12-16 19:51 UTC (HarnessStepFailed: empty reply)" in got["text"]
    older = {**failed, "last_event_at": NOW - timedelta(days=2)}
    got = _line(runs=[older], prime=_prime(held=_held()))
    assert got["code"] == "waiting" and "Before that, the last try ended failed" in got["text"]


def test_a_finished_run_with_no_step_row_is_closing_then_stuck():
    done = _run(terminal="completed", last_event="run.completed")
    assert _line(runs=[done])["code"] == "finishing"
    got = _line(runs=[{**done, "last_event_at": NOW - timedelta(hours=2)}])
    assert got["code"] == "stuck" and "its result was never recorded" in got["text"]
    note = {"run_id": RUN, "note": "folder unread", "concern_id": "x", "outcome": "not_carried"}
    noted = _line(runs=[done], prime=_prime(done=[note]))
    assert noted["code"] == "stuck" and "(folder unread)" in noted["text"]
    assert _line(runs=[done], prime=_prime(done=[{**note, "outcome": "carried"}]))["code"] == "finishing"
    # Prime still tries to record it, on any later day: nothing new can start, so the card is not idle.
    held = {"run_id": RUN, "event_ref": "project:" + PID, "deliver_detail": "HTTP 500"}
    for hours, code, words in ((0, "finishing", "not recorded yet (HTTP 500)"), (2, "stuck", "could not be recorded (HTTP 500)"),
                               (72, "stuck", "could not be recorded (HTTP 500)")):
        got = _line(runs=[{**done, "last_event_at": NOW - timedelta(hours=hours)}], prime=_prime(open=[held]))
        assert got["code"] == code and words in got["text"]
    # The steps table could not be read: never claim that a step was not recorded.
    assert "never recorded" not in _line(steps=None, runs=[{**done, "last_event_at": NOW - timedelta(hours=2)}])["text"]


def test_a_refused_order_is_stuck_and_one_not_answered_yet_is_queued():
    order = {"event_ref": "project:" + PID, "run_id": RUN, "taken_at": NOW.isoformat(), "order_status": "refused",
             "order_detail": "no workdir"}
    got = _line(prime=_prime(open=[order]))
    assert got["code"] == "stuck" and "the order was refused: no workdir" in got["text"]
    assert _line(prime=_prime(open=[{**order, "order_status": None}]))["code"] == "queued"
    later = {**order, "order_status": None, "not_before": (NOW + timedelta(hours=2)).isoformat()}
    assert "They chose to start it after 2026-12-16 22:00 UTC." in _line(prime=_prime(open=[later]))["text"]
    assert _line(prime=_prime(open=[{**order, "event_ref": "project:" + OLD_PID}]))["code"] == "idle"


def test_a_try_that_ended_today_without_a_run_is_stuck():
    mine = concern_id_for(PID, NOW, set())
    done = {"concern_id": mine, "run_id": None, "outcome": "not_carried", "note": "Hub refused", "closed_at": NOW.isoformat()}
    got = _line(prime=_prime(done=[done]))
    assert got["code"] == "stuck" and "(Hub refused)" in got["text"]
    # Orion's no is an answer, not a fault.
    let_go = _line(prime=_prime(done=[{**done, "outcome": "let_go", "note": "let go: I would rather rest"}]))
    assert let_go["code"] == "let_go" and "Stuck" not in let_go["text"] and "I would rather rest" in let_go["text"]
    other = {**done, "concern_id": concern_id_for(OLD_PID, NOW, set())}
    assert _line(prime=_prime(done=[other]))["code"] == "idle"


def test_folder_switch_unknown_attention_and_closed():
    assert _line(folder_problem="its folder is missing")["text"] == "Stuck: its folder is missing."
    assert "switched off" in _line(steps_on=False)["text"]
    assert _line(prime=_prime(ok=False))["code"] == "unknown"  # never "idle" from a failed read
    order = {"event_ref": "project:" + PID, "run_id": RUN, "order_status": "submitted"}
    for prime in (_prime(), _prime(open=[order]), _prime(held=_held())):  # nothing is claimed without the run tables
        assert _line(runs=None, prime=prime)["code"] == "unknown"
    assert _line(project=_project(status="closed", closed_at=NOW.isoformat()), runs=[])["code"] == "closed"


@pytest.mark.parametrize("text, micros", [("20:00:00.14+00:00", 140000), ("20:00:00Z", 0), ("20:00:00.1234567Z", 123456)])
def test_times_with_any_number_of_decimals_are_read(text, micros):
    assert pr._dt("2026-12-16T" + text) == NOW.replace(microsecond=micros)  # Python 3.10 refuses these as they are


def test_prime_state_is_read_loosely_and_an_old_or_broken_one_is_unknown():
    state = json.dumps({"concerns": [{"event_ref": "project:" + PID, "opened_at": "2026-12-16T00:01:00Z",
                                      "graded": "settled"},
                                     {"event_ref": "turn:x"}], "waiting": [], "a_newer_key": 1})
    view = json.dumps({"as_of": NOW.isoformat()})
    intentions = json.dumps({"open": [{"source": "turn_promise"}, {"source": "project_step"}], "done": []})
    got = pr.parse_prime(state, view, intentions, NOW)
    assert got["ok"] and list(got["held"]) == [PID] and len(got["open"]) == 1
    assert got["held"][PID]["graded"] == "settled"
    assert pr.parse_prime(state, view, None, NOW)["ok"]
    for bad in ((None, view, None), (state, None, None), (state, view, "{"), ("[]", view, None),
                (state, json.dumps({"as_of": (NOW - timedelta(hours=1)).isoformat()}), None)):
        assert pr.parse_prime(*bad, NOW) == {"ok": False, "held": {}, "waiting": {}, "open": [], "done": []}


@pytest.mark.parametrize("plan, want", [
    ("# Why\nx\n\n## Next step\n\nAdd the owl lane.\n\n- with a test\n\n## Open questions\nnone", "Add the owl lane.\n\n- with a test"),
    ("**Next step:** add sound\n\n**Open questions:** none", "add sound"),
    ("3. Next steps:\n- one\n- two\n\nlater text", "- one\n- two"),
    ("Next steps are hard to choose.\nwords", None),
    ("# What is done\nall", None),
    ("## Next step\n## Open questions\nx", None),
    ("## Next step\n### 1. Add the owl\nsoon\n## Done\nx", "### 1. Add the owl\nsoon"),
    ("## Next step\n**Add the owl lane.**\n\n## Done", "**Add the owl lane.**"),
    ("**Next step**\n**Add the owl lane.**\n\n**Done**\nx", "**Add the owl lane.**"),
])
def test_the_next_step_comes_from_the_plans_own_heading(plan, want):
    assert pr.next_step_of(plan) == want


# --- the list route on real folders -------------------------------------------------------------


class FakeConn:
    def __init__(self, db):
        self.db = db

    async def fetch(self, sql, *args):
        from asyncpg.exceptions import UndefinedTableError

        self.db.calls.append((sql, args))
        if self.db.broken:
            raise ConnectionError("connection dropped")
        name = {pr._PROJECTS_SQL: "projects", pr._STEPS_SQL: "steps", pr._RUNS_SQL: "runs", pr._RUN_SQL: "run",
                pr._TURNS_SQL: "turns", pr._TURN_STEPS_SQL: "turn_steps", pr._REPLY_SQL: "reply",
                pr._LAST_MOVE_SQL: "last_move"}[sql]
        if name in self.db.missing:
            raise UndefinedTableError("does not exist")
        rows = self.db.rows.get(name, [])
        return [{"row": json.dumps(r)} for r in rows] if name in ("projects", "steps") else rows

    async def fetchval(self, sql, *args):
        assert sql == pr._TURN_COUNT_SQL
        return self.db.rows.get("turn_count", 0)


def _request(missing=(), broken=False, **rows):
    db = SimpleNamespace(rows=rows, missing=missing, broken=broken, calls=[])

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield FakeConn(db)

    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(memory_pg_pool=Pool())))


def _git(folder, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", *args], cwd=folder, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _commit(folder, subject, **files):
    for name, text in files.items():
        (folder / name).write_text(text)
    _git(folder, "add", "-A")
    _git(folder, "commit", "-q", "-m", subject)
    return _git(folder, "rev-parse", "HEAD")


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_PROJECTS_ROOT", str(tmp_path / "projects"))
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "true")

    async def prime(_now):
        return _prime()

    monkeypatch.setattr(pr, "_read_prime", prime)
    monkeypatch.setattr(pr, "_now", lambda: NOW)
    folder = tmp_path / "projects" / PID
    folder.mkdir(parents=True)
    _git(folder, "init", "-q")
    return folder


def _list(**kw):
    return json.loads(json.dumps(asyncio.run(pr.list_projects(_request(**kw)))))


def test_a_card_holds_the_plan_the_commit_the_files_and_the_review(root, monkeypatch):
    before = _commit(root, "start", README="a")
    after = _commit(root, HOSTILE, README="b", **{"PLAN.md": "## Next step\nadd the owl lane"})

    def no_process(*_a, **_k):
        raise AssertionError("a process was started")

    monkeypatch.setattr(subprocess, "Popen", no_process)
    steps = [_step(artifact=after, n_all=7, n_produced=6),
             _step(step_id="step_0", correlation_id="corr-0", produced=0, artifact=None, note="no lasting trace",
                   review_verdict="drifted", review_quote="map the ridge well", closed_at="2026-12-14T01:00:00+00:00")]
    body = _list(projects=[_project(workdir=str(root))], steps=steps,
                 runs=[_run(terminal="completed", correlation_id="corr-1", head_before=before, head_before_ok="true")])
    (card,) = body["projects"]
    assert body["ok"] and body["active"] == 1 and body["notes"] == [] and body["steps_cap"] == pr.MAX_STEPS
    assert (card["step_count"], card["produced_count"]) == (7, 6)
    assert datetime.fromisoformat(card["plan"].pop("changed_at")).year >= 2026
    assert card["plan"] == {"status": "ok", "next_step": "add the owl lane", "text": "## Next step\nadd the owl lane"}
    first, second = card["steps"]
    assert first["commit_subject"] == HOSTILE and first["files"] == ["PLAN.md", "README"]
    assert (first["turn_link"], first["run_id"]) == ("linked", RUN)
    assert (second["turn_link"], second["run_id"], second["produced"]) == ("none", None, False)
    assert card["review"] == {"verdict": "drifted", "quote": "map the ridge well", "at": "2026-12-14T01:00:00+00:00"}


def test_a_step_row_decides_which_project_its_run_belongs_to(root, caplog):
    # The run's own quote_ref names another project. State and turn must still come from the same run.
    other = "orion_project:proj_222222222222"
    two = [_project(workdir=str(root)), _project(project_id="proj_222222222222", workdir=str(root))]
    mine, theirs = _list(projects=two, steps=[_step(correlation_id="corr-2")], runs=[_run(quote_ref=other)])["projects"]
    assert mine["open_run"]["run_id"] == mine["steps"][0]["run_id"] == RUN and theirs["open_run"] is None
    assert "projects_run_project_mismatch" in caplog.text


def test_an_open_run_is_checked_against_the_folder_it_works_in(root, caplog):
    other = "proj_222222222222"
    one = [_project(workdir=str(root))]
    body = _list(projects=one, runs=[_run(workdir=str(root))])
    assert body["projects"][0]["open_run"] and body["notes"] == [] and "mismatch" not in caplog.text
    # No quote_ref: the folder still puts it on its own card.
    assert _list(projects=one, runs=[_run(quote_ref=None, workdir=str(root))])["projects"][0]["open_run"]
    assert "projects_run_project_mismatch" in caplog.text
    caplog.clear()
    body = _list(projects=one, runs=[_run(quote_ref="orion_project:" + other, workdir=str(root))])
    assert "projects_run_project_mismatch" in caplog.text
    assert body["projects"][0]["open_run"] is None and body["notes"] == ["open_run_without_project"]


def test_a_cut_list_of_runs_makes_a_missing_run_unknown_not_none(root, monkeypatch):
    def card():
        return _list(projects=[_project(workdir=str(root))], steps=[_step()],
                     runs=[_run(terminal="completed")])["projects"][0]

    assert (card()["steps"][0]["turn_link"], card()["unclosed_known"]) == ("none", True)
    monkeypatch.setattr(pr, "MAX_RUNS", 1)
    assert (card()["steps"][0]["turn_link"], card()["unclosed_known"]) == ("unknown", False)


def test_a_project_no_turn_opened_is_told_apart(root):
    seen = [_list(projects=[_project(workdir=str(root), **over)])["projects"][0]["opened_in_turn"]
            for over in ({"opened_corr": "turn-1"}, {"opened_corr": ""}, {})]
    assert seen == [True, False, None]


def test_files_are_unknown_when_the_head_before_the_step_was_not_read(root):
    after = _commit(root, "one", README="a")
    for ok, files in (("true", ["README"]), ("false", None), (None, None)):
        body = _list(projects=[_project(workdir=str(root))], steps=[_step(artifact=after)],
                     runs=[_run(terminal="completed", correlation_id="corr-1", head_before=None, head_before_ok=ok)])
        assert body["projects"][0]["steps"][0]["files"] == files


def test_columns_before_migration_v5_and_a_folder_without_git_start_no_process(root, monkeypatch):
    shutil.rmtree(root / ".git")
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **_k: started.append(a) or 1 / 0)
    old = {k: v for k, v in _step().items() if not k.startswith(("plan_", "review_"))}
    (card,) = _list(projects=[_project(workdir=str(root))], steps=[old], runs=[_run(correlation_id="corr-1", terminal="completed")])["projects"]
    step = card["steps"][0]
    assert step["plan_updated"] is None and card["review"] is None
    assert step["commit_subject"] is None and step["files"] is None
    assert card["plan"]["status"] == "missing" and started == []


def test_missing_folder_folder_outside_the_root_and_unreadable_plan(root, tmp_path):
    (root / "PLAN.md").symlink_to("/etc/passwd")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    link = tmp_path / "projects" / "link"
    link.symlink_to(outside)
    for folder, problem, plan in ((root, None, "unread"), (root.parent / "gone", "its folder is missing", None),
                                  (outside, "its folder is outside the projects folder", None),
                                  (link, "its folder is outside the projects folder", None)):
        (card,) = _list(projects=[_project(workdir=str(folder))])["projects"]
        assert card["folder_problem"] == problem and (card["plan"] or {}).get("status") == plan
        assert (card["plan"] or {}).get("text") is None
        assert (card["state"]["code"] == "stuck") == bool(problem)


def test_missing_tables_are_said_never_an_empty_all_clear(root):
    body = _list(missing=("projects",))
    assert (body["projects"], body["notes"]) == ([], ["orion_project_unavailable"])
    body = _list(projects=[_project(workdir=str(root))], missing=("steps", "runs"))
    (card,) = body["projects"]
    assert body["notes"] == ["orion_project_step_unavailable", "durable_runs_unavailable"]
    assert card["step_count"] is None and card["steps"] == [] and card["unclosed_runs"] == []
    body = _list(projects=[_project(workdir=str(root))], steps=[_step()], missing=("runs",))
    assert body["projects"][0]["steps"][0]["turn_link"] == "unknown"


def test_a_dropped_connection_and_no_pool_are_503(root):
    for req in (_request(broken=True), SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))):
        for call in (lambda: pr.list_projects(req), lambda: pr.project_run(RUN, req)):
            with pytest.raises(HTTPException) as err:
                asyncio.run(call())
            assert err.value.status_code == 503


def test_an_ended_try_without_a_step_row_is_listed(root):
    failed = _run(terminal="failed", last_event="run.failed", error="boom", correlation_id="corr-9")
    kw = dict(projects=[_project(workdir=str(root))], runs=[failed])
    (card,) = _list(steps=[_step()], **kw)["projects"]
    assert [(r["run_id"], r["ended"], r["error"]) for r in card["unclosed_runs"]] == [(RUN, "failed", "boom")]
    assert card["unclosed_known"] is True
    (card,) = _list(steps=[_step(n_all=99)], **kw)["projects"]
    assert (card["unclosed_runs"], card["unclosed_known"]) == ([], False)  # its step may be in the cut part
    closing = {**failed, "terminal": "completed", "last_event": "run.completed"}  # the normal minute before delivery
    (card,) = _list(steps=[_step()], projects=kw["projects"], runs=[closing])["projects"]
    assert card["unclosed_runs"] == [] and card["state"]["code"] == "finishing"


# --- one step's turn ----------------------------------------------------------------------------


def _turn_row(i, kind, summary):
    return {"step_index": i, "kind": kind, "summary": summary, "recorded_at": NOW + timedelta(seconds=i),
            "readable": 5, "recorded": 9}


TURN_ROWS = [  # newest first, as the query returns them
    _turn_row(8, "user", "[8] user: tool_result [error] (26 chars): Exit code 1\n" + HOSTILE),
    _turn_row(6, "Bash", "[6] assistant: tool_use Bash(command=<max-depth>, description=look)"),
    _turn_row(5, "user", "[5] user: Output limit hit. Go on: no recap. ⚠ context critical (90000 chars, 80% fill)"),
    _turn_row(4, "assistant", "[4] assistant: I will look: first the folder. ⚠ context risk (8039 chars, 9% fill)"),
]
RUN_ROW = {"run_id": RUN, "terminal": "completed", "created_at": NOW, "correlation_id": "corr-1"}
REPLY = {"text": "Step taken. " + HOSTILE, "chars": 9000, "updated_at": datetime(2026, 12, 16, 20, 1)}


def _turn(**kw):
    kw = {"run": [RUN_ROW], "turns": [{"turn_id": TURN, "started_at": NOW}], "turn_steps": TURN_ROWS, "reply": [REPLY], **kw}
    return json.loads(json.dumps(asyncio.run(pr.project_run(RUN, _request(**kw)))))


def test_a_turn_shows_its_steps_in_order_and_orions_reply():
    body = _turn()
    (turn,) = body["turns"]
    assert [s["index"] for s in turn["steps"]] == [4, 5, 6, 8]
    assert [s["what"] for s in turn["steps"]] == ["said", "told", "tool", "answer"]
    assert turn["steps"][0]["text"] == "I will look: first the folder."
    assert turn["steps"][1]["text"] == "Output limit hit. Go on: no recap."
    assert turn["steps"][2]["text"] == "Bash(command=(not recorded), description=look)"  # issue #5239
    assert (turn["steps"][3]["error"], turn["steps"][3]["chars"]) == (True, 26)
    assert (turn["recorded"], turn["readable"]) == (9, 5)
    assert turn["reply"]["text"].startswith("Step taken.") and turn["reply"]["at"] == "2026-12-16T20:01:00+00:00"
    assert {k for k in body if k.endswith("_cap")} == {"turns_cap", "steps_cap", "step_chars_cap", "reply_chars_cap"}


def test_a_turn_with_no_rows_a_run_with_no_turn_and_missing_tables():
    (turn,) = _turn(turn_steps=[], reply=[])["turns"]
    assert (turn["recorded"], turn["steps"], turn["reply"]) == (0, [], None)
    (turn,) = _turn(turn_steps=[], turn_count=4)["turns"]
    assert (turn["recorded"], turn["readable"]) == (4, 0)
    assert _turn(turns=[])["turns"] == []
    body = _turn(missing=("turn_steps", "reply"))
    assert body["notes"] == ["harness_turn_trace_unavailable", "orion_turn_step_unavailable"]
    assert body["turns"][0]["recorded"] is None
    assert _turn(missing=("run", "turns"))["notes"] == ["durable_runs_unavailable"]
    many = [{"turn_id": f"t{i}", "started_at": NOW} for i in range(pr.MAX_TURNS + 1)]
    body = _turn(turns=many)
    assert body["more_turns"] is True and len(body["turns"]) == pr.MAX_TURNS


@pytest.mark.parametrize("run_id", ["intention-x", "pr-field-note-5234", RUN + "\n", "' OR 1=1"])
def test_only_a_project_run_can_be_opened(run_id):
    with pytest.raises(HTTPException) as err:
        asyncio.run(pr.project_run(run_id, _request(run=[RUN_ROW])))
    assert err.value.status_code == 404
    with pytest.raises(HTTPException) as err:  # a well-formed id of a run that is not a project step
        asyncio.run(pr.project_run(RUN, _request(run=[])))
    assert err.value.status_code == 404


# --- wiring and the page ------------------------------------------------------------------------


def test_routes_are_mounted_and_read_only():
    main = (HUB_ROOT / "scripts" / "main.py").read_text()
    assert "from scripts.projects_routes import router as projects_router" in main
    assert "app.include_router(projects_router)" in main
    assert {r.path for r in pr.router.routes} == {"/api/projects", "/api/projects/runs/{run_id}"}
    assert {m for r in pr.router.routes for m in r.methods} == {"GET"}


def test_template_puts_the_card_between_memory_pages_and_wants():
    html = (HUB_ROOT / "templates" / "index.html").read_text()
    assert html.index('id="memoryPagesCard"') < html.index('id="projectsCard"') < html.index('id="wantsCard"')
    assert html.count('id="projectsCard"') == 1
    assert html.index('id="projectsStatus"') < html.index('id="projectsList"')
    assert '<script src="/static/js/projects.js?v={{HUB_UI_ASSET_VERSION}}" defer></script>' in html
    assert ".innerHTML" not in JS.read_text()


def test_the_page_renders_the_routes_own_output(root):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    before = _commit(root, "start", README="a")
    after = _commit(root, HOSTILE, README="b", **{"PLAN.md": "## Next step\nadd the owl lane"})
    body = _list(projects=[_project(workdir=str(root), title=HOSTILE),
                           _project(project_id=OLD_PID, title="Old one", status="closed", closed_at="2026-12-09T00:00:00+00:00")],
                 steps=[_step(artifact=after)],
                 runs=[_run(), _run(run_id="intention-" + "b" * 16, terminal="completed", correlation_id="corr-1",
                                    head_before=before)])
    driver = """
const {page, textOf, openKey, tick} = require(__DOM__);
(async () => {
  const p = page({"/api/projects": __LIST__, "/api/projects/runs/intention-bbbbbbbbbbbbbbbb": __TURN__});
  require(__JS__).mount(p.doc, p.fetchFn);
  await tick();
  const closed = textOf(p.list);
  openKey(p.list, "project:proj_111111111111"); openKey(p.list, "step:step_1");
  await tick();
  process.stdout.write(JSON.stringify({status: textOf(p.status), closed, open: textOf(p.list), urls: p.urls}));
})().catch(e => { console.error(e); process.exit(1); });
"""
    for k, v in (("__LIST__", body), ("__TURN__", _turn()), ("__JS__", str(JS)),
                 ("__DOM__", str(HUB_ROOT / "tests" / "projects_fake_dom.js"))):
        driver = driver.replace(k, json.dumps(v))
    proc = subprocess.run([node, "-e", driver], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["status"] == "1 active project, 1 ended. A step is running now."
    assert "Now: A step is running since 2026-12-16 19:51 UTC." in got["closed"] and HOSTILE in got["closed"]
    assert re.search(r"Next step, from Orion's plan \(last changed [0-9: -]+ UTC\): add the owl lane", got["closed"])
    assert got["urls"] == ["/api/projects", "/api/projects/runs/intention-bbbbbbbbbbbbbbbb"]
    assert "Files and folders changed (top level): PLAN.md, README" in got["open"]
    assert "Orion's closing reply" in got["open"] and "4 of 9 recorded steps" in got["open"]
    assert "max-depth" not in got["open"]
