"""The idea shelf and the choosing record (issue #5273). Code checks facts, not the words."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.dig import project as pr
from orion.dig import project_shelf as shelf

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
IDEA = "idea_aaaaaaaaaaaa"
CARD = {"first_step": "read the map", "done_when": "the ridge is drawn",
        "stop_when": "the ridge is gone", "needs_hecate": "no"}


def _idea(**over):
    row = {"idea_id": IDEA, "title": "Ridge", "why": "the next ridge is unmapped",
           "created_at": NOW.isoformat(), "created_corr": "turn-1", **CARD}
    row.update(over)
    return row


class ShelfPsql:
    def __init__(self, ideas=None, projects=None, choices=None, wants=None, ready=True):
        self.ideas = ideas or []
        self.projects = projects or []
        self.choices = choices or []
        self.wants = wants or []
        self.ready = ready

    def run(self, sql, flags):
        if "pg_get_constraintdef" in sql:
            return json.dumps({"projects": ["project_id", "from_want_id"] if self.ready else ["project_id"]}) + "\n", 0
        if "orion_project_idea" in sql:
            rows = self.ideas
        elif "orion_project_choice" in sql:
            rows = self.choices
        elif "orion_want_event" in sql:
            rows = self.wants
        else:
            rows = self.projects
        return "".join(json.dumps(r, default=str) + "\n" for r in rows), 0


def test_a_second_title_or_want_names_the_first():
    ideas = [_idea()]
    with pytest.raises(shelf.ShelfError, match=IDEA):
        shelf.build_idea(ideas, title="Ridge", why="again", want_id=None, want_exists=False,
                         corr="t", now=NOW)
    ideas[0]["from_want_id"] = "want_aaaaaaaaaaaa"
    with pytest.raises(shelf.ShelfError, match="want_aaaaaaaaaaaa"):
        shelf.build_idea(ideas, title="Other", why="again", want_id="want_aaaaaaaaaaaa",
                         want_exists=True, corr="t", now=NOW)


def test_a_start_refuses_an_empty_card():
    with pytest.raises(shelf.ShelfError, match="first_step"):
        shelf.apply_scope(_idea(first_step=""), first="", done="d", stop="s", hecate="n", corr="t")


def test_choose_nothing_changes_nothing_and_a_start_does():
    ideas = [_idea()]
    projects = []
    nothing = shelf.build_choice(
        ideas, projects, [], pick="nothing", why="not now", started_by="prime", order=IDEA,
        corr="turn-2", now=NOW, active_n=0)
    assert nothing.changed is False
    assert nothing.pick == "nothing"
    assert nothing.rank_order == [IDEA]
    started = [_idea(started_project_id="proj_aaaaaaaaaaaa", started_corr="turn-2")]
    projects = [{"project_id": "proj_aaaaaaaaaaaa", "status": "active", "idea_id": IDEA,
                 "close_corr": ""}]
    chosen = shelf.build_choice(
        started, projects, [], pick=IDEA, why="this one", started_by="backstop", order=IDEA,
        corr="turn-2", now=NOW, active_n=1)
    assert chosen.changed is True
    assert chosen.started_by == "backstop"


def test_an_id_that_was_not_shown_is_refused():
    with pytest.raises(shelf.ShelfError, match="not shown"):
        shelf.build_choice([_idea()], [], [], pick="nothing", why="no", started_by="prime",
                           order="idea_bbbbbbbbbbbb", corr="turn-2", now=NOW, active_n=0)


def test_end_uses_a_note_and_does_not_add_a_status():
    assert shelf.end_fields("dropped", "the ridge moved") == ("closed", "dropped: the ridge moved")
    assert shelf.end_fields("paused", "later")[0] == "paused"
    assert shelf.end_fields("done", "drawn")[0] == "closed"


def test_migration_adds_the_tables_and_does_not_grant():
    sql = Path("services/orion-sql-db/manual_migration_orion_project_v6.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS orion_project_idea" in sql
    assert "CREATE TABLE IF NOT EXISTS orion_project_choice" in sql
    assert "ADD COLUMN IF NOT EXISTS close_note" in sql
    assert "GRANT SELECT" not in sql
    assert "TO orion_readonly" not in sql
    assert "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS orion_project_idea_id_uq" in sql
    from orion.sql_migration_drift import auto_apply_refusals
    assert auto_apply_refusals(sql, existing_tables={"orion_project"}) == []


def test_choices_lists_a_recorded_choice(monkeypatch):
    monkeypatch.setenv(pr.ENABLED_ENV, "true")
    runner = ShelfPsql(choices=[{
        "choice_id": "choice_aaaaaaaaaaaa", "pick": "nothing", "reason": "not now",
        "changed": False, "correlation_id": "turn-2",
    }])
    lines, body = pr.cmd_choices(runner)
    assert lines[0] == "1 choice(s)"
    assert "nothing" in lines[1] and "not now" in lines[1]
    assert body["rows"][0]["pick"] == "nothing"


def test_idea_command_publishes_and_refuses_a_duplicate(monkeypatch):
    monkeypatch.setenv(pr.ENABLED_ENV, "true")
    sent = []
    runner = ShelfPsql()
    lines, body = pr.cmd_idea(["Ridge", "--why", "the next ridge"], runner, publish=sent.append, now=NOW)
    assert lines[0].startswith("idea idea_")
    assert sent[0].title == "Ridge"
    runner.ideas.append(body)
    with pytest.raises(pr.ProjectError, match=body["idea_id"]):
        pr.cmd_idea(["Ridge", "--why", "again"], runner, publish=sent.append, now=NOW)


def test_start_opens_one_project_from_a_complete_card(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://orion-athena-docker-door:2375")
    monkeypatch.setattr(pr, "SOCKET_PATHS", ("/no/such/docker.sock",))
    monkeypatch.setenv(pr.ENABLED_ENV, "true")
    monkeypatch.setenv(pr.PROJECTS_ROOT_ENV, str(tmp_path / "projects"))
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-9")
    sent = []
    runner = ShelfPsql(ideas=[_idea()])
    lines, body = pr.cmd_start([IDEA], runner, tmp_path, publish=sent.append, now=NOW)
    projects = [e for e in sent if getattr(e, "project_id", None)]
    ideas = [e for e in sent if getattr(e, "idea_id", None) and getattr(e, "started_project_id", None)]
    assert len(projects) == 1 and projects[0].idea_id == IDEA
    assert len(ideas) == 1 and ideas[0].started_corr == "turn-9"
    assert any("started from idea" in line for line in lines)
    assert body["idea_marked"] is True


WANT = "want_aaaaaaaaaaaa"


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "wall_up", lambda *_a, **_k: True)
    monkeypatch.setenv(pr.PROJECTS_ROOT_ENV, str(tmp_path / "projects"))
    return tmp_path


def test_a_project_opened_straight_from_a_want_stores_it(live):
    sent = []
    run = lambda *args, wants: pr.run("open", list(args), ShelfPsql(wants=wants), live, publish=sent.append)  # noqa: E731
    lines, body = run("My", "town", "--why", "it is ours", "--from", WANT, wants=[{"want_id": WANT}])
    assert (sent[0].title, sent[0].why, sent[0].from_want_id) == ("My town", "it is ours", WANT)
    assert f"from want: {WANT}" in lines and body["from_want_id"] == WANT
    with pytest.raises(pr.ProjectError, match="no want"):
        run("t", "--why", "w", "--from", WANT, wants=[])
    for bad in (["--from"], ["--from", "want_nope"]):
        with pytest.raises(pr.ProjectError, match="--from must be a want id"):
            pr.parse_subcommand(["open", "t", "--why", "w", *bad])
    # The bare word in a why is a word, as it was before.
    run("t", "--why", "start", "--from", "scratch", wants=[])
    assert (sent[1].why, sent[1].from_want_id) == ("start --from scratch", None) and len(sent) == 2


def test_a_project_started_from_an_idea_keeps_the_ideas_want(live):
    sent = []
    pr.run("start", [IDEA], ShelfPsql(ideas=[_idea(from_want_id=WANT)]), live, publish=sent.append)
    assert sent[0].from_want_id == WANT and sent[0].idea_id == IDEA


def test_a_project_from_a_want_is_refused_until_the_want_can_be_stored(live):
    sent = []
    with pytest.raises(pr.ProjectError, match="Nothing was sent.*from_want_id"):
        pr.run("open", ["My", "town", "--why", "it is ours", "--from", WANT],
               ShelfPsql(wants=[{"want_id": WANT}], ready=False), live, publish=sent.append)
    assert sent == []
