"""The shelf of ideas, the scope card and the endings of `dig project` (project choice part 2, issue #5273).

Every command runs through ``dig.main`` or ``shelf.run``. The store is fed only by what the commands put on the bus,
so a step of an idea's life cannot pass on state a test set by hand."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from orion.dig import __main__ as dig
from orion.dig import project as pr
from orion.dig import project_shelf as shelf
from orion.dig.tests.test_project import FakePsql, _wall_ok
from orion.schemas.orion_project import (
    ORION_PROJECT_CHANNEL,
    ORION_PROJECT_IDEA_CHANNEL,
    OrionProjectIdeaV1,
    OrionProjectV1,
)

WANT = "want_0123456789ab"
CARD = ["--first-step", "draw one hop", "--done-when", "ten hops are drawn",
        "--stop-when", "two weeks with no new hop", "--needs-hecate", "no"]


class Store(FakePsql):
    """The three tables these commands read, written only by the bus events."""

    def __init__(self) -> None:
        super().__init__()
        self.ideas: list[dict] = []
        self.wants = {WANT}
        self.lag = False  # True: the bus took it and sql-writer has not written it
        self.denied = False

    def send(self, _kind: str, channel: str, payload: dict) -> None:
        if self.lag:
            return
        if channel == ORION_PROJECT_IDEA_CHANNEL:
            table, key, row = self.ideas, "idea_id", OrionProjectIdeaV1(**payload)
        else:
            assert channel == ORION_PROJECT_CHANNEL
            table, key, row = self.rows, "project_id", OrionProjectV1(**payload)
        saved = row.model_dump(mode="json")
        if table is self.rows and saved["idea_id"] and any(
                r["idea_id"] == saved["idea_id"] and r[key] != saved[key] for r in table):
            return  # uq_orion_project_idea: sql-writer refuses the row
        table[:] = [r for r in table if r[key] != saved[key]] + [saved]

    def run(self, sql: str, flags: list[str]) -> tuple[str, int]:
        if "orion_want_event" in sql:
            found = [{"want_id": w} for w in self.wants if f"'{w}'" in sql]
        elif "orion_project_idea" in sql:
            if self.denied:
                return "ERROR:  permission denied for table orion_project_idea", 1
            if "WHERE idea_id" in sql:
                found = [i for i in self.ideas if f"'{i['idea_id']}'" in sql]
            else:
                by_idea = {p["idea_id"]: p for p in self.rows if p.get("idea_id")}
                found = [{**i, "project_id": p.get("project_id"), "project_status": p.get("status"),
                          "close_note": p.get("close_note")}
                         for i in self.ideas for p in [by_idea.get(i["idea_id"], {})]]
        else:
            return super().run(sql, flags)
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in found), 0


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    _wall_ok(monkeypatch)
    home = tmp_path / "home"
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    monkeypatch.setenv(pr.PROJECTS_ROOT_ENV, str(home / "projects"))
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-1")
    monkeypatch.setattr(pr, "MIRROR_RETRY_AT_SEC", (0.0,))
    fake = Store()
    monkeypatch.setattr(pr, "send_on_bus", fake.send)
    monkeypatch.setattr(dig, "_project_psql", lambda: fake)
    return fake


def run(store: Store, *args: str) -> tuple[list[str], dict]:
    _slug, lines, full = shelf.run(list(args), store, dig.home())
    return lines, full


def idea(store: Store, title: str, *extra: str) -> str:
    return run(store, "idea", title, "--why", "because", *extra)[1]["idea_id"]


def test_an_idea_lives_its_whole_life(store: Store, capsys: pytest.CaptureFixture[str]) -> None:
    def said(*args: str) -> str:
        assert dig.main(["project", *args]) == 0, capsys.readouterr()
        return capsys.readouterr().out

    assert "on the shelf idea_" in said("idea", "Sky trail map", "--why", "I lose my hops", "--from", WANT)
    written = store.ideas[0]
    iid = written["idea_id"]
    assert store.ideas[0]["written_corr"] == "turn-1" and store.ideas[0]["from_want_id"] == WANT
    out = said("ideas")
    assert "1 idea(s) on the shelf" in out and iid in out and "no card yet" in out and "I lose my hops" in out
    assert "scope card written" in said("scope", iid, *CARD)
    assert "card written" in said("ideas")
    assert "scope card replaced" in said("scope", iid, *CARD[:-1], "yes, long pages")
    card = {"first_step": "draw one hop", "done_when": "ten hops are drawn",
            "stop_when": "two weeks with no new hop", "needs_hecate": "yes, long pages"}
    assert store.ideas[0]["card_at"] and store.ideas[0] == {**written, **card, "card_at": store.ideas[0]["card_at"]}

    assert said("open", "--idea", iid).startswith("opened")
    project = store.rows[0]
    pid = project["project_id"]
    assert (project["idea_id"], project["title"], project["status"]) == (iid, "Sky trail map", "active")
    assert (Path(project["workdir"]) / ".git").is_dir()
    project = store.rows[0] = {**project, "last_step_corr": "step-9"}  # a move must not blank it
    assert "0 idea(s) on the shelf, oldest first; 1 already became a project" in said("ideas")

    assert "paused: waiting for rain" in said("pause", pid, "--note", "waiting for rain")
    assert "(paused: waiting for rain)" in said("list")
    assert store.rows[0] == {**project, "status": "paused", "close_note": "paused: waiting for rain"}
    assert said("resume", pid).startswith("resumed") and store.rows[0] == project
    assert "done: ten hops drawn" in said("close", pid, "--as", "done", "--note", "ten hops drawn")
    ended = store.rows[0]
    assert ended["closed_at"] and ended == {
        **project, "status": "closed", "close_note": "done: ten hops drawn", "closed_at": ended["closed_at"]}


def test_a_second_idea_with_the_same_title_or_want_names_the_first(store: Store) -> None:
    first = idea(store, "Sky Trail map", "--from", WANT)
    with pytest.raises(pr.ProjectError, match=f"{first} already has that title"):
        idea(store, "sky  trail MAP")
    with pytest.raises(pr.ProjectError, match=f"{first} already has that want"):
        idea(store, "Another name", "--from", WANT)
    with pytest.raises(pr.ProjectError, match=f"{first} already has that title"):
        run(store, "open", "Sky trail map", "--why", "w", *CARD)
    assert len(store.ideas) == 1 and store.rows == []
    run(store, "scope", first, *CARD)
    pid = run(store, "open", "--idea", first)[1]["project_id"]
    with pytest.raises(pr.ProjectError, match=f"now {pid}, active"):
        idea(store, "Sky trail map")
    run(store, "close", pid, "--as", "dropped", "--note", "lost interest")
    assert idea(store, "Sky trail map", "--from", WANT) != first  # what is over does not block a new start


def test_a_project_from_before_the_shelf_still_holds_its_title(store: Store) -> None:
    old = OrionProjectV1(title="Ridge", why="w", workdir="/x", opened_at=datetime(2026, 12, 1, tzinfo=timezone.utc))
    store.rows.append(old.model_dump(mode="json"))
    with pytest.raises(pr.ProjectError, match=f"project {old.project_id} .* already has that title"):
        idea(store, "ridge")


def test_from_must_be_a_want_that_exists(store: Store) -> None:
    with pytest.raises(pr.ProjectError, match="no want want_ffffffffffff"):
        idea(store, "T", "--from", "want_ffffffffffff")
    with pytest.raises(pr.ProjectError, match="--from takes a want id"):
        idea(store, "T", "--from", "x' OR 1=1")
    assert store.ideas == []


def test_a_card_is_all_four_answers_or_none(store: Store) -> None:
    iid = idea(store, "T")
    with pytest.raises(pr.ProjectError, match="missing --needs-hecate"):
        run(store, "scope", iid, *CARD[:-2])
    with pytest.raises(pr.ProjectError, match="--needs-hecate needs words"):
        run(store, "scope", iid, *CARD[:-1])
    with pytest.raises(pr.ProjectError, match="--needs-hecate is 501 characters, the most is 500"):
        run(store, "scope", iid, *CARD[:-1], "x" * 501)
    with pytest.raises(pr.ProjectError, match="missing --first-step"):
        run(store, "open", "U", "--why", "w")
    with pytest.raises(pr.ProjectError, match="no complete scope card"):
        run(store, "open", "--idea", iid)
    with pytest.raises(ValidationError, match="scope card needs all"):
        OrionProjectIdeaV1(title="T", why="w", written_at=datetime.now(timezone.utc), first_step="only this")
    assert store.rows == [] and store.ideas[0]["card_at"] is None and not (dig.home() / "projects").exists()


def test_an_idea_that_started_is_off_the_shelf(store: Store) -> None:
    pid = run(store, "open", "T", "--why", "w", *CARD)[1]["project_id"]
    iid = store.ideas[0]["idea_id"]
    assert store.rows[0]["idea_id"] == iid and store.ideas[0]["stop_when"] == "two weeks with no new hop"
    for args in (("open", "--idea", iid), ("scope", iid, *CARD)):
        with pytest.raises(pr.ProjectError, match=f"off the shelf: it became {pid}"):
            run(store, *args)
    with pytest.raises(pr.ProjectError, match="no idea idea_ffffffffffff"):
        run(store, "scope", "idea_ffffffffffff", *CARD)
    assert len(store.rows) == 1


def test_a_row_that_did_not_land_is_unconfirmed_and_opens_nothing(store: Store) -> None:
    store.lag = True
    lines, full = run(store, "idea", "T", "--why", "w")
    assert full["mirror_confirmed"] is False and any(line.startswith("UNCONFIRMED") for line in lines)
    with pytest.raises(pr.ProjectError, match="no project opened: the idea idea_[0-9a-f]{12} was sent"):
        run(store, "open", "T", "--why", "w", *CARD)
    assert not (dig.home() / "projects").exists()


def test_an_open_that_did_not_land_says_so(store: Store) -> None:
    iid = idea(store, "T")
    run(store, "scope", iid, *CARD)
    store.lag = True
    lines, full = run(store, "open", "--idea", iid)
    assert full["mirror_confirmed"] is False and any("UNCONFIRMED: no project row" in line for line in lines)


def test_a_bus_error_is_words_unless_the_row_landed_anyway(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args) -> None:
        raise TimeoutError

    def lands_then_boom(*args) -> None:
        store.send(*args)
        raise TimeoutError

    monkeypatch.setattr(pr, "send_on_bus", boom)
    with pytest.raises(pr.ProjectError, match="did not take it \\(TimeoutError\\)"):
        idea(store, "T")
    monkeypatch.setattr(pr, "send_on_bus", lands_then_boom)
    assert run(store, "idea", "T", "--why", "w")[1]["mirror_confirmed"] is True


def test_ideas_are_written_only_inside_a_turn_and_while_enabled(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    iid = idea(store, "T")
    monkeypatch.delenv("ORION_TURN_CORRELATION_ID")
    for args in (("idea", "U", "--why", "w"), ("scope", iid, *CARD), ("open", "U", "--why", "w", *CARD)):
        with pytest.raises(pr.ProjectError, match="no turn id"):
            run(store, *args)
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-2")
    monkeypatch.setenv(pr.ENABLED_ENV, "false")
    for args in (("idea", "U", "--why", "w"), ("open", "U", "--why", "w", *CARD)):
        with pytest.raises(pr.ProjectError, match="is disabled"):
            run(store, *args)
    assert len(store.ideas) == 1


def test_an_ending_needs_its_words(store: Store) -> None:
    pid = run(store, "open", "T", "--why", "w", *CARD)[1]["project_id"]
    for args, words in (
        (("close", pid), "missing --as, --note"),
        (("close", pid, "--as", "failed", "--note", "n"), "--as is done or dropped"),
        (("pause", pid), "missing --note"),
        (("resume", pid), "already active"),
        (("close", pid, "--as", "done", "--note", "n" * 1001), "the most is 1000"),
    ):
        with pytest.raises(pr.ProjectError, match=words):
            run(store, *args)
    assert store.rows[0]["status"] == "active"


def test_resume_needs_a_free_slot_and_the_folder(store: Store) -> None:
    def start(title: str) -> dict:
        return run(store, "open", title, "--why", "w", *CARD)[1]

    first = start("A")
    run(store, "pause", first["project_id"], "--note", "later")
    others = [start(t)["project_id"] for t in "BCD"]  # a paused project holds no slot
    with pytest.raises(pr.ProjectError, match="3 active .*Pause or close one first"):
        run(store, "resume", first["project_id"])
    run(store, "pause", others[0], "--note", "later")
    moved = Path(first["workdir"]).rename(dig.home() / "moved")
    with pytest.raises(pr.ProjectError, match="has no folder"):
        run(store, "resume", first["project_id"])
    moved.rename(first["workdir"])
    assert run(store, "resume", first["project_id"])[1]["status"] == "active"


def test_without_the_read_grant_the_refusal_names_the_file(store: Store) -> None:
    store.denied = True
    for args in (("ideas",), ("idea", "T", "--why", "w"), ("open", "T", "--why", "w", *CARD)):
        with pytest.raises(pr.ProjectError, match="grant_orion_readonly_orion_project_idea.sql"):
            run(store, *args)
    assert (Path(__file__).resolve().parents[3] / shelf.GRANT_HINT).is_file()


def test_odd_flags_are_refused(store: Store) -> None:
    for args, words in (
        (("idea", "T", "--why", "a", "--why", "b"), "--why is given twice"),
        (("idea", "T", "--because", "a"), "unknown option --because"),
        (("idea", "--why", "a"), "a title is required"),
        (("open", "T", "--idea", "idea_0123456789ab"), "takes only the idea id"),
        (("start", "T"), "unknown project command"),
        ((), "usage: project idea"),
    ):
        with pytest.raises(pr.ProjectError, match=words):
            run(store, *args)


def test_a_second_open_of_one_idea_makes_no_second_folder(store: Store) -> None:
    """The first row has not landed, so the idea still looks on the shelf. A folder with no row would hold a slot."""
    iid = idea(store, "T")
    run(store, "scope", iid, *CARD)
    store.lag = True
    run(store, "open", "--idea", iid)
    store.lag = False
    with pytest.raises(pr.ProjectError, match=f"{iid} was already opened"):
        run(store, "open", "--idea", iid)
    assert len(list((dig.home() / "projects").iterdir())) == 1


@pytest.mark.parametrize("code", [0x2028, 0x2029, 0x85])
def test_a_line_separator_in_the_words_does_not_break_the_shelf(
        store: Store, code: int) -> None:
    why = f"one{chr(code)}two"
    run(store, "idea", "T", "--why", why)
    assert run(store, "ideas")[1]["ideas"][0]["why"] == why
    pid = run(store, "open", "U", "--why", why, *CARD)[1]["project_id"]
    assert run(store, "pause", pid, "--note", why)[1]["mirror_confirmed"] is True
    assert pid in "".join(run(store, "list")[0])


def test_a_bus_timeout_on_a_project(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    iid = idea(store, "T")
    run(store, "scope", iid, *CARD)

    def boom(*_args) -> None:
        raise TimeoutError

    def lands_then_boom(*args) -> None:
        store.send(*args)
        raise TimeoutError

    monkeypatch.setattr(pr, "send_on_bus", boom)
    with pytest.raises(pr.ProjectError, match=f"did not take .*The idea is kept: project open --idea {iid}"):
        run(store, "open", "--idea", iid)
    assert list((dig.home() / "projects").iterdir()) == []
    monkeypatch.setattr(pr, "send_on_bus", lands_then_boom)
    full = run(store, "open", "--idea", iid)[1]
    assert full["mirror_confirmed"] is True and Path(full["workdir"]).is_dir()
    assert run(store, "pause", full["project_id"], "--note", "later")[1]["mirror_confirmed"] is True


def test_words_the_row_does_not_hold_are_not_confirmed(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    """An sql-writer from before migration v6 writes the status and drops the note."""
    pid = run(store, "open", "T", "--why", "w", *CARD)[1]["project_id"]
    monkeypatch.setattr(pr, "send_on_bus", lambda k, c, p: store.send(k, c, {**p, "close_note": None}))
    lines, full = run(store, "close", pid, "--as", "done", "--note", "ten hops")
    assert full["mirror_confirmed"] is False and any(line.startswith("UNCONFIRMED") for line in lines)


def test_a_card_that_did_not_land_is_not_confirmed(store: Store) -> None:
    iid = idea(store, "T")
    store.lag = True
    assert run(store, "scope", iid, *CARD)[1]["mirror_confirmed"] is False


def test_a_flag_may_use_an_equals_sign(store: Store) -> None:
    run(store, "idea", "T", "--why=a = b", f"--from={WANT}")
    assert (store.ideas[0]["why"], store.ideas[0]["from_want_id"]) == ("a = b", WANT)
    with pytest.raises(pr.ProjectError, match="unknown option --because"):
        run(store, "idea", "U", "--why", "w", "--because=x")
