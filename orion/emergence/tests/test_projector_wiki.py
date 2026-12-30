"""The projector reads the wiki that ``orion.dig wiki`` really writes. Made-up pages, temp folder, no live disk and no database.

The pages are written with the wiki's own code, so its format and the projector's reading of it cannot drift apart.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.dig import wiki
from orion.emergence.model import EmergenceGraph
from orion.emergence.projector import project_scratch_wiki

UNLOCK, PURSUIT = "eun_0123456789ab", "pursuit_0123456789ab"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    deny = tmp_path / "repo" / "config" / "privacy" / "personal_terms.sha256"
    deny.parent.mkdir(parents=True)
    deny.write_text(hashlib.sha256(b"zzsecretname").hexdigest() + "\n")
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(tmp_path / "repo"))
    monkeypatch.setattr(wiki, "turn_marks", lambda turns: {t: False for t in turns})
    return tmp_path / "home"


def as_turn(turn: str, *args: str) -> None:
    import os

    wiki.run(list(args), {**os.environ, "ORION_TURN_CORRELATION_ID": turn})


def projected(home: Path, **kw) -> tuple[EmergenceGraph, set[tuple[str, str, str]]]:
    graph = EmergenceGraph()
    project_scratch_wiki(graph, home / "wiki", **kw)
    return graph, {(e.src, e.rel, e.dst) for e in graph.edges}


def test_a_page_in_a_folder_keeps_its_name_turn_date_version_and_links(home: Path) -> None:
    as_turn("t1", "write", "bugs/clock-skew", "A clock runs late", "See [[notes/clocks]].")
    as_turn("t2", "write", "bugs/clock-skew", "A clock runs late", "Checked again.")
    graph, rels = projected(home)
    assert ("turn:t1", "AUTHORED_WIKI", "wiki:bugs/clock-skew") in rels
    assert ("turn:t2", "REVISED_WIKI", "wiki:bugs/clock-skew") in rels
    assert ("wiki:bugs/clock-skew", "CITES", "wiki:notes/clocks") in rels
    assert "wiki:clock-skew" not in graph.nodes
    node = graph.nodes["wiki:bugs/clock-skew"]
    assert node.meta["max_version"] == 2 and node.ts


def test_an_open_in_a_later_turn_has_its_time_and_an_open_by_the_writer_is_no_reopen(home: Path) -> None:
    as_turn("t1", "write", "cats", "Cats", "The office cat.")
    as_turn("t1", "cats")
    as_turn("t2", "cats")
    graph, rels = projected(home)
    assert ("wiki:cats", "OPENED_WIKI", "turn:t2") in rels
    assert ("wiki:cats", "OPENED_WIKI", "turn:t1") not in rels
    assert all(e.ts for e in graph.edges)


def test_a_moved_page_an_archived_page_and_a_copy_are_each_counted_once(home: Path) -> None:
    as_turn("t1", "write", "old-name", "A page", "Words.")
    as_turn("t1", "write", "pointer", "Points at it", "See [[old-name]].")
    as_turn("t2", "old-name")
    as_turn("t3", "move", "old-name", "shelf/new-name")
    as_turn("t4", "write", "shelf/new-name", "A page", "More words.")
    root = home / "wiki"
    with (root / ".status.jsonl").open("a") as fh:
        fh.write(json.dumps({"slug": "pointer", "status": "archived", "at": "2026-12-30T00:00:00Z", "reason": "unused_30d"}) + "\n")
    (root / "copies").mkdir()
    shutil.copy(root / "pointer.md", root / "copies" / "pointer.md")
    graph, rels = projected(home)
    assert {ref for ref in graph.nodes if ref.startswith("wiki:")} == {"wiki:shelf/new-name", "wiki:pointer"}
    writes = [(e.src, e.dst) for e in graph.edges if e.rel in ("AUTHORED_WIKI", "REVISED_WIKI")]
    assert sorted(writes) == [("turn:t1", "wiki:pointer"), ("turn:t1", "wiki:shelf/new-name"), ("turn:t4", "wiki:shelf/new-name")]
    assert ("wiki:shelf/new-name", "OPENED_WIKI", "turn:t2") in rels
    assert ("wiki:pointer", "CITES", "wiki:shelf/new-name") in rels


def test_a_page_moved_by_hand_is_one_page_and_two_hand_copies_still_count_one_write(home: Path) -> None:
    as_turn("t1", "write", "one", "One", "Words.")
    root = home / "wiki"
    (root / "a").mkdir()
    for name in ("one.md", "one.v1.md"):
        (root / name).rename(root / "a" / name)
    assert ("turn:t1", "AUTHORED_WIKI", "wiki:a/one") in projected(home)[1]
    shutil.copytree(root / "a", root / "b")
    graph, _ = projected(home)
    assert [e.dst for e in graph.edges if e.rel == "AUTHORED_WIKI"] == ["wiki:one"], "nobody knows which copy is the page"


def writes_and_opens(home: Path) -> list[tuple[str, str, str]]:
    return sorted((e.src, e.rel, e.dst) for e in projected(home)[0].edges)


def test_a_page_moved_by_the_command_and_then_by_hand_is_still_found_and_so_are_its_copies(home: Path) -> None:
    root = home / "wiki"
    as_turn("t1", "write", "a", "A", "Words.")
    as_turn("t2", "a")
    as_turn("t3", "move", "a", "b")
    (root / "c").mkdir()
    for name in ("{}.md", "{}.v1.md"):
        (root / name.format("b")).rename(root / "c" / name.format("x"))
    assert writes_and_opens(home) == [("turn:t1", "AUTHORED_WIKI", "wiki:c/x"), ("wiki:c/x", "OPENED_WIKI", "turn:t2")]
    shutil.copytree(root / "c", root / "d")
    assert writes_and_opens(home) == [("turn:t1", "AUTHORED_WIKI", "wiki:b"), ("wiki:b", "OPENED_WIKI", "turn:t2")]


def test_a_saved_version_left_behind_by_a_move_by_hand_is_not_a_second_page(home: Path) -> None:
    root = home / "wiki"
    as_turn("t1", "write", "a", "A", "Words.")
    (root / "c").mkdir()
    (root / "a.md").rename(root / "c" / "a.md")
    assert writes_and_opens(home) == [("turn:t1", "AUTHORED_WIKI", "wiki:c/a")]


def test_a_new_page_under_a_name_that_moved_away_is_its_own_page(home: Path) -> None:
    root = home / "wiki"
    root.mkdir()
    (root / "b").mkdir()
    for path, turn, day in (("b/a", "t1", "01"), ("a", "t2", "03")):
        for tail in ("", ".v1"):
            (root / f"{path}{tail}.md").write_text(f"wiki:a v1 turn:{turn} written:2026-12-{day}T00:00:00Z\nA\nWords.\n")
    (root / ".moves.jsonl").write_text(json.dumps({"from": "a", "to": "b/a", "turn_id": "t1", "moved_at": "2026-12-02T00:00:00Z"}) + "\n")
    assert writes_and_opens(home) == [("turn:t1", "AUTHORED_WIKI", "wiki:b/a"), ("turn:t2", "AUTHORED_WIKI", "wiki:a")]


@pytest.mark.parametrize("ref, node", [(f"unlock:{UNLOCK}", f"emergence_unlock:{UNLOCK}"), (f"pursuit:{PURSUIT}", f"pursuit:{PURSUIT}")])
def test_a_finding_is_tied_to_where_it_came_from(home: Path, ref: str, node: str) -> None:
    wiki_env = {"ORION_DIG_HOME": str(home), "ORION_DIG_NOW_ROOT": str(home.parent / "repo"), "ORION_TURN_CORRELATION_ID": "t1"}
    wiki.write_page("asks/why-twice", "The same question came up twice", "The first answer was never stored.", wiki_env, kind="finding", from_who=ref)
    graph, rels = projected(home)
    assert ("wiki:asks/why-twice", "CITES", node) in rels
    assert graph.nodes["wiki:asks/why-twice"].meta["kind"] == "finding"


def test_only_a_finding_with_a_real_shaped_origin_gets_that_edge(home: Path) -> None:
    root = home / "wiki"
    root.mkdir()
    for slug, tail in (("none", "kind:finding"), ("junk", "kind:finding from:somewhere"), ("way", "kind:way from:orion topic:thing")):
        (root / f"{slug}.md").write_text(f"wiki:{slug} v1 turn:t1 written:2026-12-29T00:00:00Z {tail}\nTitle\nBody\n")
    assert {rel for _s, rel, _d in projected(home)[1]} == {"AUTHORED_WIKI"}


def test_worked_is_projected_only_from_a_record_of_it(home: Path) -> None:
    as_turn("t1", "skill", "small-picture", "Making a picture smaller", "Resize it.")
    assert not [r for r in projected(home)[1] if r[1] == "MARKED_WORKED"]
    as_turn("t2", "small-picture")
    as_turn("t2", "worked", "small-picture")
    assert ("turn:t2", "MARKED_WORKED", "wiki:small-picture") in projected(home)[1]


def test_what_is_older_than_the_window_is_left_out_and_the_page_text_never_enters_the_graph(home: Path) -> None:
    root = home / "wiki"
    root.mkdir()
    for n, day in ((1, "2026-10-01"), (2, "2026-12-20")):
        text = f"wiki:cats v{n} turn:t{n} written:{day}T00:00:00Z\nQuiet title\nQuiet body\n"
        (root / f"cats.v{n}.md").write_text(text)
        (root / "cats.md").write_text(text)
    graph, rels = projected(home, since=datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert rels == {("turn:t2", "REVISED_WIKI", "wiki:cats")}
    assert "Quiet" not in repr(graph.nodes)


def test_a_page_with_no_first_line_is_a_page_with_no_turn_and_a_broken_log_line_costs_only_itself(home: Path) -> None:
    root = home / "wiki"
    root.mkdir()
    (root / "by-hand.md").write_text("# Notes\nWords.\n")
    (root / ".opens.jsonl").write_text("not json\n" + json.dumps(
        {"slug": "by-hand", "version": 1, "turn_id": "t9", "opened_at": "2026-12-29T00:00:00Z"}) + "\n")
    graph, rels = projected(home)
    assert rels == {("wiki:by-hand", "OPENED_WIKI", "turn:t9")}
    assert graph.nodes["wiki:by-hand"].ts is None


def test_a_wiki_that_cannot_be_read_says_so_and_is_never_an_empty_one(home: Path) -> None:
    graph = EmergenceGraph()
    assert project_scratch_wiki(graph, home / "wiki") == "scratch wiki not found"
    (home / "wiki").mkdir()
    assert project_scratch_wiki(graph, home / "wiki") == "scratch wiki has no pages", "Docker makes this folder when the mount's source is missing"
    as_turn("t1", "write", "cats", "Cats", "The office cat.")
    assert project_scratch_wiki(graph, home / "wiki") is None
    moves = home / "wiki" / ".moves.jsonl"
    moves.touch(mode=0)
    assert project_scratch_wiki(graph, home / "wiki") == "scratch wiki not read"
    moves.unlink()
    opens = home / "wiki" / ".opens.jsonl"
    opens.symlink_to(home / "elsewhere")
    assert project_scratch_wiki(graph, home / "wiki") == "scratch wiki not read in full"
    opens.unlink()
    (home / "wiki" / "closed").mkdir(mode=0)
    try:
        assert project_scratch_wiki(graph, home / "wiki") == "scratch wiki not read in full"
    finally:
        (home / "wiki" / "closed").chmod(0o755)


def test_reading_the_wiki_writes_nothing_into_it(home: Path) -> None:
    as_turn("t1", "write", "cats", "Cats", "The office cat.")
    before = {p: p.stat().st_mtime_ns for p in (home / "wiki").rglob("*")}
    projected(home)
    assert {p: p.stat().st_mtime_ns for p in (home / "wiki").rglob("*")} == before


def test_opening_a_copy_is_opening_the_page_and_the_writer_opening_it_is_no_reopen(home: Path) -> None:
    root = home / "wiki"
    as_turn("t1", "write", "cats", "Cats", "The office cat.")
    (root / "copies").mkdir()
    shutil.copy(root / "cats.md", root / "copies" / "cats.md")
    as_turn("t1", "copies/cats")
    as_turn("t2", "copies/cats")
    as_turn("t3", "write", "dogs", "Dogs", "Not like [[copies/cats]].")
    graph, rels = projected(home)
    assert {ref for ref in graph.nodes if ref.startswith("wiki:")} == {"wiki:cats", "wiki:dogs"}
    assert [r for r in rels if r[1] == "OPENED_WIKI"] == [("wiki:cats", "OPENED_WIKI", "turn:t2")]
    assert ("wiki:dogs", "CITES", "wiki:cats") in rels


def test_opening_a_page_again_in_the_same_turn_carries_it_to_that_turn_once(home: Path) -> None:
    as_turn("t1", "skill", "small-picture", "Making a picture smaller", "Resize it.")
    for _ in range(3):
        as_turn("t2", "small-picture")
        as_turn("t2", "worked", "small-picture")
    as_turn("t3", "small-picture")
    assert sorted((e.rel, e.src, e.dst) for e in projected(home)[0].edges if e.rel in ("OPENED_WIKI", "MARKED_WORKED")) == [
        ("MARKED_WORKED", "turn:t2", "wiki:small-picture"),
        ("OPENED_WIKI", "wiki:small-picture", "turn:t2"), ("OPENED_WIKI", "wiki:small-picture", "turn:t3")]


def test_a_version_left_behind_by_a_move_by_hand_stays_one_write_when_the_old_name_is_used_again(home: Path) -> None:
    root = home / "wiki"
    root.mkdir()
    (root / "c").mkdir()
    first = "wiki:a v1 turn:t1 written:2026-12-01T00:00:00Z\nA\nWords.\n"
    (root / "a.v1.md").write_text(first)
    (root / "c" / "a.md").write_text(first)
    as_turn("t2", "write", "a", "Another page", "Other words.")
    assert writes_and_opens(home) == [("turn:t1", "AUTHORED_WIKI", "wiki:c/a"), ("turn:t2", "REVISED_WIKI", "wiki:a")]


def test_the_replay_reads_the_wiki_in_the_same_window_as_everything_else(home: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from orion.emergence import replay

    monkeypatch.setattr(replay, "_run_readonly_json", lambda sql: [])
    monkeypatch.setattr(replay, "_fetch_bus_synapse", lambda host, port: [])
    root = home / "wiki"
    root.mkdir()
    (root / "old.md").write_text("wiki:old v1 turn:t1 written:2020-01-01T00:00:00Z\nTitle\nBody\n")
    as_turn("t2", "write", "new", "New", "Words.")
    graph = replay.build_replay_graph(days=30, falkor_host="unused", falkor_port=0, wiki_dir=str(root))
    assert [(e.src, e.dst) for e in graph.edges] == [("turn:t2", "wiki:new")]
    replay.build_replay_graph(days=30, falkor_host="unused", falkor_port=0, wiki_dir=str(home / "nowhere"))
    out = capsys.readouterr().out
    assert "scratch wiki not found" in out and "designed bus wiring not read" in out


def test_the_replay_reads_postgres_by_the_road_that_is_open_to_orion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Their Docker door refuses an exec into the database container, so with their DSN the read goes over TCP."""
    from orion.emergence import replay
    from orion.evals.model_replay import sandbox

    ran: list[tuple[list[str], str]] = []

    def fake_run(argv, **kw):
        ran.append((argv, kw["input"]))
        return sandbox.subprocess.CompletedProcess(argv, 0, '[{"a": 1}]\n', "")

    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
    monkeypatch.setattr(sandbox, "_psql_c_utf8", lambda argv, env: (argv, env))
    monkeypatch.setenv(sandbox.READ_ONLY_DSN_ENV, "postgresql://orion_readonly:x@db:5432/conjourney")
    assert replay._run_readonly_json("SELECT 1 AS a") == [{"a": 1}]
    argv, sql = ran[-1]
    assert argv[0] == "psql" and "docker" not in argv
    assert sql.startswith("BEGIN READ ONLY;") and "statement_timeout" in sql and sql.rstrip().endswith("ROLLBACK;")
