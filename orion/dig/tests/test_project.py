"""`dig project` (safe-sandbox Swing B): wall gate, open/list/close, max 3 active."""
from __future__ import annotations

import socket
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig import project


DOOR = "tcp://orion-athena-docker-door:2375"


@pytest.fixture
def store() -> project.MemoryStore:
    return project.MemoryStore()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "projects"


def test_wall_gate_refuses_when_socket_present(tmp_path: Path) -> None:
    sock_path = tmp_path / "docker.sock"
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(sock_path))
    try:
        ok, msg = project.wall_gate([str(sock_path)], DOOR)
        assert ok is False
        assert msg.startswith("wall=off")
    finally:
        s.close()


def test_open_refuses_when_socket_present(store: project.MemoryStore, root: Path,
                                         tmp_path: Path) -> None:
    sock_path = tmp_path / "docker.sock"
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(sock_path))
    try:
        with pytest.raises(project.ProjectError, match="refused"):
            project.open_project(
                "Sky trail map", "I want a lasting map of hops I take.",
                store=store, root=root, socket_paths=[str(sock_path)], docker_host=DOOR,
            )
    finally:
        s.close()
    assert store.count_active() == 0
    assert not any(root.iterdir()) if root.exists() else True


def test_open_refuses_when_docker_host_misses_door(store: project.MemoryStore, root: Path) -> None:
    with pytest.raises(project.ProjectError, match="DOCKER_HOST"):
        project.open_project(
            "Sky trail map", "I want a lasting map of hops I take.",
            store=store, root=root, socket_paths=[], docker_host="tcp://127.0.0.1:2375",
        )


def test_open_happy_path(store: project.MemoryStore, root: Path) -> None:
    lines, full = project.open_project(
        "Sky trail map", "I want a lasting map of hops I take.",
        store=store, root=root, socket_paths=[], docker_host=DOOR,
        project_id="proj_aaaaaaaaaaaa",
    )
    assert lines[0].startswith("wall=on")
    assert "opened proj_aaaaaaaaaaaa" in lines[1]
    assert store.count_active() == 1
    workdir = Path(full["project"]["workdir"])
    assert workdir.is_dir()
    assert (workdir / ".git").exists()


def test_max_three_active_refused(store: project.MemoryStore, root: Path) -> None:
    for i, pid in enumerate(("proj_111111111111", "proj_222222222222", "proj_333333333333")):
        project.open_project(
            f"Project {i}", f"Because this is a lasting aim number {i}.",
            store=store, root=root, socket_paths=[], docker_host=DOOR, project_id=pid,
        )
    with pytest.raises(project.ProjectError, match="already 3 active"):
        project.open_project(
            "Fourth", "This one should not open while three are active.",
            store=store, root=root, socket_paths=[], docker_host=DOOR,
            project_id="proj_444444444444",
        )
    assert store.count_active() == 3


def test_list_and_close(store: project.MemoryStore, root: Path) -> None:
    project.open_project(
        "One", "A short lasting why for the first project.",
        store=store, root=root, socket_paths=[], docker_host=DOOR,
        project_id="proj_bbbbbbbbbbbb",
    )
    lines, full = project.list_projects(store=store, socket_paths=[], docker_host=DOOR)
    assert "1 projects (1 active)" in lines[1]
    assert full["projects"][0]["project_id"] == "proj_bbbbbbbbbbbb"
    lines, _ = project.close_project("proj_bbbbbbbbbbbb", store=store, socket_paths=[],
                                     docker_host=DOOR)
    # close no longer wall-gates; first line is the closed status.
    assert "closed proj_bbbbbbbbbbbb" in lines[0]
    assert "folder kept" in lines[0]
    assert store.count_active() == 0


def test_assert_workdir_under_root_refuses_escape(root: Path, tmp_path: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside" / "proj_cccccccccccc"
    outside.parent.mkdir(parents=True, exist_ok=True)
    with pytest.raises(project.ProjectError, match="not under projects root"):
        project.assert_workdir_under_root(outside, root)


def test_open_resolves_workdir_under_root(store: project.MemoryStore, root: Path) -> None:
    lines, full = project.open_project(
        "Contained", "Workdir must resolve under the projects root.",
        store=store, root=root, socket_paths=[], docker_host=DOOR,
        project_id="proj_dddddddddddd",
    )
    workdir = Path(full["project"]["workdir"])
    assert workdir.resolve().is_relative_to(root.resolve())
    assert "opened proj_dddddddddddd" in lines[1]


def test_migration_ddl_is_auto_apply_allowlisted() -> None:
    """Bundled migration must auto-apply (no GRANT / DO statements); grants are the hand file."""
    from orion import sql_migration_drift as drift

    repo = Path(__file__).resolve().parents[3]
    text = (repo / "services/orion-sql-db/manual_migration_orion_project_v1.sql").read_text()
    statements = [s.text.strip().upper() for s in drift.split_statements(text)]
    assert not any(s.startswith("GRANT") or s.startswith("DO ") for s in statements)
    assert drift.auto_apply_refusals(text, existing_tables=set()) == []


def test_kill_switch(store: project.MemoryStore, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(project.ENABLED_ENV, "off")
    with pytest.raises(project.ProjectError, match="disabled"):
        project.open_project(
            "Nope", "Should not open when the kill switch is off.",
            store=store, root=root, socket_paths=[], docker_host=DOOR,
        )


def test_parse_open_args() -> None:
    assert project.parse_open_args(["Title", "--why", "Because I care about this."]) == (
        "Title", "Because I care about this.",
    )
    with pytest.raises(project.ProjectError):
        project.parse_open_args(["Title"])


def test_cli_open_writes_file(store: project.MemoryStore, root: Path, tmp_path: Path,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "home"))
    text = dig.cmd_project(
        ["open", "Sky trail", "--why", "I want a lasting map of hops."],
        dig.Out("test-dig"),
        store=store, root=root, socket_paths=[], docker_host=DOOR,
    )
    assert "opened proj_" in text
    assert store.count_active() == 1
    assert "full: " in text


def test_help_lists_project() -> None:
    assert "project open" in dig.HELP


class _FakeCursor:
    def __init__(self, fetchone_rows: list, fetchall_rows: list | None = None) -> None:
        self._fetchone_rows = list(fetchone_rows)
        self._fetchall_rows = list(fetchall_rows or [])
        self.rowcount = 1
        self.executed: list[tuple] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: object = None) -> None:
        self.executed.append((sql, params))

    def fetchone(self):
        return self._fetchone_rows.pop(0) if self._fetchone_rows else None

    def fetchall(self):
        return list(self._fetchall_rows)


class _FakeConn:
    """Tracks commit/rollback/close; proves PsqlStore closes the socket."""

    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


def test_psql_store_closes_connection_on_count_and_insert() -> None:
    """Wall/cap tests use MemoryStore; this covers the live write path's close."""
    cur = _FakeCursor(fetchone_rows=[(1,)])
    conn = _FakeConn(cur)
    store = project.PsqlStore(dsn="postgresql://unused", runner=lambda: conn)
    assert store.count_active() == 1
    assert conn.commits == 1
    assert conn.closed is True

    cur2 = _FakeCursor(fetchone_rows=[])
    conn2 = _FakeConn(cur2)
    store2 = project.PsqlStore(dsn="postgresql://unused", runner=lambda: conn2)
    row = project.ProjectRow(
        project_id="proj_eeeeeeeeeeee", title="T", why="Because lasting work needs a home.",
        status="active", workdir="/tmp/x", opened_at="2026-12-06T00:00:00+00:00",
    )
    store2.insert(row)
    assert conn2.commits == 1
    assert conn2.closed is True


def test_psql_store_closes_connection_on_query_error() -> None:
    class BoomCursor(_FakeCursor):
        def execute(self, sql: str, params: object = None) -> None:
            raise RuntimeError("db down")

    conn = _FakeConn(BoomCursor(fetchone_rows=[]))
    store = project.PsqlStore(dsn="postgresql://unused", runner=lambda: conn)
    with pytest.raises(RuntimeError, match="db down"):
        store.count_active()
    assert conn.closed is True
    assert conn.rollbacks == 1
