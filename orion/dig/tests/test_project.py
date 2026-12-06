"""`dig project` (safe-sandbox Swing B slice 1): Orion's project folders behind the wall."""
from __future__ import annotations

import json
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig import project as pr
from orion.schemas.orion_project import OrionProjectV1

DOOR_HOST = "tcp://orion-athena-docker-door:2375"
NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


class FakePsql:
    def __init__(self, rows: list[dict] | None = None) -> None:
        self.rows = rows or []
        self.queries: list[str] = []

    def run(self, sql: str, flags: list[str]) -> tuple[str, int]:
        self.queries.append(sql)
        if "count(*)" in sql.lower():
            n = sum(1 for r in self.rows if r.get("status") == "active")
            return f"n\n{n}\n", 0
        if "row_to_json" in sql:
            if "WHERE project_id" in sql:
                pid = sql.split("'", 2)[1]
                hit = [r for r in self.rows if r.get("project_id") == pid]
                rows = hit
            else:
                rows = list(self.rows)
            return "".join(json.dumps(r) + "\n" for r in rows), 0
        if "WHERE project_id" in sql:
            pid = sql.split("'", 2)[1]
            hit = [r for r in self.rows if r.get("project_id") == pid]
            rows = hit
        else:
            rows = list(self.rows)
        cols = ("project_id", "title", "why", "status", "workdir", "opened_at",
                "closed_at", "last_step_corr", "opened_corr")
        lines = [",".join(cols)]
        for row in rows:
            lines.append(",".join(f'"{row.get(c) or ""}"' for c in cols))
        return "\n".join(lines) + "\n", 0


@pytest.fixture
def dig_home(tmp_path: Path) -> Path:
    return tmp_path / "home"


def _wall_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKER_HOST", DOOR_HOST)
    monkeypatch.setattr(pr, "SOCKET_PATHS", ("/no/such/docker.sock",))


def test_wall_refuses_when_a_socket_exists(tmp_path: Path) -> None:
    sock_path = tmp_path / "docker.sock"
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(sock_path))
    try:
        assert not pr.wall_up([str(sock_path)], DOOR_HOST)
    finally:
        s.close()


def test_wall_refuses_wrong_docker_host() -> None:
    assert not pr.wall_up([], "tcp://redis:2375")


def test_wall_is_up_with_door_host_and_no_socket() -> None:
    assert pr.wall_up([], DOOR_HOST)


def test_open_refuses_when_disabled(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    monkeypatch.setenv("ORION_DIG_PROJECT_ENABLED", "false")
    with pytest.raises(pr.ProjectError, match="disabled"):
        pr.cmd_open("My title", "because", FakePsql(), dig_home, publish=lambda _e: None, now=NOW)


def test_open_refuses_when_wall_down(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKER_HOST", "tcp://wrong:2375")
    with pytest.raises(pr.ProjectError, match="wall"):
        pr.cmd_open("My title", "because", FakePsql(), dig_home, publish=lambda _e: None, now=NOW)


def test_open_refuses_a_fourth_active_project(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    active = [{"project_id": f"proj_{i:012x}", "status": "active", "title": "t", "why": "w",
               "workdir": "", "opened_at": NOW.isoformat(), "closed_at": "", "last_step_corr": "",
               "opened_corr": ""}
              for i in range(3)]
    with pytest.raises(pr.ProjectError, match="3 active"):
        pr.cmd_open("Fourth", "why", FakePsql(active), dig_home, publish=lambda _e: None, now=NOW)


def test_open_refuses_when_disk_and_db_together_hit_cap(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mirror lag: two DB actives + one on-disk folder still blocks a third open."""
    _wall_ok(monkeypatch)
    disk_id = "proj_aaaaaaaaaaaa"
    folder = dig_home / "projects" / disk_id
    folder.mkdir(parents=True)
    (folder / ".git").mkdir()
    active = [{"project_id": f"proj_{i:012x}", "status": "active", "title": "t", "why": "w",
               "workdir": "", "opened_at": NOW.isoformat(), "closed_at": "", "last_step_corr": "",
               "opened_corr": ""}
              for i in (1, 2)]
    with pytest.raises(pr.ProjectError, match="3 active"):
        pr.cmd_open("Third", "why", FakePsql(active), dig_home, publish=lambda _e: None, now=NOW)


def test_closed_project_folders_do_not_block_new_opens(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Orion round 2: close keeps folders; those must not count as active."""
    _wall_ok(monkeypatch)
    store = FakePsql([])

    def capture(ev: OrionProjectV1) -> None:
        payload = ev.model_dump(mode="json")
        for i, row in enumerate(store.rows):
            if row.get("project_id") == ev.project_id:
                store.rows[i] = payload
                return
        store.rows.append(payload)

    for i in range(3):
        pr.cmd_open(f"P{i}", "why", store, dig_home, publish=capture, now=NOW)
    assert len(store.rows) == 3
    for row in list(store.rows):
        pr.cmd_close(row["project_id"], store, publish=capture, now=NOW)
    assert all(r["status"] == "closed" for r in store.rows)
    # Folders still on disk with .git
    assert len(list((dig_home / "projects").iterdir())) == 3
    lines, body = pr.cmd_open("Fourth", "why", store, dig_home, publish=capture, now=NOW)
    assert "opened" in lines[0].lower()
    assert sum(1 for r in store.rows if r["status"] == "active") == 1
    assert body["status"] == "active"


def test_open_records_opened_corr_from_turn_env(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-abc-123")
    sent: list[OrionProjectV1] = []
    pr.cmd_open("T", "why", FakePsql(), dig_home, publish=sent.append, now=NOW)
    assert sent[0].opened_corr == "turn-abc-123"


def test_open_creates_workdir_git_init_and_publishes(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    sent: list[OrionProjectV1] = []

    def capture(ev: OrionProjectV1) -> None:
        sent.append(ev)

    lines, body = pr.cmd_open('Sandbox "one"', "ship slice 1", FakePsql(), dig_home, publish=capture, now=NOW)
    assert sent and sent[0].status == "active" and sent[0].why == "ship slice 1"
    workdir = Path(sent[0].workdir)
    assert workdir.is_dir() and (workdir / ".git").is_dir()
    assert workdir.resolve().is_relative_to((dig_home / "projects").resolve())
    assert "opened" in lines[0].lower() and body["project_id"] == sent[0].project_id


def test_open_removes_workdir_when_publish_fails(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)

    def boom(_ev: OrionProjectV1) -> None:
        raise RuntimeError("bus down")

    with pytest.raises(RuntimeError, match="bus down"):
        pr.cmd_open("Broken", "why", FakePsql(), dig_home, publish=boom, now=NOW)
    assert not (dig_home / "projects").exists() or not any((dig_home / "projects").iterdir())


def test_list_and_close_round_trip(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    row = {
        "project_id": "proj_abc123def456",
        "title": "T",
        "why": "w",
        "status": "active",
        "workdir": str(dig_home / "projects" / "proj_abc123def456"),
        "opened_at": NOW.isoformat(),
        "closed_at": "",
        "last_step_corr": "",
    }
    store = FakePsql([row])
    sent: list[OrionProjectV1] = []

    def capture(ev: OrionProjectV1) -> None:
        sent.append(ev)
        store.rows = [ev.model_dump(mode="json")]

    lines, body = pr.cmd_list(store, dig_home)
    assert "proj_abc123def456" in lines[1]
    assert body["folders_without_rows"] == []  # no on-disk folder yet
    close_lines, closed = pr.cmd_close("proj_abc123def456", store, publish=capture, now=NOW)
    assert sent[0].status == "closed" and sent[0].closed_at is not None
    assert "closed" in close_lines[0].lower()
    assert closed["status"] == "closed" and closed.get("mirror_confirmed") is True
    assert "proj_abc123def456" in close_lines[0]
    assert not any("UNCONFIRMED" in line for line in close_lines)


def test_close_prints_unconfirmed_when_mirror_lags(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    row = {
        "project_id": "proj_abc123def456",
        "title": "T",
        "why": "w",
        "status": "active",
        "workdir": "/tmp/x",
        "opened_at": NOW.isoformat(),
        "closed_at": "",
        "last_step_corr": "",
    }
    store = FakePsql([row])
    lines, body = pr.cmd_close("proj_abc123def456", store, publish=lambda _e: None, now=NOW)
    unconfirmed = [line for line in lines if "UNCONFIRMED" in line]
    assert unconfirmed and "waited 1.6s" in unconfirmed[0]
    assert body.get("mirror_confirmed") is False


def test_close_publish_preserves_multiline_why(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    why = "first paragraph\n\nsecond paragraph"
    store = FakePsql([])

    def capture(ev: OrionProjectV1) -> None:
        payload = ev.model_dump(mode="json")
        for i, row in enumerate(store.rows):
            if row.get("project_id") == ev.project_id:
                store.rows[i] = payload
                return
        store.rows.append(payload)

    _lines, opened = pr.cmd_open("Multiline", why, store, dig_home, publish=capture, now=NOW)
    close_sent: list[OrionProjectV1] = []

    def on_close(ev: OrionProjectV1) -> None:
        close_sent.append(ev)
        capture(ev)

    pr.cmd_close(opened["project_id"], store, publish=on_close, now=NOW)
    assert close_sent and close_sent[0].why == why and close_sent[0].title == "Multiline"


def test_list_reports_row_without_folder_when_closed(dig_home: Path) -> None:
    row = {
        "project_id": "proj_dddddddddddd",
        "title": "gone",
        "why": "w",
        "status": "closed",
        "workdir": "/tmp/missing",
        "opened_at": NOW.isoformat(),
        "closed_at": NOW.isoformat(),
        "last_step_corr": "",
        "opened_corr": "",
    }
    lines, body = pr.cmd_list(FakePsql([row]), dig_home)
    assert "row-without-folder proj_dddddddddddd" in lines
    assert body["rows_without_folders"] == ["proj_dddddddddddd"]


def test_list_reports_folder_without_row(dig_home: Path) -> None:
    orphan = dig_home / "projects" / "proj_bbbbbbbbbbbb"
    orphan.mkdir(parents=True)
    (orphan / ".git").mkdir()
    lines, body = pr.cmd_list(FakePsql([]), dig_home)
    assert "folder-without-row proj_bbbbbbbbbbbb" in lines
    assert body["folders_without_rows"] == ["proj_bbbbbbbbbbbb"]


def test_list_reports_stray_folder_without_git(dig_home: Path) -> None:
    debris = dig_home / "projects" / "proj_cccccccccccc"
    debris.mkdir(parents=True)
    lines, body = pr.cmd_list(FakePsql([]), dig_home)
    assert "stray-folder proj_cccccccccccc" in lines
    assert body["stray_folders"] == ["proj_cccccccccccc"]


def test_git_init_failure_removes_workdir(dig_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)

    def boom(workdir: Path) -> None:
        raise subprocess.CalledProcessError(1, ["git", "init"], stderr="nope")

    monkeypatch.setattr(pr, "_git_init", boom)
    with pytest.raises(pr.ProjectError, match="git init failed"):
        pr.cmd_open("X", "why", FakePsql(), dig_home, publish=lambda _e: None, now=NOW)
    root = dig_home / "projects"
    assert not root.exists() or not any(root.iterdir())


def test_socket_paths_match_door_and_governor_names() -> None:
    """Pin dig's self-check paths to the door/governor socket basenames (Orion review Q2)."""
    from pathlib import Path as P

    root = P(__file__).resolve().parents[3]
    door = (root / "services/orion-docker-door/app/door.py").read_text(encoding="utf-8")
    assert 'RUNTIME_SOCKET_NAMES = frozenset({"docker.sock", "containerd.sock"})' in door
    gov = (root / "services/orion-harness-governor/tests/test_governor_docker_wall.py").read_text()
    assert 'SOCKET_NAMES = ("docker.sock", "containerd.sock")' in gov
    basenames = {P(p).name for p in pr.SOCKET_PATHS}
    assert basenames <= {"docker.sock", "containerd.sock"}
    assert "docker.sock" in basenames




def test_cli_project_open_list_close(dig_home: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    _wall_ok(monkeypatch)
    monkeypatch.setenv("ORION_DIG_HOME", str(dig_home))
    store: list[dict] = []
    published: list[OrionProjectV1] = []

    def capture(ev: OrionProjectV1) -> None:
        published.append(ev)
        payload = ev.model_dump(mode="json")
        for i, row in enumerate(store):
            if row.get("project_id") == ev.project_id:
                store[i] = payload
                return
        store.append(payload)

    monkeypatch.setattr(pr, "_publish_bus", capture)
    monkeypatch.setattr("orion.dig.__main__._project_psql", lambda: FakePsql(store))

    assert dig.main(["project", "open", "Alpha", "--why", "try it"]) == 0
    pid = published[-1].project_id
    out = capsys.readouterr().out
    assert "opened" in out.lower()
    capsys.readouterr()
    assert dig.main(["project", "list"]) == 0
    assert pid in capsys.readouterr().out
    capsys.readouterr()
    assert dig.main(["project", "close", pid]) == 0
    assert capsys.readouterr().out.lower().startswith("closed")


def test_help_lists_project() -> None:
    assert "project open" in dig.HELP and "project list|close" in dig.HELP