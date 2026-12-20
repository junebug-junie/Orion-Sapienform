"""`dig project` (safe-sandbox Swing B slice 1): Orion's project folders behind the wall."""
from __future__ import annotations

import json
import socket
import subprocess
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.dig import project as pr
from orion.schemas.orion_project import OrionProjectV1

DOOR_HOST = "tcp://orion-athena-docker-door:2375"
NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)


def _unaligned_tuples(flags: list[str]) -> bool:
    letters = "".join(f[1:] for f in flags if f.startswith("-") and not f.startswith("--"))
    return "A" in letters and "t" in letters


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
            if not _unaligned_tuples(flags):
                # What real psql prints without -A -t: a padded header, a rule, " {...}" rows, a count.
                body = "".join(f" {json.dumps(r)}\n" for r in rows)
                return f" row_to_json \n-------------\n{body}({len(rows)} rows)\n", 0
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
    monkeypatch.setenv(pr.PROJECTS_ROOT_ENV, str(dig_home / "projects"))  # live: /mnt/orion-fcc + /projects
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
    assert "project open" in dig.HELP and "project list|steps|close" in dig.HELP


# --- Slice 2: slots, step rows, git head ------------------------------------


def test_assert_workdir_under_root_refuses_escape(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    root.mkdir(parents=True)
    outside = tmp_path / "outside" / "proj_cccccccccccc"
    outside.parent.mkdir(parents=True)
    with pytest.raises(pr.ProjectError, match="not under projects root"):
        pr.assert_workdir_under_root(outside, root)


def test_step_migration_is_auto_apply_allowlisted() -> None:
    """Slice 2: step table + active_slot check/index, still on the additive allowlist."""
    from orion import sql_migration_drift as drift

    repo = Path(__file__).resolve().parents[3]
    text = (repo / "services/orion-sql-db/manual_migration_orion_project_v2.sql").read_text()
    statements = [s.text.strip().upper() for s in drift.split_statements(text)]
    assert not any(s.startswith("GRANT") or s.startswith("DO ") for s in statements)
    # Live shape: orion_project already exists, the step table does not.
    assert drift.auto_apply_refusals(text, existing_tables={"orion_project"}) == []
    assert drift.auto_apply_refusals(text, existing_tables=set()) == []
    assert "ORION_PROJECT_STEP" in " ".join(statements)
    assert "ACTIVE_SLOT" in " ".join(statements)
    assert any("CONCURRENTLY" in s and "UQ_ORION_PROJECT_ACTIVE_SLOT" in s for s in statements)
    assert any("NOT VALID" in s and "ORION_PROJECT_ACTIVE_SLOT_CK" in s for s in statements)
    v3 = (repo / "services/orion-sql-db/manual_migration_orion_project_v3.sql").read_text()
    assert drift.auto_apply_refusals(v3, existing_tables={"orion_project", "orion_project_step"}) == []
    assert "ADD COLUMN IF NOT EXISTS workdir" in v3
    assert "VALIDATE CONSTRAINT" in v3
    v4 = (repo / "services/orion-sql-db/manual_migration_orion_project_v4.sql").read_text()
    assert drift.auto_apply_refusals(v4, existing_tables={"orion_project", "orion_project_step"}) == []
    assert "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uq_orion_project_step_correlation" in v4
    assert "VALIDATE CONSTRAINT orion_project_active_slot_ck" in v4
    v5 = (repo / "services/orion-sql-db/manual_migration_orion_project_v5.sql").read_text()
    assert drift.auto_apply_refusals(v5, existing_tables={"orion_project", "orion_project_step"}) == []
    # Every column the store writes past v3 is in v5, and Hub is the service that must wait for it.
    for column in pr._STEP_COLS.split(", ")[8:]:
        assert f"ADD COLUMN IF NOT EXISTS {column} " in v5
    assert v5.startswith("-- ORION-MIGRATION-REQUIRED-BY: orion-hub\n")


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
    store = pr.PsqlStore(dsn="postgresql://unused", runner=lambda: conn)
    assert store.count_active() == 1
    assert conn.commits == 1
    assert conn.closed is True

    cur2 = _FakeCursor(fetchone_rows=[])
    conn2 = _FakeConn(cur2)
    store2 = pr.PsqlStore(dsn="postgresql://unused", runner=lambda: conn2)
    row = pr.ProjectRow(
        project_id="proj_eeeeeeeeeeee", title="T", why="Because lasting work needs a home.",
        status="active", workdir="/tmp/x", opened_at="2026-12-06T00:00:00+00:00",
    )
    store2.insert(row)
    assert conn2.commits == 1
    assert conn2.closed is True


def _active_row(pid: str, *, title: str = "T") -> pr.ProjectRow:
    return pr.ProjectRow(
        project_id=pid, title=title, why="Because lasting work needs a home.",
        status="active", workdir=f"/mnt/orion-fcc/projects/{pid}",
        opened_at="2026-12-06T00:00:00+00:00",
    )


def test_memory_store_assigns_slots_and_refuses_a_fourth() -> None:
    store = pr.MemoryStore()
    ids = ("proj_111111111111", "proj_222222222222", "proj_333333333333")
    for pid in ids:
        store.insert(_active_row(pid))
    assert [r.active_slot for r in store.rows] == [1, 2, 3]
    with pytest.raises(pr.ProjectError, match="active_slot"):
        store.insert(_active_row("proj_444444444444"))
    assert store.count_active() == 3


def test_close_frees_slot_for_the_next_open() -> None:
    store = pr.MemoryStore()
    store.insert(_active_row("proj_111111111111"))
    assert store.close("proj_111111111111", "2026-12-06T01:00:00+00:00") is True
    assert store.rows[0].active_slot is None
    store.insert(_active_row("proj_222222222222"))
    assert store.rows[1].active_slot == 1


def test_step_close_from_heads_and_record() -> None:
    produced, artifact, note = pr.step_close_from_heads("aaa111", "bbb222")
    assert (produced, artifact, note) == (1, "bbb222", None)
    produced, artifact, note = pr.step_close_from_heads("aaa111", "aaa111")
    assert (produced, artifact, note) == (0, None, "no lasting trace")
    produced, artifact, note = pr.step_close_from_heads(None, "  ")
    assert produced == 0 and note == "no lasting trace"
    # Empty repo before the step (known empty), then a commit: produced.
    produced, artifact, note = pr.step_close_from_heads("", "abc123", before_known=True)
    assert produced == 1 and artifact == "abc123"
    # Unread before-HEAD must not credit a later hash to this step.
    produced, artifact, note = pr.step_close_from_heads(None, "abc123", before_known=False)
    assert produced == 0 and note == "before head unread"

    store = pr.MemoryStore()
    store.insert(_active_row("proj_111111111111"))
    step = pr.close_project_step(store, "proj_111111111111", "corr-1", "aaa111", "bbb222")
    assert step.produced == 1 and step.artifact == "bbb222" and step.note == "(files unread)"
    assert store.rows[0].last_step_corr == "corr-1"
    assert store.steps[0].step_id.startswith("step_")
    quiet = pr.close_project_step(store, "proj_111111111111", "corr-2", "bbb222", "bbb222")
    assert quiet.produced == 0 and quiet.note == "no lasting trace" and quiet.artifact is None
    assert store.rows[0].last_step_corr == "corr-2"
    assert store.step_by_correlation("corr-1").artifact == "bbb222"
    assert store.step_by_correlation("missing") is None
    assert store.last_artifact("proj_111111111111") == "bbb222"


def test_git_head_and_before_head_fallback() -> None:
    class _Proc:
        def __init__(self, code, out):
            self.returncode, self.stdout = code, out

    assert pr.git_head("/tmp/p", run=lambda *a, **k: _Proc(0, "abc1234\n")) == "abc1234"
    assert pr.git_head("/tmp/p", run=lambda *a, **k: _Proc(1, "")) is None
    assert pr.git_head("", run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran"))) is None
    assert pr.resolve_before_head("aaa1111", "old") == ("aaa1111", True)
    assert pr.resolve_before_head(None, "oldhash", captured_ok=False) == ("oldhash", True)
    assert pr.resolve_before_head("  ", None, captured_ok=True) == (None, True)
    assert pr.resolve_before_head(None, None, captured_ok=False) == (None, False)
    assert pr.git_head_status("/tmp/p", run=lambda *a, **k: _Proc(0, "abc1234\n")) == ("ok", "abc1234")
    assert pr.git_head_status("/tmp/p", run=lambda *a, **k: _Proc(1, "")) == ("empty", None)
    # 128 is fatal (missing folder), not an empty repo.
    assert pr.git_head_status("/tmp/missing", run=lambda *a, **k: _Proc(128, "")) == ("error", None)
    assert pr.git_head("/tmp/missing", run=lambda *a, **k: _Proc(128, "")) is None


def test_git_head_status_reads_files_and_does_not_run_repo_hooks(tmp_path: Path) -> None:
    """A checkout Orion can rewrite must not invoke git (hooks, fsmonitor, protocol helpers)."""
    head = "abcdef1234567890"

    def refuse(*_a, **_k):
        raise AssertionError("git must not run inside a checkout")

    repo = tmp_path / "proj"
    git = repo / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "hooks").mkdir()
    (git / "hooks" / "post-checkout").write_text("#!/bin/sh\necho ran\n")
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text(head + "\n")
    assert pr.git_head_status(str(repo), run=refuse) == ("ok", head)

    detached = tmp_path / "detached"
    (detached / ".git").mkdir(parents=True)
    (detached / ".git" / "HEAD").write_text(head + "\n")
    assert pr.git_head_status(str(detached), run=refuse) == ("ok", head)

    unborn = tmp_path / "unborn"
    (unborn / ".git").mkdir(parents=True)
    (unborn / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    assert pr.git_head_status(str(unborn), run=refuse) == ("empty", None)

    packed = tmp_path / "packed"
    (packed / ".git").mkdir(parents=True)
    (packed / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (packed / ".git" / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled sorted\n"
        f"{head} refs/heads/main\n"
        "^1234567890abcdef\n"
    )
    assert pr.git_head_status(str(packed), run=refuse) == ("ok", head)

    real = tmp_path / "gitdir"
    real.mkdir()
    (real / "HEAD").write_text(head + "\n")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {real}\n")
    assert pr.git_head_status(str(linked), run=refuse) == ("ok", head)

    bad = tmp_path / "bad"
    (bad / ".git").mkdir(parents=True)
    (bad / ".git" / "HEAD").write_text("ref: refs/../../etc/passwd\n")
    assert pr.git_head_status(str(bad), run=refuse) == ("error", None)

    bare = tmp_path / "not-a-repo"
    bare.mkdir()
    seen: dict = {}

    def capture(cmd, **kw):
        seen["cmd"] = list(cmd)
        seen["env"] = kw.get("env") or {}
        return type("P", (), {"returncode": 128, "stdout": ""})()

    assert pr.git_head_status(str(bare), run=capture) == ("error", None)
    cmd = seen["cmd"]
    assert cmd[0] == "git"
    assert "core.fsmonitor=" in cmd
    assert "core.hooksPath=/dev/null" in cmd
    assert "protocol.ext.allow=never" in cmd
    assert "-C" in cmd and "rev-parse" in cmd
    assert seen["env"].get("GIT_CONFIG_COUNT") == "0"


def test_readonly_grant_does_not_authorize_the_step_close() -> None:
    """Hub writes via HUB_PG_DSN (orion_hub in .env_example, mapped into RECALL_PG_DSN in compose). orion_readonly is select-only."""
    repo = Path(__file__).resolve().parents[3]
    grant = (repo / "scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql").read_text()
    example = (repo / "services/orion-hub/.env_example").read_text()
    compose = (repo / "services/orion-hub/docker-compose.yml").read_text()
    assert "HUB_PG_DSN=postgresql://orion_hub:@" in example
    assert "RECALL_PG_DSN=${HUB_PG_DSN:?" in compose
    assert "RECALL_PG_DSN" in grant and "postgres" in grant
    assert "REVOKE INSERT, UPDATE ON public.orion_project FROM orion_readonly" in grant
    assert "REVOKE UPDATE (last_step_corr) ON public.orion_project FROM orion_readonly" in grant
    assert "REVOKE INSERT ON public.orion_project_step FROM orion_readonly" in grant
    assert "GRANT SELECT ON public.orion_project TO orion_readonly" in grant
    assert "GRANT SELECT ON public.orion_project_step TO orion_readonly" in grant
    assert "GRANT INSERT" not in grant
    assert "GRANT UPDATE" not in grant


# --- commit info from objects + run-window credit (#4707 / #4714) ------------------------------

_SHA = "0123456789abcdef0123456789abcdef01234567"


def _write_loose_commit(git_dir: Path, sha: str, subject: str, committer_epoch: int) -> None:
    body = (
        f"tree {'2' * 40}\n"
        f"author Orion <orion@local> {committer_epoch} -0700\n"
        f"committer Orion <orion@local> {committer_epoch} -0700\n\n{subject}\n"
    )
    raw = f"commit {len(body)}\x00{body}".encode()
    obj = git_dir / "objects" / sha[:2] / sha[2:]
    obj.parent.mkdir(parents=True)
    obj.write_bytes(zlib.compress(raw))


def test_read_commit_info_reads_loose_object_without_git(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    git = repo / ".git"
    (git / "refs").mkdir(parents=True)
    (git / "HEAD").write_text(f"{_SHA}\n")
    _write_loose_commit(git, _SHA, "vision game: three round kinds", 1764900000)

    def refuse(*_a, **_k):
        raise AssertionError("git must not run inside a checkout")

    info = pr.read_commit_info(str(repo), _SHA, run=refuse)
    assert info["subject"] == "vision game: three round kinds"
    assert info["committer_at"] == datetime.fromtimestamp(1764900000, timezone.utc)


def test_read_commit_info_follows_a_linked_worktree_to_shared_objects(tmp_path: Path) -> None:
    # A `git worktree add` folder: .git is a gitdir: file; objects live in the main .git,
    # named by the worktree gitdir's commondir file (review finding on PR #4776).
    main_git = tmp_path / "main" / ".git"
    wt_git = main_git / "worktrees" / "proj"
    wt_git.mkdir(parents=True)
    (wt_git / "commondir").write_text("../..\n")
    (wt_git / "HEAD").write_text(f"{_SHA}\n")
    _write_loose_commit(main_git, _SHA, "linked worktree commit", 1764900000)
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / ".git").write_text(f"gitdir: {wt_git}\n")

    def refuse(*_a, **_k):
        raise AssertionError("git must not run inside a checkout")

    info = pr.read_commit_info(str(repo), _SHA, run=refuse)
    assert info is not None and info["subject"] == "linked worktree commit"


def test_read_commit_info_accepts_sha256_ids(tmp_path: Path) -> None:
    sha = "ab" * 32
    git = tmp_path / "proj" / ".git"
    (git / "refs").mkdir(parents=True)
    _write_loose_commit(git, sha, "sha256 repo commit", 1764900000)
    info = pr.read_commit_info(str(tmp_path / "proj"), sha, run=lambda *a, **k: None)
    assert info is not None and info["subject"] == "sha256 repo commit"


def test_read_commit_info_packs_and_bad_input_stay_unread(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    git = repo / ".git"
    (git / "refs").mkdir(parents=True)
    (git / "HEAD").write_text(f"{_SHA}\n")

    def refuse(*_a, **_k):
        raise AssertionError("git must not run inside a checkout")

    # A commit only in a pack has no loose object: unread, and git still does not run.
    assert pr.read_commit_info(str(repo), _SHA, run=refuse) is None
    assert pr.read_commit_info(str(repo), "not-a-sha", run=refuse) is None
    assert pr.read_commit_info(str(tmp_path / "nowhere"), _SHA, run=refuse) is None

    # A loose object that inflates past the ceiling is unread, not parsed in pieces.
    bomb = zlib.compress((f"commit 9\x00tree {'2' * 40}\n\n" + "x" * (pr._COMMIT_OBJ_MAX + 10)).encode())
    obj = git / "objects" / _SHA[:2] / _SHA[2:]
    obj.parent.mkdir(parents=True, exist_ok=True)
    obj.write_bytes(bomb)
    assert obj.stat().st_size <= pr._COMMIT_OBJ_MAX  # small on disk, huge inflated
    assert pr.read_commit_info(str(repo), _SHA, run=refuse) is None


def test_read_commit_info_outside_a_checkout_uses_hardened_git(tmp_path: Path) -> None:
    folder = tmp_path / "plain"
    folder.mkdir()
    seen: dict = {}

    def capture(cmd, **kw):
        seen["cmd"] = list(cmd)
        seen["env"] = kw.get("env") or {}
        return type("P", (), {"returncode": 0, "stdout": f"the subject\x001764900000\n"})()

    info = pr.read_commit_info(str(folder), _SHA, run=capture)
    assert info["subject"] == "the subject"
    assert info["committer_at"] == datetime.fromtimestamp(1764900000, timezone.utc)
    cmd = seen["cmd"]
    assert cmd[0] == "git" and "show" in cmd and "-s" in cmd
    assert "core.hooksPath=/dev/null" in cmd
    assert seen["env"].get("GIT_CONFIG_COUNT") == "0"


def test_credit_commit_in_window() -> None:
    start = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    end = datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc)
    inside = datetime(2026, 12, 8, 16, 12, tzinfo=timezone.utc)
    assert pr.credit_commit_in_window(inside, window_start=start, window_end=end) == "credit"
    # A commit clocked before the run was created is another turn's work (#4714).
    before = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
    assert pr.credit_commit_in_window(before, window_start=start, window_end=end) == "outside"
    after = datetime(2026, 12, 8, 17, 0, tzinfo=timezone.utc)
    assert pr.credit_commit_in_window(after, window_start=start, window_end=end) == "outside"
    # The end is the terminal event, written after the turn; only clock skew is tolerated there.
    late_skew = end + timedelta(seconds=pr.WINDOW_END_SLACK_SEC - 5)
    assert pr.credit_commit_in_window(late_skew, window_start=start, window_end=end) == "credit"
    too_late = end + timedelta(seconds=pr.WINDOW_END_SLACK_SEC + 5)
    assert pr.credit_commit_in_window(too_late, window_start=start, window_end=end) == "outside"
    # A few minutes of clock skew is tolerated; the run record and the committer clock differ.
    skewed = start - timedelta(seconds=pr.WINDOW_SLACK_SEC - 5)
    assert pr.credit_commit_in_window(skewed, window_start=start, window_end=end) == "credit"
    # Unknown clock or unknown window never assumes inside.
    assert pr.credit_commit_in_window(None, window_start=start, window_end=end) == "unknown"
    assert pr.credit_commit_in_window(inside, window_start=None, window_end=end) == "unknown"
    assert pr.credit_commit_in_window(inside, window_start=start, window_end=None) == "unknown"


def test_step_close_from_commit_subject_and_window() -> None:
    start = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    end = datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc)
    inside = {"subject": "vision game: three round kinds",
              "committer_at": datetime(2026, 12, 8, 16, 12, tzinfo=timezone.utc)}
    produced, artifact, note = pr.step_close_from_commit("aaa111", "bbb222", inside,
                                                         window_start=start, window_end=end)
    assert (produced, artifact, note) == (1, "bbb222", 'commit: "vision game: three round kinds"')

    # Done-when for #4714: a commit made before the run started is not credited to the step.
    old = {"subject": "someone else's work",
           "committer_at": datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)}
    produced, artifact, note = pr.step_close_from_commit("aaa111", "bbb222", old,
                                                         window_start=start, window_end=end)
    assert (produced, artifact) == (0, None)
    # The row keeps its own evidence: produced 0 has no artifact column for the refused commit,
    # and the run window is in tables Orion's read role cannot read (Orion r2 on PR #4776, q2, q5).
    assert note == ("outside: bbb222 clocked 2026-12-08T15:00:00Z; "
                    "window 2026-12-08T16:00:00Z to 2026-12-08T16:30:00Z")
    assert note.startswith(pr.OUT_OF_WINDOW_NOTE)

    # Unread commit (packed, missing, git failed): credited on the head change, and the note says so.
    produced, artifact, note = pr.step_close_from_commit("aaa111", "bbb222", None,
                                                         window_start=start, window_end=end)
    assert produced == 1 and artifact == "bbb222" and note == pr._UNTRUSTED_NOTE

    # Read but no subject line: a different note from "unread" (Orion r1 on PR #4776, q6).
    blank = {"subject": "", "committer_at": datetime(2026, 12, 8, 16, 12, tzinfo=timezone.utc)}
    produced, artifact, note = pr.step_close_from_commit("aaa111", "bbb222", blank,
                                                         window_start=start, window_end=end)
    assert produced == 1 and note == pr.NO_SUBJECT_NOTE

    # Read subject, unread clock: the subject rides, and the note says the window was not checked.
    produced, artifact, note = pr.step_close_from_commit(
        "aaa111", "bbb222", {"subject": "built it", "committer_at": None},
        window_start=start, window_end=end)
    assert produced == 1 and note == 'commit: "built it"' + pr.WINDOW_UNCHECKED_SUFFIX

    # No trace stays no trace; the commit read never invents a produced.
    produced, artifact, note = pr.step_close_from_commit("aaa111", "aaa111", inside,
                                                         window_start=start, window_end=end)
    assert (produced, artifact, note) == (0, None, "no lasting trace")


class _StepPsql:
    def __init__(self, rows: list[dict], code: int = 0, out: str = "") -> None:
        self.rows, self.code, self.out, self.queries = rows, code, out, []

    def run(self, sql: str, flags: list[str]) -> tuple[str, int]:
        self.queries.append((sql, flags))
        if self.code:
            return self.out, self.code
        return "".join(json.dumps(r) + "\n" for r in self.rows), 0


def test_every_note_the_closer_writes_has_a_census_kind() -> None:
    """Orion r2 on PR #4776, q4: if a note's wording changes and the census is not told, it
    counts as "other". This walks every close rule and fails on "other"."""
    start = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    end = datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc)
    inside = datetime(2026, 12, 8, 16, 12, tzinfo=timezone.utc)
    closes = {
        "subject quoted": pr.step_close_from_commit(
            "a", "b", {"subject": "built it", "committer_at": inside}, window_start=start, window_end=end),
        "subject quoted, window unchecked": pr.step_close_from_commit(
            "a", "b", {"subject": "built it", "committer_at": None}, window_start=start, window_end=end),
        "no subject line": pr.step_close_from_commit(
            "a", "b", {"subject": "", "committer_at": inside}, window_start=start, window_end=end),
        "no subject line, window unchecked": pr.step_close_from_commit(
            "a", "b", {"subject": "", "committer_at": inside}, window_start=start, window_end=None),
        "commit unread": pr.step_close_from_commit("a", "b", None, window_start=start, window_end=end),
        "commit outside the window": pr.step_close_from_commit(
            "a", "b", {"subject": "x", "committer_at": start - timedelta(hours=2)},
            window_start=start, window_end=end),
        "before head unread": pr.step_close_from_commit("a", "b", None, before_known=False),
        "no lasting trace": pr.step_close_from_commit("a", "a", None),
    }
    for kind, (_produced, _artifact, note) in closes.items():
        assert pr.step_note_kind(note) == kind, note
    for kind, changed in (("plan only", {"PLAN.md": True}), ("commit changed no files", {})):
        assert pr.step_note_kind(pr.judge_step("a", "b", changed=changed).note) == kind
    for kind, (produced, _artifact, note) in closes.items():
        if produced:  # the same kinds when the changed files could not be read
            assert pr.step_note_kind(note + pr.FILES_UNREAD_SUFFIX) == kind and pr.files_unread(note + pr.FILES_UNREAD_SUFFIX)
    assert not pr.files_unread(pr.commit_subject_note("fix (files unread)"))
    # A subject that itself ends like the suffix or holds quotes is still a quoted subject.
    assert pr.step_note_kind(pr.commit_subject_note('say "hi" (window unchecked)')) == "subject quoted"
    assert pr.step_note_kind(None).startswith("empty")
    assert pr.step_note_kind("hand-written words") == pr.STEP_NOTE_OTHER


def test_project_steps_readme_names_every_census_kind() -> None:
    """Orion's review of PR #4971: the README must name every kind the census can print.

    ``window unchecked`` is a suffix, not a kind of its own.
    """
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    row = next(line for line in readme.splitlines() if line.startswith("| `project steps`"))
    for kind in (
        "subject quoted",
        "subject quoted, window unchecked",
        "no subject line",
        "no subject line, window unchecked",
        "commit unread",
        "commit outside the window",
        "before head unread",
        "no lasting trace",
        "plan only",
        "commit changed no files",
        "empty note",
        "other",
    ):
        assert kind in row, kind
    assert "not its own kind" in row
    assert "still prints, as 0" in row
    assert "blank note" in row


def test_project_steps_counts_notes_by_kind() -> None:
    rows = [
        {"step_id": "step_old", "project_id": "proj_aaa", "produced": 1, "note": None,
         "closed_at": "2026-12-08T04:31:20+00:00"},
        {"step_id": "step_a", "project_id": "proj_aaa", "produced": 1, "note": 'commit: "built it"',
         "closed_at": "2026-12-09T10:00:00+00:00"},
        {"step_id": "step_b", "project_id": "proj_bbb", "produced": 1, "note": 'commit: "more"',
         "closed_at": "2026-12-10T10:00:00+00:00"},
        {"step_id": "step_c", "project_id": "proj_ccc", "produced": 1, "note": pr._UNTRUSTED_NOTE,
         "closed_at": "2026-12-11T10:00:00+00:00"},
        {"step_id": "step_d", "project_id": "proj_ddd", "produced": 0, "note": pr.NO_TRACE_NOTE,
         "closed_at": "2026-12-12T10:00:00+00:00"},
    ]
    runner = _StepPsql(rows)
    lines, full = pr.run("steps", [], runner, Path("/unused"))
    assert lines[0] == "5 project step(s)"
    assert lines[1] == (
        "2 subject quoted (produced 2, newest 2026-12-10T10:00:00+00:00, step_b, proj_bbb)"
    )
    assert "1 commit unread (produced 1, newest 2026-12-11T10:00:00+00:00, step_c, proj_ccc)" in lines
    assert "1 no lasting trace (produced 0, newest 2026-12-12T10:00:00+00:00, step_d, proj_ddd)" in lines
    assert "0 commit outside the window" in lines
    assert "0 before head unread" in lines
    # A missing close time does not print a question mark that looks like a clock.
    blank = _StepPsql([{"step_id": "step_x", "project_id": "proj_x", "produced": 0,
                        "note": pr.NO_TRACE_NOTE, "closed_at": ""}])
    assert any("close time missing" in line for line in pr.run("steps", [], blank, Path("/unused"))[0])
    # An empty commit id does not look like a name. A real close always passes the after-HEAD.
    start = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    end = datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc)
    assert "commit id unread" in pr.out_of_window_note(
        None, start - timedelta(hours=2), start, end)
    assert "commit id unread" not in pr.out_of_window_note(
        "abc1234", start - timedelta(hours=2), start, end)
    # A zero "commit unread" must not also print the packed-after-gc warning.
    only_subject = _StepPsql([{
        "step_id": "step_s", "project_id": "proj_s", "produced": 1,
        "note": 'commit: "built it"', "closed_at": "2026-12-10T10:00:00+00:00",
    }])
    quiet = pr.run("steps", [], only_subject, Path("/unused"))[0]
    assert "0 commit unread" in quiet
    assert not any(line.startswith("commit unread: Hub could not") for line in quiet)
    assert any(line.startswith("commit unread: Hub could not read the commit") for line in lines)
    assert full["steps"] == 5 and full["kinds"]["subject quoted"]["count"] == 2
    # Read-only, bare rows, one statement.
    sql, flags = runner.queries[0]
    assert sql.lstrip().upper().startswith("SELECT") and "orion_project_step" in sql and "-At" in flags

    assert pr.run("steps", [], _StepPsql([]), Path("/unused"))[0] == ["no project steps yet"]
    assert pr.parse_subcommand(["steps"]) == ("steps", [])
    with pytest.raises(pr.ProjectError, match="takes no arguments"):
        pr.parse_subcommand(["steps", "extra"])
    denied = _StepPsql([], code=1, out="ERROR:  permission denied for table orion_project_step")
    with pytest.raises(pr.ProjectError, match="GRANT SELECT ON orion_project_step"):
        pr.run("steps", [], denied, Path("/unused"))


def test_project_steps_tells_files_unread_from_the_old_rule() -> None:
    """Orion's review of PR #5271, questions 10 and 11: an empty plan_updated must say which of the two it is."""
    base = {"project_id": "proj_a", "produced": 1, "closed_at": "2026-12-17T10:00:00+00:00"}
    rows = [
        {**base, "step_id": "s1", "note": 'commit: "a"'},  # no such column: the table before migration v5
        {**base, "step_id": "s2", "note": 'commit: "b"', "plan_updated": None},
        {**base, "step_id": "s3", "note": 'commit: "c"' + pr.FILES_UNREAD_SUFFIX, "plan_updated": None},
        {**base, "step_id": "s4", "note": 'commit: "d"', "plan_updated": False},
        {**base, "step_id": "s5", "note": 'commit: "e"', "plan_updated": True},
        {**base, "step_id": "s6", "note": "plan only", "produced": 0, "plan_updated": True},
    ]
    lines, full = pr.run("steps", [], _StepPsql(rows), Path("/unused"))
    assert (full["files_unread"], full["old_rule"]) == (1, 2)
    assert any(line.startswith("1 produced with the changed files unread") for line in lines)
    assert any(line.startswith("2 produced under the old rule") for line in lines)


def test_project_steps_says_when_migration_v5_is_missing() -> None:
    """Orion's second review of PR #5271, question 4: no row because closes fail must not look like no step ordered."""
    old = {"project_id": "proj_a", "produced": 1, "step_id": "s1", "note": 'commit: "a"',
           "closed_at": "2026-12-17T10:00:00+00:00"}
    lines, full = pr.run("steps", [], _StepPsql([old]), Path("/unused"))
    assert full["v5_missing"] is True and any("migration v5 is not applied" in line for line in lines)
    lines, full = pr.run("steps", [], _StepPsql([{**old, "plan_updated": None}]), Path("/unused"))
    assert full["v5_missing"] is False and not any("migration v5" in line for line in lines)


def test_project_steps_names_each_projects_newest_review() -> None:
    """Orion's third review of PR #5271: a standing stop had no read except SQL."""
    def row(n, pid, verdict):
        return {"step_id": f"s{n}", "project_id": pid, "produced": 0, "note": "review only", "plan_updated": None,
                "closed_at": f"2026-12-{n}T10:00:00+00:00", "review_verdict": verdict}

    rows = [row(17, "proj_a", "drifted"), row(18, "proj_a", "stop"), row(19, "proj_a", None), row(20, "proj_b", None)]
    lines, full = pr.run("steps", [], _StepPsql(rows), Path("/unused"))
    assert full["reviews"] == {"proj_a": {"verdict": "stop", "closed_at": "2026-12-18T10:00:00+00:00"}}
    said = [line for line in lines if "your newest review" in line]
    assert said == ["proj_a: your newest review said stop at 2026-12-18T10:00:00+00:00 "
                    "(your own judgement, not checked)"]


def test_open_refuses_a_why_or_title_the_step_prompt_cannot_hold() -> None:
    assert pr.parse_open_args(["open", "t" * pr.TITLE_MAX_CHARS, "--why", "w" * pr.WHY_MAX_CHARS])
    with pytest.raises(pr.ProjectError, match="--why is 2001 characters, the most is 2000"):
        pr.parse_open_args(["open", "t", "--why", "w" * 2001])
    with pytest.raises(pr.ProjectError, match="title is 201 characters"):
        pr.parse_open_args(["open", "t" * 201, "--why", "w"])


def test_close_project_step_with_commit_and_window(tmp_path: Path) -> None:
    store = pr.MemoryStore()
    store.insert(_active_row("proj_111111111111"))
    start = datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc)
    end = datetime(2026, 12, 8, 16, 30, tzinfo=timezone.utc)
    info = {"subject": "built the guessing game",
            "committer_at": datetime(2026, 12, 8, 16, 27, tzinfo=timezone.utc)}
    step = pr.close_project_step(store, "proj_111111111111", "corr-a", "aaa111", "bbb222",
                                 workdir=str(tmp_path), commit_info=info,
                                 window_start=start, window_end=end)
    assert step.produced == 1 and step.note == 'commit: "built the guessing game" (files unread)'  # made-up commits

    # Without a commit read or a window, the old head-compare verdict still closes the step.
    plain = pr.close_project_step(store, "proj_111111111111", "corr-b", "bbb222", "ccc333")
    assert plain.produced == 1 and plain.note == "(files unread)"


def test_psql_insert_locks_counts_and_refuses_full_slots() -> None:
    cur = _FakeCursor(fetchone_rows=[(1,), (2,)], fetchall_rows=[(1,), (2,), (3,)])
    conn = _FakeConn(cur)
    store = pr.PsqlStore(dsn="postgresql://unused", runner=lambda: conn)
    with pytest.raises(pr.ProjectError, match="active_slot"):
        store.insert(_active_row("proj_444444444444"))
    sqls = [sql for sql, _ in cur.executed]
    assert any("pg_advisory_xact_lock" in sql for sql in sqls)
    assert any("count(*)" in sql for sql in sqls)
    assert not any(sql.startswith("INSERT INTO orion_project ") for sql in sqls)
    assert conn.closed is True
    assert conn.rollbacks == 1


def test_psql_record_step_writes_step_and_last_corr() -> None:
    cur = _FakeCursor(fetchone_rows=[(1,)])
    conn = _FakeConn(cur)
    store = pr.PsqlStore(dsn="postgresql://unused", runner=lambda: conn)
    step = store.record_step(
        "proj_111111111111", "corr-9", 1, artifact="deadbeef", note=None,
        workdir="/mnt/orion-fcc/projects/proj_111111111111")
    assert step.produced == 1 and step.artifact == "deadbeef"
    assert step.workdir == "/mnt/orion-fcc/projects/proj_111111111111"
    sqls = [sql for sql, _ in cur.executed]
    assert any("INSERT INTO orion_project_step" in sql and "workdir" in sql for sql in sqls)
    assert any("last_step_corr" in sql for sql in sqls)
    assert conn.commits == 1 and conn.closed is True


def test_record_step_same_correlation_returns_the_existing_row() -> None:
    store = pr.MemoryStore()
    store.insert(_active_row("proj_111111111111"))
    first = store.record_step("proj_111111111111", "corr-1", 1, artifact="abc1234")
    second = store.record_step("proj_111111111111", "corr-1", 0, note="no lasting trace")
    assert second.step_id == first.step_id and second.produced == 1
    assert len(store.steps) == 1


def test_psql_record_step_unique_violation_returns_the_existing_row() -> None:
    class _Unique(Exception):
        pgcode = "23505"

    class _InsertCursor(_FakeCursor):
        def execute(self, sql: str, params: object = None) -> None:
            self.executed.append((sql, params))
            if "INSERT INTO orion_project_step" in sql:
                raise _Unique("duplicate key value violates unique constraint")

    existing = (
        "step_old", "proj_111111111111", "corr-9", 1, "deadbeef", None,
        "2026-12-06T00:00:00+00:00", "/mnt/orion-fcc/projects/proj_111111111111",
    )
    made: list[int] = []

    def runner():
        made.append(1)
        if len(made) == 1:
            return _FakeConn(_InsertCursor(fetchone_rows=[(1,)]))
        return _FakeConn(_FakeCursor(fetchone_rows=[existing]))

    store = pr.PsqlStore(dsn="postgresql://unused", runner=runner)
    step = store.record_step("proj_111111111111", "corr-9", 1, artifact="deadbeef")
    assert step.step_id == "step_old" and step.artifact == "deadbeef"
    assert len(made) == 2


def test_asyncpg_store_writes_on_the_pool_and_treats_a_unique_violation_as_the_row() -> None:
    class _Unique(Exception):
        sqlstate = "23505"

    class _Conn:
        def __init__(self) -> None:
            self.executed: list[str] = []
            self.existing = None
            self.reads = 0

        def transaction(self):
            conn = self

            class _Tx:
                async def __aenter__(self_):
                    return conn

                async def __aexit__(self_, *a):
                    return False

            return _Tx()

        async def fetchval(self, sql, *args):
            return 1

        async def fetchrow(self, sql, *args):
            if "correlation_id" in sql:
                self.reads += 1
                return self.existing
            return None

        async def execute(self, sql, *args):
            self.executed.append(sql)
            if "INSERT INTO orion_project_step" in sql and self.existing is not None:
                raise _Unique("duplicate key")
            if "INSERT INTO orion_project_step" in sql:
                self.existing = {
                    "step_id": args[0], "project_id": args[1], "correlation_id": args[2],
                    "produced": args[3], "artifact": args[4], "note": args[5],
                    "closed_at": args[6], "workdir": args[7], "plan_updated": args[8],
                    "review_verdict": args[9], "review_quote": args[10], "review_commits": args[11],
                    "review_refused": args[12],
                }

    class _Pool:
        def __init__(self, conn):
            self.conn = conn

        def acquire(self):
            pool = self

            class _Ctx:
                async def __aenter__(self_):
                    return pool.conn

                async def __aexit__(self_, *a):
                    return False

            return _Ctx()

    import asyncio

    conn = _Conn()
    store = pr.AsyncpgProjectStore(_Pool(conn))
    step = asyncio.run(store.record_step(
        "proj_111111111111", "corr-9", 1, artifact="abc1234",
        workdir="/mnt/orion-fcc/projects/proj_111111111111", plan_updated=False,
        review=pr.StepReview(verdict="drifted", quote="map the ridge", commits=("c" * 40,))))
    assert conn.existing["review_commits"] == ["c" * 40]
    read_back = asyncio.run(store.step_by_correlation("corr-9"))
    assert read_back.plan_updated is False and read_back.review_verdict == "drifted"
    assert read_back.review_quote == "map the ridge" and read_back.review_commits == ("c" * 40,)
    assert step.artifact == "abc1234"
    assert any("INSERT INTO orion_project_step" in sql for sql in conn.executed)
    assert isinstance(conn.existing["closed_at"], datetime)
    assert conn.existing["closed_at"].tzinfo is not None
    assert isinstance(step.closed_at, datetime)
    assert step.closed_at.tzinfo is not None
    assert conn.existing["closed_at"] is step.closed_at
    again = asyncio.run(store.record_step(
        "proj_111111111111", "corr-9", 0, note="no lasting trace"))
    assert again.step_id == step.step_id and again.produced == 1


def test_require_aware_refuses_naive_closed_at() -> None:
    with pytest.raises(pr.ProjectError, match="timezone-aware"):
        pr._require_aware(datetime(2026, 12, 6, 19, 52, 12))


def test_closed_at_from_db_coerces_naive_with_utc() -> None:
    """Read path keeps the row usable; write path still refuses naive (Orion PR #4526 r3 Q2)."""
    naive = datetime(2026, 12, 6, 19, 52, 12)
    got = pr._closed_at_from_db(naive)
    assert got == naive.replace(tzinfo=timezone.utc)
    aware = datetime(2026, 12, 6, 19, 52, 12, tzinfo=timezone.utc)
    assert pr._closed_at_from_db(aware) is aware
    assert pr._closed_at_from_db("2026-12-06T19:52:12") == aware
    assert pr._closed_at_from_db(None) is None


def test_psql_store_closes_connection_on_query_error() -> None:
    class BoomCursor(_FakeCursor):
        def execute(self, sql: str, params: object = None) -> None:
            raise RuntimeError("db down")

    conn = _FakeConn(BoomCursor(fetchone_rows=[]))
    store = pr.PsqlStore(dsn="postgresql://unused", runner=lambda: conn)
    with pytest.raises(RuntimeError, match="db down"):
        store.count_active()
    assert conn.closed is True
    assert conn.rollbacks == 1


def test_project_reads_ask_psql_for_bare_rows():
    """Real psql without -A -t prints ' {...}' padded rows that the parser skipped: dig project
    list showed 0 rows in the governor while proj_ff75fc8a0158 was active (2026-12-08)."""
    fake = FakePsql([{"project_id": "proj_a", "title": "t", "why": "w", "status": "active",
                      "workdir": "/mnt/orion-fcc/projects/proj_a"}])
    rows = pr._psql_rows(fake, pr.list_sql())
    assert [r["project_id"] for r in rows] == ["proj_a"]


def test_live_open_refuses_a_temp_projects_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #4706: a temp --dig home with the live bus publish wrote /tmp workdirs into the live table."""
    _wall_ok(monkeypatch)
    monkeypatch.setenv(pr.PROJECTS_ROOT_ENV, str(tmp_path / "live" / "projects"))
    with pytest.raises(pr.ProjectError, match="not the live root"):
        pr.cmd_open("t", "w", FakePsql(), tmp_path / "smoke-home")
    assert not (tmp_path / "smoke-home" / "projects").exists()


def test_live_open_allows_the_live_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _wall_ok(monkeypatch)
    home = tmp_path / "fcc"
    monkeypatch.setenv(pr.PROJECTS_ROOT_ENV, str(home / "projects"))
    sent: list = []
    monkeypatch.setattr(pr, "_publish_bus", sent.append)
    lines, body = pr.cmd_open("t", "w", FakePsql(), home)
    assert len(sent) == 1 and body["workdir"].startswith(str(home / "projects"))
