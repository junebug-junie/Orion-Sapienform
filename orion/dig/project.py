"""`dig project`: open / list / close Orion's own project folders (safe-sandbox Swing B).

A project is a directory under ``/mnt/orion-fcc/projects/<id>`` (its own git repo) plus a row in
``orion_project``. ``open`` refuses while the Docker wall is down: a socket in this container, or a
``DOCKER_HOST`` that does not name the door. Max 3 active. Kill switch ``ORION_DIG_PROJECT_ENABLED``
(default on).
"""
from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Protocol

from orion.dig import record

ENABLED_ENV = "ORION_DIG_PROJECT_ENABLED"
PROJECTS_ROOT_ENV = "ORION_PROJECTS_ROOT"
DEFAULT_PROJECTS_ROOT = "/mnt/orion-fcc/projects"
DOCKER_HOST_ENV = "DOCKER_HOST"
# Governor compose pins DOCKER_HOST=tcp://orion-athena-docker-door:2375 (A1).
DOOR_HOST_MARK = "orion-athena-docker-door"
MAX_ACTIVE = 3
STATUSES = ("active", "paused", "closed")
USAGE = (
    'usage: project open "<title>" --why "<why>"'
    " | project list"
    " | project close <project_id>"
)
_TITLE_RE = re.compile(r"^[\w][\w .,'\-]{0,118}$", re.UNICODE)
_WHY_MIN, _WHY_MAX = 8, 800
_ID_RE = re.compile(r"^proj_[0-9a-f]{12}$")


class ProjectError(ValueError):
    pass


@dataclass(frozen=True)
class ProjectRow:
    project_id: str
    title: str
    why: str
    status: str
    workdir: str
    opened_at: str
    closed_at: Optional[str] = None
    last_step_corr: Optional[str] = None


class ProjectStore(Protocol):
    def count_active(self) -> int: ...
    def insert(self, row: ProjectRow) -> None: ...
    def list_rows(self) -> list[ProjectRow]: ...
    def close(self, project_id: str, closed_at: str) -> bool: ...


class MemoryStore:
    """In-memory store for unit tests (no Postgres)."""

    def __init__(self, rows: Optional[list[ProjectRow]] = None) -> None:
        self.rows: list[ProjectRow] = list(rows or [])

    def count_active(self) -> int:
        return sum(1 for r in self.rows if r.status == "active")

    def insert(self, row: ProjectRow) -> None:
        if any(r.project_id == row.project_id for r in self.rows):
            raise ProjectError(f"project {row.project_id} already exists")
        self.rows.append(row)

    def list_rows(self) -> list[ProjectRow]:
        return list(self.rows)

    def close(self, project_id: str, closed_at: str) -> bool:
        for i, r in enumerate(self.rows):
            if r.project_id == project_id:
                if r.status == "closed":
                    return True
                self.rows[i] = ProjectRow(
                    project_id=r.project_id, title=r.title, why=r.why, status="closed",
                    workdir=r.workdir, opened_at=r.opened_at, closed_at=closed_at,
                    last_step_corr=r.last_step_corr,
                )
                return True
        return False


def enabled() -> bool:
    raw = (os.environ.get(ENABLED_ENV) or "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def projects_root() -> Path:
    return Path(os.environ.get(PROJECTS_ROOT_ENV) or DEFAULT_PROJECTS_ROOT).resolve()


def wall_gate(socket_paths: Optional[Iterable[str]] = None,
              docker_host: Optional[str] = None) -> tuple[bool, str]:
    """(ok, message). ok only when no socket here and DOCKER_HOST names the door.

    Self-attested inside this container (hardcoded socket paths + DOCKER_HOST substring).
    That is enough for open refusal in the thin slice; an outside attest (door health) is
    a follow-up, not this patch.
    """
    line = record.wall_line(socket_paths)
    if line.startswith("wall=off"):
        return False, line
    host = docker_host if docker_host is not None else (os.environ.get(DOCKER_HOST_ENV) or "")
    if DOOR_HOST_MARK not in host:
        return False, (
            f"wall=off: DOCKER_HOST does not name the door "
            f"({DOCKER_HOST_ENV}={host!r}; want a host containing {DOOR_HOST_MARK!r}). "
            "dig project open refuses while the wall is not up."
        )
    return True, line


def assert_workdir_under_root(workdir: Path, root: Path) -> None:
    """Refuse a workdir that resolves outside the projects root (symlink / env escape)."""
    try:
        workdir.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ProjectError(
            f"refused: workdir {workdir} is not under projects root {root}"
        ) from exc


def new_project_id() -> str:
    return f"proj_{secrets.token_hex(6)}"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_open_args(args: list[str]) -> tuple[str, str]:
    if not args:
        raise ProjectError(USAGE)
    title = args[0]
    why: Optional[str] = None
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--why" and i + 1 < len(args):
            why = args[i + 1]
            i += 2
        else:
            raise ProjectError(f"unknown or malformed: {a!r}. {USAGE}")
    if why is None:
        raise ProjectError(f'missing --why "<why>". {USAGE}')
    title = title.strip()
    why = why.strip()
    if not _TITLE_RE.fullmatch(title):
        raise ProjectError(
            "title must be 1-119 chars: letters, digits, spaces, .,'- (start with a word char)"
        )
    if not (_WHY_MIN <= len(why) <= _WHY_MAX):
        raise ProjectError(f"why must be {_WHY_MIN}-{_WHY_MAX} characters, got {len(why)}")
    return title, why


def _git_init(workdir: Path, *, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> None:
    p = run(["git", "init"], cwd=str(workdir), capture_output=True, text=True, check=False)
    if p.returncode != 0:
        err = (p.stderr or p.stdout or "").strip() or f"exit {p.returncode}"
        raise ProjectError(f"git init failed in {workdir}: {err}")


def open_project(
    title: str,
    why: str,
    *,
    store: ProjectStore,
    root: Optional[Path] = None,
    socket_paths: Optional[Iterable[str]] = None,
    docker_host: Optional[str] = None,
    project_id: Optional[str] = None,
    git_run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> tuple[list[str], dict[str, Any]]:
    if not enabled():
        raise ProjectError(f"{ENABLED_ENV} is off; dig project is disabled")
    ok, wall_msg = wall_gate(socket_paths, docker_host)
    if not ok:
        raise ProjectError(f"refused: {wall_msg}")
    active = store.count_active()
    if active >= MAX_ACTIVE:
        raise ProjectError(f"refused: already {active} active projects (max {MAX_ACTIVE})")
    pid = project_id or new_project_id()
    if not _ID_RE.fullmatch(pid):
        raise ProjectError(f"bad project_id {pid!r}")
    base = (root or projects_root()).resolve()
    workdir = (base / pid).resolve()
    assert_workdir_under_root(workdir, base)
    if workdir.exists():
        raise ProjectError(f"workdir already exists: {workdir}")
    base.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=False)
    try:
        # Re-check after mkdir in case of race / mount weirdness.
        assert_workdir_under_root(workdir, base)
        _git_init(workdir, run=git_run)
        opened = _now()
        row = ProjectRow(
            project_id=pid, title=title, why=why, status="active",
            workdir=str(workdir), opened_at=opened,
        )
        store.insert(row)
    except Exception:
        # Best-effort cleanup so a failed open does not leave a half folder.
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    lines = [
        wall_msg,
        f"opened {pid} title={title!r} workdir={workdir}",
        f"why={why}",
        f"active={store.count_active()}/{MAX_ACTIVE}",
    ]
    return lines, {"project": row.__dict__}


def list_projects(*, store: ProjectStore,
                  socket_paths: Optional[Iterable[str]] = None,
                  docker_host: Optional[str] = None) -> tuple[list[str], dict[str, Any]]:
    if not enabled():
        raise ProjectError(f"{ENABLED_ENV} is off; dig project is disabled")
    # Wall line is informational on list; only open refuses when the wall is down.
    _ok, wall_msg = wall_gate(socket_paths, docker_host)
    rows = store.list_rows()
    lines = [wall_msg, f"{len(rows)} projects ({sum(1 for r in rows if r.status == 'active')} active):"]
    for r in sorted(rows, key=lambda x: x.opened_at, reverse=True):
        lines.append(f"{r.project_id} {r.status} {r.title!r} {r.workdir}")
    return lines, {"projects": [r.__dict__ for r in rows]}


def close_project(project_id: str, *, store: ProjectStore,
                  socket_paths: Optional[Iterable[str]] = None,
                  docker_host: Optional[str] = None) -> tuple[list[str], dict[str, Any]]:
    del socket_paths, docker_host  # close does not require the wall; it only flips status.
    if not enabled():
        raise ProjectError(f"{ENABLED_ENV} is off; dig project is disabled")
    # close does not delete the folder (retention / prune is a follow-up).
    pid = project_id.strip()
    if not _ID_RE.fullmatch(pid):
        raise ProjectError(f"bad project_id {pid!r} (want proj_<12 hex>)")
    closed_at = _now()
    if not store.close(pid, closed_at):
        raise ProjectError(f"no project {pid}")
    lines = [
        f"closed {pid} at {closed_at} (folder kept; status only)",
        f"active={store.count_active()}/{MAX_ACTIVE}",
    ]
    return lines, {"project_id": pid, "closed_at": closed_at, "status": "closed"}


# --- Postgres store (live) -------------------------------------------------------------------

_INSERT_SQL = (
    "INSERT INTO orion_project "
    "(project_id, title, why, status, workdir, opened_at, closed_at, last_step_corr) "
    "VALUES (%s, %s, %s, %s, %s, %s::timestamptz, NULL, NULL)"
)
_COUNT_SQL = "SELECT count(*) FROM orion_project WHERE status = 'active'"
_LIST_SQL = (
    "SELECT project_id, title, why, status, workdir, opened_at, closed_at, last_step_corr "
    "FROM orion_project ORDER BY opened_at DESC"
)
_CLOSE_SQL = (
    "UPDATE orion_project SET status = 'closed', closed_at = %s::timestamptz "
    "WHERE project_id = %s AND status <> 'closed'"
)


class PsqlStore:
    """Writes through ORION_MESH_EDGE_PG_DSN without the dig read-only wrapper.

    Needs INSERT/UPDATE grants on orion_project (migration). Temporary until D1.
    """

    def __init__(self, dsn: Optional[str] = None, runner: Optional[Callable[..., Any]] = None) -> None:
        from orion.evals.model_replay.sandbox import READ_ONLY_DSN_ENV

        self.dsn = (dsn if dsn is not None else os.environ.get(READ_ONLY_DSN_ENV, "")).strip()
        self._runner = runner

    def _connect(self):
        if self._runner is not None:
            return self._runner()
        if not self.dsn:
            raise ProjectError(
                "no Postgres DSN (set ORION_MESH_EDGE_PG_DSN); cannot write orion_project"
            )
        try:
            import psycopg2  # type: ignore
        except ImportError as exc:
            raise ProjectError("psycopg2 is not available in this environment") from exc
        return psycopg2.connect(self.dsn)

    def _run(self, fn: Callable[[Any], Any]) -> Any:
        """Open a connection, run ``fn(conn)``, commit on success, always close.

        psycopg2's ``with conn`` only ends the transaction; it does not close the socket.
        """
        conn = self._connect()
        try:
            out = fn(conn)
            conn.commit()
            return out
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def count_active(self) -> int:
        def _do(conn: Any) -> int:
            with conn.cursor() as cur:
                cur.execute(_COUNT_SQL)
                row = cur.fetchone()
                return int(row[0] if row else 0)
        return self._run(_do)

    def insert(self, row: ProjectRow) -> None:
        def _do(conn: Any) -> None:
            with conn.cursor() as cur:
                cur.execute(
                    _INSERT_SQL,
                    (row.project_id, row.title, row.why, row.status, row.workdir, row.opened_at),
                )
        self._run(_do)

    def list_rows(self) -> list[ProjectRow]:
        def _do(conn: Any) -> list[ProjectRow]:
            with conn.cursor() as cur:
                cur.execute(_LIST_SQL)
                out: list[ProjectRow] = []
                for r in cur.fetchall():
                    out.append(ProjectRow(
                        project_id=str(r[0]), title=str(r[1]), why=str(r[2]), status=str(r[3]),
                        workdir=str(r[4]),
                        opened_at=r[5].isoformat() if hasattr(r[5], "isoformat") else str(r[5]),
                        closed_at=(r[6].isoformat() if r[6] is not None and hasattr(r[6], "isoformat")
                                   else (str(r[6]) if r[6] is not None else None)),
                        last_step_corr=str(r[7]) if r[7] is not None else None,
                    ))
                return out
        return self._run(_do)

    def close(self, project_id: str, closed_at: str) -> bool:
        def _do(conn: Any) -> bool:
            with conn.cursor() as cur:
                cur.execute(_CLOSE_SQL, (closed_at, project_id))
                n = cur.rowcount
                if n == 0:
                    cur.execute("SELECT 1 FROM orion_project WHERE project_id = %s", (project_id,))
                    return cur.fetchone() is not None
            return True
        return self._run(_do)


def default_store() -> ProjectStore:
    return PsqlStore()


def run(argv: list[str], *, store: Optional[ProjectStore] = None,
        root: Optional[Path] = None,
        socket_paths: Optional[Iterable[str]] = None,
        docker_host: Optional[str] = None) -> tuple[list[str], dict[str, Any]]:
    if not argv:
        raise ProjectError(USAGE)
    store = store or default_store()
    cmd, rest = argv[0], argv[1:]
    if cmd == "open":
        title, why = parse_open_args(rest)
        return open_project(title, why, store=store, root=root, socket_paths=socket_paths,
                            docker_host=docker_host)
    if cmd == "list":
        if rest:
            raise ProjectError(f"list takes no args. {USAGE}")
        return list_projects(store=store, socket_paths=socket_paths, docker_host=docker_host)
    if cmd == "close":
        if len(rest) != 1:
            raise ProjectError(f"close needs one project_id. {USAGE}")
        return close_project(rest[0], store=store, socket_paths=socket_paths, docker_host=docker_host)
    raise ProjectError(f"unknown subcommand {cmd!r}. {USAGE}")
