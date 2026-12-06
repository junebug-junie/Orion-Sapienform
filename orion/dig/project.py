"""`dig project`: Orion opens project sandboxes behind the Docker wall (Swing B slice 1)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Protocol
from uuid import uuid4

from orion.dig.record import SOCKET_PATHS, _is_socket
from orion.schemas.orion_project import ORION_PROJECT_CHANNEL, ORION_PROJECT_KIND, OrionProjectV1

DOCKER_DOOR_HOST = "tcp://orion-athena-docker-door:2375"
MAX_ACTIVE = 3
ENABLED_ENV = "ORION_DIG_PROJECT_ENABLED"
PROJECT_ID_RE = re.compile(r"proj_[0-9a-f]{12}")
GRANT_HINT = "scripts/sql/2026-12-05_grant_orion_readonly_orion_project.sql"
PUBLISH_TIMEOUT_SEC = 30.0
MIRROR_RETRY_AT_SEC = (0.0, 0.4, 0.8, 1.6)
_PROJECT_SELECT = (
    "SELECT project_id, title, why, status, workdir, opened_at, closed_at, "
    "last_step_corr, opened_corr FROM orion_project"
)
USAGE_OPEN = 'usage: project open "<title>" --why "<why>"'
USAGE = f"{USAGE_OPEN}\n       project list\n       project close <project_id>"


class ProjectError(ValueError):
    pass


class PsqlRunner(Protocol):
    def run(self, sql: str, flags: list[str]) -> tuple[str, int]: ...


PublishFn = Callable[[OrionProjectV1], None]


def _truthy(key: str, *, default: bool = True) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def enabled() -> bool:
    return _truthy(ENABLED_ENV, default=True)


def wall_up(socket_paths: Optional[Iterable[str]] = None, docker_host: Optional[str] = None) -> bool:
    paths = SOCKET_PATHS if socket_paths is None else socket_paths
    host = docker_host if docker_host is not None else os.environ.get("DOCKER_HOST", "")
    if any(_is_socket(p) for p in paths):
        return False
    return host == DOCKER_DOOR_HOST


def list_sql() -> str:
    return f"SELECT row_to_json(t) FROM ({_PROJECT_SELECT} ORDER BY opened_at DESC) t"


def fetch_sql(project_id: str) -> str:
    pid = check_project_id(project_id)
    return f"SELECT row_to_json(t) FROM ({_PROJECT_SELECT} WHERE project_id = '{pid}') t"


def check_project_id(project_id: str) -> str:
    value = str(project_id or "").strip()
    if not PROJECT_ID_RE.fullmatch(value):
        raise ProjectError(f"project id must match proj_<12 hex>, got {project_id!r}")
    return value


def parse_open_args(args: list[str]) -> tuple[str, str]:
    if not args or args[0] != "open":
        raise ProjectError(f"unknown or malformed: {args!r}. {USAGE}")
    rest = args[1:]
    if not rest:
        raise ProjectError(USAGE_OPEN)
    try:
        why_idx = rest.index("--why")
    except ValueError as exc:
        raise ProjectError(USAGE_OPEN) from exc
    title = " ".join(rest[:why_idx]).strip()
    why = " ".join(rest[why_idx + 1:]).strip()
    if not title:
        raise ProjectError("project title is required")
    if not why:
        raise ProjectError("--why is required (Orion's words for why this project exists)")
    return title, why


def parse_subcommand(args: list[str]) -> tuple[str, list[str]]:
    if not args:
        raise ProjectError(USAGE)
    cmd, tail = args[0], args[1:]
    if cmd not in ("open", "list", "close"):
        raise ProjectError(f"unknown project command {cmd!r}. {USAGE}")
    if cmd == "list" and tail:
        raise ProjectError("project list takes no arguments")
    if cmd == "close" and len(tail) != 1:
        raise ProjectError("usage: project close <project_id>")
    if cmd == "open":
        parse_open_args(["open", *tail])
    return cmd, tail


def _psql_rows(runner: PsqlRunner, sql: str) -> list[dict[str, str]]:
    """Newline-safe project reads: row_to_json lines, not CSV (psql_rows drops blank lines)."""
    from orion.body_atlas.sources import _PSQL_STDERR

    out, code = runner.run(sql, ["-q"])
    if code != 0:
        msg = " ".join(out.split())[:240] or f"psql exit {code}"
        denied = re.search(r"permission denied for (?:table|relation) (\w+)", out)
        if denied:
            role = getattr(runner, "role", "orion_readonly")
            msg = f"needs GRANT SELECT ON {denied.group(1)} TO {role}; {msg}"
        raise RuntimeError(msg)
    rows: list[dict[str, str]] = []
    for ln in out.splitlines():
        if not ln.strip() or _PSQL_STDERR.match(ln):
            continue
        if not ln.startswith("{"):
            continue
        obj = json.loads(ln)
        rows.append({k: "" if v is None else str(v) for k, v in obj.items()})
    return rows



def on_disk_project_ids(dig_home: Path) -> set[str]:
    """Project folders that look real (id shape + .git)."""
    root = projects_root(dig_home)
    if not root.is_dir():
        return set()
    found: set[str] = set()
    for child in root.iterdir():
        if child.is_dir() and PROJECT_ID_RE.fullmatch(child.name) and (child / ".git").exists():
            found.add(child.name)
    return found


def stray_project_dirs(dig_home: Path) -> list[str]:
    """Dirs under projects/ that are not a real proj_*+.git sandbox (git-init debris)."""
    root = projects_root(dig_home)
    if not root.is_dir():
        return []
    stray: list[str] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if PROJECT_ID_RE.fullmatch(child.name) and (child / ".git").exists():
            continue
        stray.append(child.name)
    return stray


def effective_active_count(runner: PsqlRunner, dig_home: Path) -> tuple[int, set[str]]:
    """Active DB rows union folders with no row or an active row (closed folders do not count).

    Returns (count, contributing_ids) so refusal messages can name the real set.
    """
    disk = on_disk_project_ids(dig_home)
    try:
        rows = _psql_rows(runner, list_sql())
    except RuntimeError as exc:
        raise ProjectError(_readonly_hint(exc)) from exc
    by_id = {str(r.get("project_id") or ""): r for r in rows}
    by_id.pop("", None)
    active_ids = {pid for pid, r in by_id.items() if r.get("status") == "active"}
    # Disk counts only when missing from DB (mirror lag / orphan) or still active.
    disk_counting = {pid for pid in disk if pid not in by_id or by_id[pid].get("status") == "active"}
    contributing = active_ids | disk_counting
    return len(contributing), contributing


def turn_correlation_id() -> str:
    """Best-effort turn id from the governor environment (same key dig look uses)."""
    for key in ("ORION_TURN_CORRELATION_ID", "ORION_CORRELATION_ID", "CORRELATION_ID"):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return raw[:128]
    return ""


def _readonly_hint(exc: RuntimeError) -> str:
    text = str(exc)
    if "orion_project" in text and "GRANT" not in text:
        return f"{text} (apply {GRANT_HINT})"
    return text


def _git_init(workdir: Path) -> None:
    subprocess.run(["git", "init"], cwd=workdir, check=True, capture_output=True, text=True)


def _publish_bus(project: OrionProjectV1) -> None:
    from orion.core.bus.async_service import OrionBusAsync
    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

    url = os.environ.get("ORION_BUS_URL")
    if not url:
        raise RuntimeError("ORION_BUS_URL is unset")

    async def go() -> None:
        bus = OrionBusAsync(url=url)
        await bus.connect()
        try:
            envelope = BaseEnvelope(
                kind=ORION_PROJECT_KIND,
                source=ServiceRef(name="orion-harness-governor"),
                correlation_id=uuid4(),
                payload=project.model_dump(mode="json"),
            )
            await bus.publish(ORION_PROJECT_CHANNEL, envelope)
        finally:
            await bus.close()

    asyncio.run(asyncio.wait_for(go(), timeout=PUBLISH_TIMEOUT_SEC))


def _publish(project: OrionProjectV1, publish: Optional[PublishFn]) -> None:
    fn = publish or _publish_bus
    fn(project)


def projects_root(dig_home: Path) -> Path:
    return dig_home / "projects"


def cmd_open(title: str, why: str, runner: PsqlRunner, dig_home: Path, *,
             publish: Optional[PublishFn] = None, now: Optional[datetime] = None,
             socket_paths: Optional[Iterable[str]] = None) -> tuple[list[str], dict[str, Any]]:
    if not enabled():
        raise ProjectError(f"project open is disabled ({ENABLED_ENV}=false)")
    if not wall_up(socket_paths):
        raise ProjectError("wall is not up: refuse project open while a Docker socket exists here "
                           f"or DOCKER_HOST is not {DOCKER_DOOR_HOST}")
    n_active, contributing = effective_active_count(runner, dig_home)
    if n_active >= MAX_ACTIVE:
        ids = ", ".join(sorted(contributing)[:MAX_ACTIVE]) or "?"
        raise ProjectError(
            f"refuse: {n_active} active project(s) (max {MAX_ACTIVE}): {ids}"
        )
    opened_at = now or datetime.now(timezone.utc)
    root = projects_root(dig_home)
    root.mkdir(parents=True, exist_ok=True)
    opened_corr = turn_correlation_id()
    project = OrionProjectV1(
        title=title, why=why, workdir="", opened_at=opened_at, opened_corr=opened_corr,
    )
    workdir = root / project.project_id
    if workdir.exists():
        raise ProjectError(f"refuse: workdir already exists: {workdir}")
    workdir.mkdir(parents=True)
    try:
        _git_init(workdir)
    except subprocess.CalledProcessError as exc:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
        raise ProjectError(f"git init failed in {workdir}: {exc.stderr or exc}") from exc
    project = project.model_copy(update={"workdir": str(workdir)})
    try:
        _publish(project, publish)
    except Exception:
        # Folder without a mirrored row is an orphan; remove so open can retry.
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    body = project.model_dump(mode="json")
    lines = [f"opened {project.project_id}: {title}",
             f"workdir: {workdir}",
             f"why: {why}"]
    return lines, body


def cmd_list(runner: PsqlRunner, dig_home: Optional[Path] = None) -> tuple[list[str], dict[str, Any]]:
    try:
        rows = _psql_rows(runner, list_sql())
    except RuntimeError as exc:
        raise ProjectError(_readonly_hint(exc)) from exc
    disk = on_disk_project_ids(dig_home) if dig_home is not None else set()
    row_ids = {str(r.get("project_id") or "") for r in rows}
    row_ids.discard("")
    orphans_disk = sorted(disk - row_ids)
    orphans_row = sorted(row_ids - disk)
    stray = stray_project_dirs(dig_home) if dig_home is not None else []
    if not rows and not orphans_disk and not stray:
        return ["no projects yet"], {
            "rows": [], "folders_without_rows": [], "rows_without_folders": [], "stray_folders": [],
        }
    lines = [f"{len(rows)} project(s)"] if rows else ["0 project row(s)"]
    for row in rows:
        lines.append(f"{row.get('status') or '?'} {row.get('project_id')}: {row.get('title') or '?'}")
    for pid in orphans_disk:
        lines.append(f"folder-without-row {pid}")
    for pid in orphans_row:
        lines.append(f"row-without-folder {pid}")
    for name in stray:
        lines.append(f"stray-folder {name}")
    return lines, {
        "rows": rows,
        "folders_without_rows": orphans_disk,
        "rows_without_folders": orphans_row,
        "stray_folders": stray,
    }


def cmd_close(project_id: str, runner: PsqlRunner, *, publish: Optional[PublishFn] = None,
              now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    if not enabled():
        raise ProjectError(f"project close is disabled ({ENABLED_ENV}=false)")
    pid = check_project_id(project_id)
    try:
        rows = _psql_rows(runner, fetch_sql(pid))
    except RuntimeError as exc:
        raise ProjectError(_readonly_hint(exc)) from exc
    if not rows:
        raise ProjectError(f"no project {pid}")
    row = rows[0]
    if row.get("status") == "closed":
        raise ProjectError(f"project {pid} is already closed")
    # Preserve title/why from this read for publish; mirror upsert must not mangle multiline text.
    safe_title = row.get("title") or ""
    safe_why = row.get("why") or ""
    closed_at = now or datetime.now(timezone.utc)
    project = OrionProjectV1(
        project_id=pid,
        title=safe_title,
        why=safe_why,
        status="closed",
        workdir=row.get("workdir") or "",
        opened_at=datetime.fromisoformat(str(row.get("opened_at") or closed_at.isoformat()).replace("Z", "+00:00")),
        closed_at=closed_at,
        last_step_corr=row.get("last_step_corr") or "",
        opened_corr=row.get("opened_corr") or "",
    )
    _publish(project, publish)
    body = project.model_dump(mode="json")
    lines = [f"closed {pid}: {project.title}"]
    # Bus publish is not the same as the Postgres mirror landing. Live docker_call
    # mirror lag was p95 ~0.05s / max ~1.5s — retry briefly before UNCONFIRMED.
    import time

    confirmed = False
    start = time.monotonic()
    for at_sec in MIRROR_RETRY_AT_SEC:
        wait = at_sec - (time.monotonic() - start)
        if wait > 0:
            time.sleep(wait)
        try:
            after = _psql_rows(runner, fetch_sql(pid))
        except RuntimeError:
            after = []
        if after and after[0].get("status") == "closed":
            confirmed = True
            break
    max_wait = MIRROR_RETRY_AT_SEC[-1]
    if not confirmed:
        lines.append(
            "UNCONFIRMED: Postgres mirror still shows active (or missing); sql-writer may lag "
            f"(waited {max_wait:.1f}s)"
        )
        body["mirror_confirmed"] = False
    else:
        body["mirror_confirmed"] = True
    return lines, body


def run(cmd: str, tail: list[str], runner: PsqlRunner, dig_home: Path, **kwargs: Any) -> tuple[list[str], dict[str, Any]]:
    if cmd == "open":
        title, why = parse_open_args(["open", *tail])
        return cmd_open(title, why, runner, dig_home, **kwargs)
    if cmd == "list":
        return cmd_list(runner, dig_home)
    if cmd == "close":
        return cmd_close(tail[0], runner, **kwargs)
    raise ProjectError(USAGE)