"""`dig project`: Orion opens project sandboxes behind the Docker wall (Swing B slice 1).

Slice 2 records whether a step lasted: active slots, ``orion_project_step``, and
``close_project_step``. Open, list, and close still publish ``OrionProjectV1``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import stat
import subprocess
import zlib
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol
from uuid import uuid4

logger = logging.getLogger(__name__)

from orion.dig import project_shelf as shelf
from orion.dig.record import SOCKET_PATHS, _is_socket
from orion.schemas.orion_project import ORION_PROJECT_CHANNEL, ORION_PROJECT_KIND, OrionProjectV1
from orion.schemas.orion_project_shelf import (
    ORION_PROJECT_CHOICE_CHANNEL, ORION_PROJECT_CHOICE_KIND, ORION_PROJECT_IDEA_CHANNEL, ORION_PROJECT_IDEA_KIND,
)

DOCKER_DOOR_HOST = "tcp://orion-athena-docker-door:2375"
MAX_ACTIVE = 3
# Slots 1..3. The unique partial index uq_orion_project_active_slot is the database backstop.
ACTIVE_SLOTS = (1, 2, 3)
# pg_advisory_xact_lock key so two opens cannot take the same slot (issue #4462 slice 2).
ACTIVE_SLOT_LOCK = 4462002
NO_TRACE_NOTE = "no lasting trace"
PROJECTS_ROOT_ENV = "ORION_PROJECTS_ROOT"
DEFAULT_PROJECTS_ROOT = "/mnt/orion-fcc/projects"
# Every step's prompt repeats both. A why too long for that prompt would open a project that never gets a step.
TITLE_MAX_CHARS = 200
WHY_MAX_CHARS = 2000
ENABLED_ENV = "ORION_DIG_PROJECT_ENABLED"
PROJECT_ID_RE = re.compile(r"proj_[0-9a-f]{12}")
GRANT_HINT = "scripts/sql/2026-12-05_grant_orion_readonly_orion_project.sql"
PUBLISH_TIMEOUT_SEC = 30.0
MIRROR_RETRY_AT_SEC = (0.0, 0.4, 0.8, 1.6)
_PROJECT_SELECT = (
    "SELECT project_id, title, why, status, workdir, opened_at, closed_at, "
    "last_step_corr, opened_corr FROM orion_project"
)
USAGE_OPEN = 'usage: project open "<title>" --why "<why>" [--from <want_id>]'
USAGE_IDEA = 'usage: project idea "<title>" --why "<why>" [--from <want_id>]'
USAGE_SCOPE = ("usage: project scope <idea_id> --first \"...\" --done \"...\" --stop \"...\" --hecate \"...\"")
USAGE_END = 'usage: project end <project_id> --as done|paused|dropped --note "..."'
USAGE_CHOOSE = ('usage: project choose --pick <idea_id|project_id|nothing> --why "..." '
                "--by prime|backstop --order <id,id>")
USAGE = (
    f"{USAGE_OPEN}\n       project list\n       project steps\n       project close <project_id>\n"
    f"       {USAGE_IDEA}\n       {USAGE_SCOPE}\n       project start <idea_id>\n"
    f"       {USAGE_END}\n       {USAGE_CHOOSE}\n       project sessions"
)
_SHELF_CMDS = ("idea", "scope", "start", "end", "choose", "choices", "sessions")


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
    for name, text, cap in (("title", title, TITLE_MAX_CHARS), ("--why", why, WHY_MAX_CHARS)):
        if len(text) > cap:
            raise ProjectError(f"refused: {name} is {len(text)} characters, the most is {cap}. "
                               "Every step's prompt repeats it; put the detail in PLAN.md")
    return title, why


def split_from(args: list[str]) -> tuple[list[str], Optional[str]]:
    """Take ``--from <want_id>`` out of ``project open``'s words. A why may hold the bare word "--from"; only one followed
    by something that starts like a want id, or by nothing, is the flag."""
    for i, tok in enumerate(args):
        if tok != "--from":
            continue
        want = args[i + 1].strip() if i + 1 < len(args) else ""
        if want and not want.startswith("want_"):
            continue
        if not shelf.WANT_ID_RE.fullmatch(want):
            raise ProjectError(f"--from must be a want id (want_<12 hex>), got {want!r}")
        return args[:i] + args[i + 2:], want
    return args, None


def parse_subcommand(args: list[str]) -> tuple[str, list[str]]:
    if not args:
        raise ProjectError(USAGE)
    cmd, tail = args[0], args[1:]
    if cmd not in ("open", "list", "steps", "close", *_SHELF_CMDS):
        raise ProjectError(f"unknown project command {cmd!r}. {USAGE}")
    if cmd in ("list", "steps") and tail:
        raise ProjectError(f"project {cmd} takes no arguments")
    if cmd == "close" and len(tail) != 1:
        raise ProjectError("usage: project close <project_id>")
    if cmd == "open":
        parse_open_args(["open", *split_from(tail)[0]])
    return cmd, tail


def _psql_rows(runner: PsqlRunner, sql: str) -> list[dict[str, str]]:
    """Newline-safe project reads: row_to_json lines, not CSV (psql_rows drops blank lines)."""
    from orion.body_atlas.sources import _PSQL_STDERR

    # -A -t: one bare row_to_json line per row. Without them real psql pads each line with a
    # leading space and a header, and every row was skipped below (dig project list showed 0 rows).
    out, code = runner.run(sql, ["-q", "-At"])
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


def _publish_bus_payload(channel: str, kind: str, payload: dict[str, Any]) -> None:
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
                kind=kind,
                source=ServiceRef(name="orion-harness-governor"),
                correlation_id=uuid4(),
                payload=payload,
            )
            await bus.publish(channel, envelope)
        finally:
            await bus.close()

    asyncio.run(asyncio.wait_for(go(), timeout=PUBLISH_TIMEOUT_SEC))


def _publish_model(channel: str, kind: str, model: Any, publish: Optional[Callable[[Any], None]]) -> None:
    if publish is not None:
        publish(model)
        return
    _publish_bus_payload(channel, kind, model.model_dump(mode="json"))


def _publish_bus(project: OrionProjectV1) -> None:
    _publish_bus_payload(ORION_PROJECT_CHANNEL, ORION_PROJECT_KIND, project.model_dump(mode="json"))


def _publish(project: OrionProjectV1, publish: Optional[PublishFn]) -> None:
    if publish is not None:
        publish(project)
        return
    _publish_bus(project)


def projects_root(dig_home: Optional[Path] = None) -> Path:
    """Project folder root.

    Slice 1 passes ``dig_home`` and gets ``<dig_home>/projects``.
    No argument (the project-step adapter and the harness) uses
    ``ORION_PROJECTS_ROOT`` or ``/mnt/orion-fcc/projects``.
    """
    if dig_home is not None:
        return Path(dig_home) / "projects"
    return Path(os.environ.get(PROJECTS_ROOT_ENV) or DEFAULT_PROJECTS_ROOT).resolve()


def assert_workdir_under_root(workdir: Path, root: Path) -> None:
    """Refuse a workdir that resolves outside the projects root (symlink / env escape)."""
    try:
        workdir.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ProjectError(
            f"refused: workdir {workdir} is not under projects root {root}"
        ) from exc


def cmd_open(title: str, why: str, runner: PsqlRunner, dig_home: Path, *,
             publish: Optional[PublishFn] = None, now: Optional[datetime] = None,
             socket_paths: Optional[Iterable[str]] = None,
             idea_id: Optional[str] = None,
             from_want_id: Optional[str] = None) -> tuple[list[str], dict[str, Any]]:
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
    if publish is None and root.resolve() != projects_root().resolve():
        # The live bus mirror writes the live orion_project table. A temp dig home (smoke runs on
        # 2026-12-06) passed the folder check but left /tmp workdirs in the live table (issue #4706).
        raise ProjectError(
            f"refused: projects root {root} is not the live root {projects_root()} "
            f"({PROJECTS_ROOT_ENV}); a live open must use the live folder"
        )
    root.mkdir(parents=True, exist_ok=True)
    opened_corr = turn_correlation_id()
    project = OrionProjectV1(
        title=title, why=why, workdir="", opened_at=opened_at, opened_corr=opened_corr,
        idea_id=idea_id, from_want_id=from_want_id,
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
    if from_want_id:
        lines.append(f"from want: {from_want_id}")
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
        words, want = split_from(tail)
        title, why = parse_open_args(["open", *words])
        if want and not _want_exists(runner, want):
            raise ProjectError(f"no want {want} in orion_want_event")
        if want:
            from orion.dig.wants import WantError, require_life
            try:
                require_life(runner, "projects")  # else the project would open and its want would be lost
            except WantError as exc:
                raise ProjectError(f"{exc}. Without --from the project can be opened now.") from exc
        return cmd_open(title, why, runner, dig_home, from_want_id=want, **kwargs)
    if cmd == "list":
        return cmd_list(runner, dig_home)
    if cmd == "steps":
        return cmd_steps(runner)
    if cmd == "close":
        return cmd_close(tail[0], runner, **kwargs)
    if cmd in _SHELF_CMDS:
        return _run_shelf(cmd, tail, runner, dig_home, **kwargs)
    raise ProjectError(USAGE)


def _shelf_rows(runner: PsqlRunner, sql: str) -> list[dict[str, Any]]:
    """row_to_json rows, keeping lists and nulls (the project reader stringifies both)."""
    out, code = runner.run(sql, ["-q", "-At"])
    if code != 0:
        msg = " ".join(out.split())[:240] or f"psql exit {code}"
        if "does not exist" in out and "orion_project" in out:
            raise ProjectError("the shelf is not there yet. The migration has not been applied.")
        denied = re.search(r"permission denied for (?:table|relation) (\w+)", out)
        if denied:
            raise ProjectError(
                f"needs GRANT SELECT ON {denied.group(1)} TO orion_readonly. "
                "This change does not add that grant.")
        raise ProjectError(msg)
    rows: list[dict[str, Any]] = []
    for ln in out.splitlines():
        if ln.startswith("{"):
            rows.append(json.loads(ln))
    return rows


def _load_shelf(runner: PsqlRunner) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    return (
        _shelf_rows(runner, shelf.IDEAS_READ_SQL),
        _shelf_rows(runner, shelf.PROJECTS_READ_SQL),
        _shelf_rows(runner, shelf.CHOICES_READ_SQL),
    )


def _pick_landed(loaded: tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]],
                 pick: str, corr: str) -> bool:
    """True when this turn's start or end is already in the mirror, or the pick does not need one."""
    ideas, projects, _choices = loaded
    if shelf.IDEA_ID_RE.fullmatch(pick):
        idea = next((i for i in ideas if str(i.get("idea_id") or "") == pick), None)
        return bool(idea and str(idea.get("started_corr") or "") == corr
                    and str(idea.get("started_project_id") or ""))
    if shelf.PROJECT_ID_RE.fullmatch(pick):
        proj = next((p for p in projects if str(p.get("project_id") or "") == pick), None)
        return bool(proj and str(proj.get("close_corr") or "") == corr)
    return True


def _load_shelf_for_pick(runner: PsqlRunner, pick: str, corr: str,
                         ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the shelf, and wait briefly when this turn's start or end has not landed yet."""
    import time

    loaded = _load_shelf(runner)
    if _pick_landed(loaded, pick, corr):
        return loaded
    start = time.monotonic()
    for at_sec in MIRROR_RETRY_AT_SEC[1:]:
        wait = at_sec - (time.monotonic() - start)
        if wait > 0:
            time.sleep(wait)
        loaded = _load_shelf(runner)
        if _pick_landed(loaded, pick, corr):
            return loaded
    return loaded


def _flag_text(tail: list[str], name: str) -> str:
    if name not in tail:
        return ""
    i = tail.index(name)
    parts: list[str] = []
    for tok in tail[i + 1:]:
        if tok.startswith("--"):
            break
        parts.append(tok)
    return " ".join(parts).strip()


def _require_enabled(cmd: str) -> None:
    if not enabled():
        raise ProjectError(f"project {cmd} is disabled ({ENABLED_ENV}=false)")


def _as_shelf(exc: shelf.ShelfError) -> ProjectError:
    return ProjectError(str(exc))


def _active_n(projects: list[dict[str, Any]]) -> int:
    return sum(1 for p in projects if str(p.get("status") or "") == "active")


def _find_idea(ideas: list[dict[str, Any]], idea_id: str) -> dict[str, Any]:
    if not shelf.IDEA_ID_RE.fullmatch(idea_id):
        raise ProjectError(f"idea id must match idea_<12 hex>, got {idea_id!r}")
    idea = next((i for i in ideas if str(i.get("idea_id") or "") == idea_id), None)
    if idea is None:
        raise ProjectError(f"no idea {idea_id}")
    return idea


def _dt(value: Any, *, fallback: datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value or "").strip()
    if not text:
        return fallback
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _want_exists(runner: PsqlRunner, want_id: str) -> bool:
    sql = ("SELECT row_to_json(t) FROM ("
           f"SELECT want_id FROM orion_want_event WHERE want_id = '{want_id}' LIMIT 1) t")
    try:
        return bool(_shelf_rows(runner, sql))
    except ProjectError as exc:
        if "orion_want_event" in str(exc):
            raise
        raise ProjectError(f"could not read orion_want_event: {exc}") from exc


def cmd_idea(tail: list[str], runner: PsqlRunner, *, publish: Optional[Callable[[Any], None]] = None,
             now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    _require_enabled("idea")
    if "--why" not in tail:
        raise ProjectError(USAGE_IDEA)
    why_at = tail.index("--why")
    title = " ".join(tail[:why_at]).strip()
    rest = tail[why_at + 1:]
    want = None
    if "--from" in rest:
        at = rest.index("--from")
        why = " ".join(rest[:at]).strip()
        if at + 1 >= len(rest) or rest[at + 1].startswith("--"):
            raise ProjectError(USAGE_IDEA)
        want = rest[at + 1].strip()
    else:
        why = " ".join(rest).strip()
    ideas, _projects, _choices = _load_shelf(runner)
    exists = False
    if want:
        if not shelf.WANT_ID_RE.fullmatch(want):
            raise ProjectError(f"--from must be a want id (want_<12 hex>), got {want!r}")
        exists = _want_exists(runner, want)
    try:
        event = shelf.build_idea(
            ideas, title=title, why=why, want_id=want, want_exists=exists,
            corr=turn_correlation_id(), now=now or datetime.now(timezone.utc))
    except shelf.ShelfError as exc:
        raise _as_shelf(exc) from exc
    _publish_model(ORION_PROJECT_IDEA_CHANNEL, ORION_PROJECT_IDEA_KIND, event, publish)
    return [f"idea {event.idea_id}: {event.title}"], event.model_dump(mode="json")


def cmd_scope(tail: list[str], runner: PsqlRunner, *, publish: Optional[Callable[[Any], None]] = None,
              ) -> tuple[list[str], dict[str, Any]]:
    _require_enabled("scope")
    if not tail or tail[0].startswith("--"):
        raise ProjectError(USAGE_SCOPE)
    ideas, _projects, _choices = _load_shelf(runner)
    idea = _find_idea(ideas, tail[0])
    try:
        event = shelf.apply_scope(
            idea, first=_flag_text(tail, "--first"), done=_flag_text(tail, "--done"),
            stop=_flag_text(tail, "--stop"), hecate=_flag_text(tail, "--hecate"),
            corr=turn_correlation_id())
    except shelf.ShelfError as exc:
        raise _as_shelf(exc) from exc
    _publish_model(ORION_PROJECT_IDEA_CHANNEL, ORION_PROJECT_IDEA_KIND, event, publish)
    return [f"card {event.idea_id}"], event.model_dump(mode="json")


def cmd_start(tail: list[str], runner: PsqlRunner, dig_home: Path, **kwargs: Any) -> tuple[list[str], dict[str, Any]]:
    _require_enabled("start")
    if len(tail) != 1:
        raise ProjectError("usage: project start <idea_id>")
    ideas, projects, _choices = _load_shelf(runner)
    idea = _find_idea(ideas, tail[0])
    if str(idea.get("started_project_id") or "").strip():
        raise ProjectError(f"idea {idea['idea_id']} already started as {idea['started_project_id']}")
    if not shelf.card_complete(idea):
        raise ProjectError(f"idea {idea['idea_id']} needs a card before it can start")
    already = next((p for p in projects if str(p.get("idea_id") or "") == idea["idea_id"]
                    and str(p.get("status") or "") != "closed"), None)
    publish = kwargs.get("publish")
    if already is None:
        lines, body = cmd_open(
            str(idea.get("title") or ""), str(idea.get("why") or ""), runner, dig_home,
            publish=publish, now=kwargs.get("now"), socket_paths=kwargs.get("socket_paths"),
            idea_id=str(idea["idea_id"]), from_want_id=str(idea.get("from_want_id") or "") or None)
        project_id = str(body["project_id"])
        corr = str(body.get("opened_corr") or "")
    else:
        project_id = str(already["project_id"])
        corr = turn_correlation_id()
        lines, body = [f"idea {idea['idea_id']} already has project {project_id}"], {"project_id": project_id}
    try:
        marked = shelf.mark_started(idea, project_id, corr)
    except shelf.ShelfError as exc:
        raise _as_shelf(exc) from exc
    try:
        _publish_model(ORION_PROJECT_IDEA_CHANNEL, ORION_PROJECT_IDEA_KIND, marked, publish)
    except Exception as exc:  # noqa: BLE001 -- the project is open; say the idea pointer did not land
        lines.append(f"UNCONFIRMED: idea {idea['idea_id']} was not marked started ({exc})")
        body["idea_marked"] = False
        return lines, body
    lines.append(f"started from idea {idea['idea_id']}")
    body["idea_id"] = idea["idea_id"]
    body["idea_marked"] = True
    return lines, body


def cmd_end(tail: list[str], runner: PsqlRunner, *, publish: Optional[Callable[[Any], None]] = None,
            now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    _require_enabled("end")
    if not tail or tail[0].startswith("--"):
        raise ProjectError(USAGE_END)
    pid = check_project_id(tail[0])
    how = _flag_text(tail, "--as")
    note = _flag_text(tail, "--note")
    try:
        status, close_note = shelf.end_fields(how, note)
    except shelf.ShelfError as exc:
        raise _as_shelf(exc) from exc
    _ideas, projects, _choices = _load_shelf(runner)
    row = next((p for p in projects if str(p.get("project_id") or "") == pid), None)
    if row is None:
        raise ProjectError(f"no project {pid}")
    if str(row.get("status") or "") == "closed":
        raise ProjectError(f"project {pid} is already closed")
    at = now or datetime.now(timezone.utc)
    project = OrionProjectV1(
        project_id=pid, title=str(row.get("title") or ""), why=str(row.get("why") or ""),
        status=status, workdir=str(row.get("workdir") or ""),
        opened_at=_dt(row.get("opened_at"), fallback=at),
        closed_at=at if status == "closed" else None,
        last_step_corr="",
        opened_corr=str(row.get("opened_corr") or ""),
        idea_id=str(row.get("idea_id") or "") or None,
        close_note=close_note, close_corr=turn_correlation_id(),
    )
    _publish(project, publish)
    return [f"{how} {pid}: {close_note}"], project.model_dump(mode="json")


def cmd_choose(tail: list[str], runner: PsqlRunner, *, publish: Optional[Callable[[Any], None]] = None,
               now: Optional[datetime] = None) -> tuple[list[str], dict[str, Any]]:
    _require_enabled("choose")
    pick = _flag_text(tail, "--pick")
    corr = turn_correlation_id()
    ideas, projects, choices = _load_shelf_for_pick(runner, pick, corr)
    try:
        event = shelf.build_choice(
            ideas, projects, choices, pick=pick, why=_flag_text(tail, "--why"),
            started_by=_flag_text(tail, "--by"), order=_flag_text(tail, "--order"),
            corr=corr, now=now or datetime.now(timezone.utc),
            active_n=_active_n(projects))
    except shelf.ShelfError as exc:
        raise _as_shelf(exc) from exc
    if not event.changed:
        # A card or an end may still be on its way to the mirror. Wait, then trust the rows.
        import time
        start = time.monotonic()
        for at_sec in MIRROR_RETRY_AT_SEC[1:]:
            wait = at_sec - (time.monotonic() - start)
            if wait > 0:
                time.sleep(wait)
            ideas, projects, choices = _load_shelf(runner)
            if not shelf.rows_changed(ideas, projects, corr):
                continue
            try:
                event = shelf.build_choice(
                    ideas, projects, choices, pick=pick, why=_flag_text(tail, "--why"),
                    started_by=_flag_text(tail, "--by"), order=_flag_text(tail, "--order"),
                    corr=corr, now=now or datetime.now(timezone.utc),
                    active_n=_active_n(projects))
            except shelf.ShelfError:
                break
            break
    _publish_model(ORION_PROJECT_CHOICE_CHANNEL, ORION_PROJECT_CHOICE_KIND, event, publish)
    changed = "changed" if event.changed else "changed nothing"
    return [f"chose {event.pick} ({changed})"], event.model_dump(mode="json")


def cmd_choices(runner: PsqlRunner) -> tuple[list[str], dict[str, Any]]:
    """The choosing records, oldest first. This is the read. It does not choose."""
    _require_enabled("choices")
    _ideas, _projects, choices = _load_shelf(runner)
    if not choices:
        return ["no choices yet"], {"rows": []}
    lines = [f"{len(choices)} choice(s)"]
    for row in choices[-10:]:
        mark = "changed" if row.get("changed") else "changed nothing"
        lines.append(f"{row.get('pick')} ({mark}): {row.get('reason')}")
    return lines, {"rows": choices}


def cmd_sessions(runner: PsqlRunner) -> tuple[list[str], dict[str, Any]]:
    """Recent hecate project sessions (oldest first). Read-only."""
    _require_enabled("sessions")
    sql = (
        "SELECT row_to_json(t) FROM ("
        "SELECT session_id, project_id, state, asked_at, woke_at, woke_source, ready_at, "
        "end_by, closing_at, shutdown_at, ended_at, woken_by, steps_run, leases_seen, "
        "heat_verdict, peak_cabinet_temp_c, closet_temp_start_c, closet_temp_peak_c, end_reason "
        "FROM orion_project_session ORDER BY asked_at ASC) t"
    )
    rows = _shelf_rows(runner, sql)
    if not rows:
        return ["no hecate sessions yet"], {"rows": []}
    lines = [f"{len(rows)} hecate session(s)"]
    for row in rows[-10:]:
        peak = row.get("peak_cabinet_temp_c")
        peak_s = f" peak_cab={peak:.1f}C" if peak is not None else ""
        closet = row.get("closet_temp_peak_c")
        closet_s = f" peak_closet={closet:.1f}C" if closet is not None else ""
        lines.append(
            f"{row.get('session_id')} {row.get('project_id')} [{row.get('state')}] "
            f"woken_by={row.get('woken_by')} steps={row.get('steps_run')} "
            f"end={row.get('end_reason') or '-'}{peak_s}{closet_s}"
        )
    return lines, {"rows": rows}


def _run_shelf(cmd: str, tail: list[str], runner: PsqlRunner, dig_home: Path, **kwargs: Any,
               ) -> tuple[list[str], dict[str, Any]]:
    if cmd == "idea":
        return cmd_idea(tail, runner, publish=kwargs.get("publish"), now=kwargs.get("now"))
    if cmd == "scope":
        return cmd_scope(tail, runner, publish=kwargs.get("publish"))
    if cmd == "start":
        return cmd_start(tail, runner, dig_home, **kwargs)
    if cmd == "end":
        return cmd_end(tail, runner, publish=kwargs.get("publish"), now=kwargs.get("now"))
    if cmd == "choose":
        return cmd_choose(tail, runner, publish=kwargs.get("publish"), now=kwargs.get("now"))
    if cmd == "choices":
        return cmd_choices(runner)
    if cmd == "sessions":
        return cmd_sessions(runner)
    raise ProjectError(USAGE)


# --- Slice 2: active slots and project steps -------------------------------------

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
    active_slot: Optional[int] = None


@dataclass(frozen=True)
class StepRow:
    step_id: str
    project_id: str
    correlation_id: str
    produced: int
    artifact: Optional[str] = None
    note: Optional[str] = None
    # Aware UTC. asyncpg (and every future writer) binds this as timestamptz — keep datetime here
    # so call sites cannot reintroduce ISO-string binds.
    closed_at: Optional[datetime] = None
    workdir: Optional[str] = None
    # Migration v5. None on a row closed before it, and whenever the changed names could not be read.
    plan_updated: Optional[bool] = None
    review_verdict: Optional[str] = None
    review_quote: Optional[str] = None
    review_commits: Optional[tuple[str, ...]] = None
    review_refused: Optional[str] = None  # why a due review was not recorded


@dataclass(frozen=True)
class StepReview:
    """One review: either a checked verdict with its quote and commits, or why it was refused."""
    verdict: Optional[str] = None
    quote: Optional[str] = None
    commits: Optional[tuple[str, ...]] = None
    refused: Optional[str] = None


class ProjectStore(Protocol):
    def count_active(self) -> int: ...
    def insert(self, row: ProjectRow) -> None: ...
    def list_rows(self) -> list[ProjectRow]: ...
    def close(self, project_id: str, closed_at: str) -> bool: ...
    def set_last_step_corr(self, project_id: str, correlation_id: str) -> None: ...
    def record_step(self, project_id: str, correlation_id: str, produced: int,
                    artifact: Optional[str] = None, note: Optional[str] = None,
                    workdir: Optional[str] = None, plan_updated: Optional[bool] = None,
                    review: Optional[StepReview] = None) -> StepRow: ...
    def step_by_correlation(self, correlation_id: str) -> Optional[StepRow]: ...
    def last_artifact(self, project_id: str) -> Optional[str]: ...
    def why_and_closed_steps(self, project_id: str) -> Optional[tuple[str, int]]: ...


class MemoryStore:
    """In-memory store for unit tests (no Postgres)."""

    def __init__(self, rows: Optional[list[ProjectRow]] = None) -> None:
        self.rows: list[ProjectRow] = list(rows or [])
        self.steps: list[StepRow] = []

    def count_active(self) -> int:
        return sum(1 for r in self.rows if r.status == "active")

    def insert(self, row: ProjectRow) -> None:
        if any(r.project_id == row.project_id for r in self.rows):
            raise ProjectError(f"project {row.project_id} already exists")
        if row.status == "active":
            used = {r.active_slot for r in self.rows if r.status == "active" and r.active_slot is not None}
            slot = _assign_slot(self.count_active(), used)
            row = replace(row, active_slot=slot)
        self.rows.append(row)

    def list_rows(self) -> list[ProjectRow]:
        return list(self.rows)

    def close(self, project_id: str, closed_at: str) -> bool:
        for i, r in enumerate(self.rows):
            if r.project_id == project_id:
                if r.status == "closed":
                    return True
                self.rows[i] = replace(r, status="closed", closed_at=closed_at, active_slot=None)
                return True
        return False

    def set_last_step_corr(self, project_id: str, correlation_id: str) -> None:
        for i, r in enumerate(self.rows):
            if r.project_id == project_id:
                self.rows[i] = replace(r, last_step_corr=correlation_id)
                return
        raise ProjectError(f"no project {project_id}")

    def record_step(self, project_id: str, correlation_id: str, produced: int,
                    artifact: Optional[str] = None, note: Optional[str] = None,
                    workdir: Optional[str] = None, plan_updated: Optional[bool] = None,
                    review: Optional[StepReview] = None) -> StepRow:
        if not any(r.project_id == project_id for r in self.rows):
            raise ProjectError(f"no project {project_id}")
        prior = self.step_by_correlation(correlation_id)
        if prior is not None:
            return prior
        step = _new_step_row(project_id, correlation_id, produced, artifact, note, workdir, plan_updated, review)
        self.steps.append(step)
        self.set_last_step_corr(project_id, correlation_id)
        return step

    def step_by_correlation(self, correlation_id: str) -> Optional[StepRow]:
        matches = [s for s in self.steps if s.correlation_id == correlation_id]
        return matches[-1] if matches else None

    def last_artifact(self, project_id: str) -> Optional[str]:
        arts = [s.artifact for s in self.steps
                if s.project_id == project_id and s.produced == 1 and s.artifact]
        return arts[-1] if arts else None

    def why_and_closed_steps(self, project_id: str) -> Optional[tuple[str, int]]:
        for r in self.rows:
            if r.project_id == project_id:
                return r.why, sum(1 for s in self.steps if s.project_id == project_id)
        return None


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _now_dt() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _require_aware(value: Any, *, field: str = "closed_at") -> datetime:
    """Refuse naive datetimes — guessing UTC hides a 7h off-by-tz (Orion PR #4526 Q4)."""
    if not isinstance(value, datetime):
        raise ProjectError(f"{field} must be datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        raise ProjectError(f"{field} must be timezone-aware (refusing naive)")
    return value


def _closed_at_from_db(value: Any) -> Optional[datetime]:
    """Read path: keep the row usable. Naive values get UTC with a warning (exports strip offsets).

    The write path still uses ``_require_aware`` and refuses naive — that is where a wrong hour
    would be persisted as confident truth.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            logger.warning(
                "project_step_closed_at_naive_coerced_utc value=%r", value.isoformat())
            return value.replace(tzinfo=timezone.utc)
        return value
    text = str(value).strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        logger.warning("project_step_closed_at_naive_coerced_utc value=%r", text)
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _assign_slot(active_n: int, used: set[Optional[int]]) -> int:
    """Lowest free slot in 1..3, or refuse when the cap or the slots are full."""
    free = [s for s in ACTIVE_SLOTS if s not in used]
    if active_n >= MAX_ACTIVE or not free:
        raise ProjectError(
            f"refused: no free active_slot (slots 1..{MAX_ACTIVE}; "
            f"already {active_n} active, max {MAX_ACTIVE})"
        )
    return free[0]


def _storable(text: Optional[str]) -> Optional[str]:
    """Text Postgres will take. A refusal quotes a file Orion wrote: a NUL or half a surrogate pair in it would
    fail the insert, and Prime would send the same delivery again until the deadline."""
    if text is None:
        return None
    return text.replace(chr(0), "").encode("utf-8", errors="replace").decode("utf-8")[:300]


def _new_step_row(project_id: str, correlation_id: str, produced: int,
                  artifact: Optional[str], note: Optional[str],
                  workdir: Optional[str] = None, plan_updated: Optional[bool] = None,
                  review: Optional[StepReview] = None) -> StepRow:
    if produced not in (0, 1):
        raise ProjectError(f"produced must be 0 or 1, got {produced!r}")
    artifact_s = (artifact or "").strip() or None
    note_s = (note or "").strip() or None
    if produced == 1 and not artifact_s:
        raise ProjectError("produced 1 needs an artifact commit hash")
    if produced == 0 and artifact_s:
        raise ProjectError("produced 0 does not carry an artifact")
    if produced == 0 and not note_s:
        note_s = NO_TRACE_NOTE
    folder = (workdir or "").strip() or None
    review = review or StepReview()
    return StepRow(
        step_id=f"step_{secrets.token_hex(8)}",
        project_id=project_id,
        correlation_id=correlation_id,
        produced=produced,
        artifact=artifact_s if produced == 1 else None,
        note=note_s,
        closed_at=_now_dt(),
        workdir=folder,
        plan_updated=plan_updated,
        review_verdict=review.verdict,
        review_quote=review.quote,
        review_commits=review.commits,
        review_refused=_storable(review.refused),
    )


HEAD_UNREAD_NOTE = "before head unread"


def step_close_from_heads(before_head: Optional[str], after_head: Optional[str],
                          *, before_known: bool = True,
                          ) -> tuple[int, Optional[str], Optional[str]]:
    """(produced, artifact, note) from git HEAD before the step and after it.

    A different non-empty after-HEAD is a commit: produced 1, artifact is that hash.
    ``before_known=False`` means the before read failed: never treat a later HEAD as this
    step's commit (produced 0, note ``before head unread``). An empty repo is
    ``before_known=True`` with an empty before string.
    Anything else left no lasting trace: produced 0, note is ``no lasting trace``.
    """
    if not before_known:
        return 0, None, HEAD_UNREAD_NOTE
    before = (before_head or "").strip()
    after = (after_head or "").strip()
    if after and after != before:
        return 1, after, None
    return 0, None, NO_TRACE_NOTE


_HEAD_RE = re.compile(r"^[0-9a-f]{7,64}$")
# A project folder is one Orion can rewrite. Reading HEAD from files never loads
# repo-local core.hooksPath, core.fsmonitor, include.path, or protocol helpers.
# Git runs only when the folder has no .git metadata (not a repo). Command-line
# -c still overrides those keys, and GIT_CONFIG_COUNT=0 drops injected config.
_GIT_HARDEN = (
    "-c", "core.fsmonitor=",
    "-c", "core.hooksPath=/dev/null",
    "-c", "protocol.ext.allow=never",
    "-c", "core.sshCommand=",
    "-c", "core.askPass=",
    "-c", "credential.helper=",
)
_PACKED_REFS_MAX = 2_000_000


def _git_hardened_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_COUNT"] = "0"
    env.pop("GIT_CONFIG_PARAMETERS", None)
    return env


def _read_text_capped(path: Path, limit: int) -> Optional[str]:
    """The file's text, or None when it is unread, too big, or not a plain file.

    O_NONBLOCK: Orion writes these folders, and opening a named pipe would otherwise hang Hub's event loop.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except (OSError, ValueError):
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        with os.fdopen(os.dup(fd), "rb") as fh:
            return fh.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return None
    finally:
        os.close(fd)


def _git_dir_of(workdir: Path) -> Optional[Path]:
    """The git directory for ``workdir``, or None when this folder is not a checkout.

    ``.git`` may be a directory or a ``gitdir:`` file (a linked worktree).
    """
    pointer = workdir / ".git"
    try:
        is_dir = pointer.is_dir()
        is_file = pointer.is_file()
    except OSError:
        return None
    if is_dir:
        return pointer
    if not is_file:
        return None
    text = _read_text_capped(pointer, 4096)
    if not text:
        return None
    line = text.strip()
    if not line.lower().startswith("gitdir:"):
        return None
    raw = line.split(":", 1)[1].strip()
    if not raw:
        return None
    target = Path(raw)
    if not target.is_absolute():
        target = pointer.parent / target
    try:
        target = target.resolve()
    except (OSError, ValueError, RuntimeError):  # a NUL in the path, or a loop of links
        return None
    try:
        return target if target.is_dir() else None
    except OSError:
        return None


def _ref_is_safe(ref: str) -> bool:
    if not ref.startswith("refs/") or "//" in ref:
        return False
    return ".." not in Path(ref).parts


class _HeadUnread(Exception):
    """HEAD files exist but cannot be trusted. Do not treat that as an empty repo."""


def _resolve_git_ref(git_dir: Path, ref: str, depth: int = 0) -> Optional[str]:
    """The commit hash a ref names.

    None means the ref is absent (an unborn branch). ``_HeadUnread`` means the
    files are present but unreadable, too large, or not a hash — not an empty repo.
    """
    if depth > 4 or not _ref_is_safe(ref):
        raise _HeadUnread()
    loose = git_dir / ref
    try:
        loose_exists = loose.is_file()
    except OSError as exc:
        raise _HeadUnread() from exc
    if loose_exists:
        text = _read_text_capped(loose, 256)
        if not text:
            raise _HeadUnread()
        body = text.strip()
        if body.lower().startswith("ref:"):
            return _resolve_git_ref(git_dir, body.split(":", 1)[1].strip(), depth + 1)
        token = body.split()[0] if body else ""
        if _HEAD_RE.fullmatch(token):
            return token
        raise _HeadUnread()
    packed = git_dir / "packed-refs"
    try:
        if not packed.is_file():
            return None
        if packed.stat().st_size > _PACKED_REFS_MAX:
            raise _HeadUnread()
    except _HeadUnread:
        raise
    except OSError as exc:
        raise _HeadUnread() from exc
    text = _read_text_capped(packed, _PACKED_REFS_MAX)
    if text is None:
        raise _HeadUnread()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("^"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == ref and _HEAD_RE.fullmatch(parts[0]):
            return parts[0]
    return None


def _head_from_files(folder: str) -> tuple[str, Optional[str]]:
    """HEAD from ``.git`` files. ``defer`` means there is no checkout to read."""
    try:
        workdir = Path(folder)
        git_dir = _git_dir_of(workdir)
    except OSError:
        return "error", None
    if git_dir is None:
        return "defer", None
    head_path = git_dir / "HEAD"
    try:
        if not head_path.is_file():
            return "error", None
    except OSError:
        return "error", None
    text = _read_text_capped(head_path, 256)
    if text is None:
        return "error", None
    body = text.strip()
    if _HEAD_RE.fullmatch(body.split()[0] if body else ""):
        return "ok", body.split()[0]
    if body.lower().startswith("ref:"):
        ref = body.split(":", 1)[1].strip()
        if not _ref_is_safe(ref):
            return "error", None
        try:
            resolved = _resolve_git_ref(git_dir, ref)
        except _HeadUnread:
            return "error", None
        if resolved:
            return "ok", resolved
        # Named branch, no loose ref and no packed-refs line: the repo has no commit yet.
        return "empty", None
    return "error", None


def _head_from_git(folder: str, run: Callable[..., Any]) -> tuple[str, Optional[str]]:
    try:
        proc = run(
            ["git", *_GIT_HARDEN, "-C", folder, "rev-parse", "--verify", "--quiet", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
            env=_git_hardened_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return "error", None
    code = int(getattr(proc, "returncode", 1) or 0)
    if code == 0:
        head = str(getattr(proc, "stdout", "") or "").strip()
        if _HEAD_RE.fullmatch(head):
            return "ok", head
        return "error", None
    # Exit 1 with --quiet --verify: the repo exists and HEAD does not (no commit yet).
    # Exit 128: fatal — the folder is missing, not a repo, or git cannot read it.
    # Those are not the same: 128 must stay unread so a later hash is not credited.
    if code == 1:
        return "empty", None
    return "error", None


def git_head_status(workdir: str, *, run: Callable[..., Any] = subprocess.run,
                    ) -> tuple[str, Optional[str]]:
    """(status, head). status is ``ok`` (hash), ``empty`` (no commit yet), or ``error`` (unread).

    A checkout is read from ``.git/HEAD`` and ``.git/refs`` (or ``packed-refs``) so repo-local
    hooks and fsmonitor never run. Git is invoked only when the folder has no ``.git``, and
    then with hooks, fsmonitor, and external protocol helpers turned off.
    """
    folder = (workdir or "").strip()
    if not folder:
        return "error", None
    status, head = _head_from_files(folder)
    if status != "defer":
        return status, head
    return _head_from_git(folder, run)


def git_head(workdir: str, *, run: Callable[..., Any] = subprocess.run) -> Optional[str]:
    """The commit at HEAD in ``workdir``, or None when empty or unread. Prefer ``git_head_status``."""
    status, head = git_head_status(workdir, run=run)
    return head if status == "ok" else None


def resolve_before_head(captured: Optional[str], last_artifact: Optional[str],
                        *, captured_ok: bool = True) -> tuple[Optional[str], bool]:
    """(before_head, before_known).

    A successful capture (hash or empty repo) is known. A failed capture falls back to the
    last produced artifact when one exists (still known). A failed capture with no artifact
    is unknown: the closer must not credit a later HEAD to this step.
    """
    if captured_ok:
        cap = (captured or "").strip()
        if cap:
            return cap, True
        # Empty-repo capture: still known. Prefer last artifact when one exists.
        art = (last_artifact or "").strip()
        return (art or None), True
    art = (last_artifact or "").strip()
    if art:
        return art, True
    return None, False


# --- commit info from objects (#4707) ---------------------------------------------------------

_COMMIT_OBJ_MAX = 2_000_000
_COMMIT_SUBJECT_MAX = 500
# A commit object is a loose zlib object; reading it never runs git, so repo-local hooks,
# fsmonitor, and protocol helpers stay off, same rule as the HEAD readers above.
# Three different reasons a credited step's note is not a commit subject, kept apart (Orion r1
# on PR #4776, q6): the object was not read (packed after gc, missing, or git failed), the
# commit was read but its message has no subject line, or the clock/window could not be checked.
_UNTRUSTED_NOTE = "commit unread (packed, missing, or git failed): credited on head change alone"
NO_SUBJECT_NOTE = "commit read, no subject line"
WINDOW_UNCHECKED_SUFFIX = " (window unchecked: credited on head change alone)"
# Which files the commit changed could not be read, so the plan-only rule was not applied.
FILES_UNREAD_SUFFIX = " (files unread)"
# The subject is typed by whoever made the commit (a coding session, Juniper), not by Orion.
# The note quotes it and says where it came from, so it never reads as Orion's own account.
COMMIT_NOTE_PREFIX = "commit: "


def commit_subject_note(subject: str) -> str:
    """The note for a credited commit: its subject, quoted and labeled as the commit's words."""
    return f"{COMMIT_NOTE_PREFIX}{json.dumps(subject, ensure_ascii=False)}"


def _objects_dir(git_dir: Path) -> Path:
    """Where this checkout keeps its objects.

    A linked worktree's gitdir (``.git/worktrees/<name>``) has no objects of its own; its
    ``commondir`` file names the shared git dir, relative to the gitdir. Read it capped.
    """
    common = _read_text_capped(git_dir / "commondir", 4096)
    if common and common.strip():
        target = Path(common.strip())
        if not target.is_absolute():
            target = git_dir / target
        try:
            target = target.resolve()
            if target.is_dir():
                return target / "objects"
        except (OSError, ValueError, RuntimeError):
            pass
    return git_dir / "objects"


def _loose_obj_path(git_dir: Path, sha: str) -> Path:
    return _objects_dir(git_dir) / sha[:2] / sha[2:]


def read_loose_object(git_dir: Path, sha: str) -> Optional[bytes]:
    """One whole loose object (header included), or None when it is packed, missing, too big or broken.

    Never runs git. Reading packs by hand is out of scope, and a pack read through git would load
    config from a folder Orion can rewrite, so unread is the honest answer.
    """
    try:
        path = _loose_obj_path(git_dir, sha)
        if not path.is_file() or path.stat().st_size > _COMMIT_OBJ_MAX:
            return None
        with path.open("rb") as fh:
            data = fh.read(_COMMIT_OBJ_MAX + 1)
        # max_length bounds the inflate; a small compressed object that blows past the
        # ceiling is not parsed in pieces — it is unread (same rule as _PACKED_REFS_MAX).
        deco = zlib.decompressobj()
        raw = deco.decompress(data, _COMMIT_OBJ_MAX)
        return raw if deco.eof else None
    except (OSError, zlib.error, MemoryError):
        return None


def read_commit_info(folder: str, sha: str, *,
                     run: Callable[..., Any] = subprocess.run) -> Optional[dict[str, Any]]:
    """``{"subject": str, "committer_at": datetime | None}`` for one commit, or None when unread.

    Loose object first (zlib, no git process). Only when the folder has no ``.git`` metadata
    does this call git — hardened, like ``git_head_status``. Never raises: an unread commit
    is None, and the caller decides what to do with that.
    """
    sha = (sha or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
        return None
    try:
        workdir = Path(folder)
        git_dir = _git_dir_of(workdir)
        exists = workdir.is_dir()
    except OSError:
        return None
    if git_dir is not None:
        raw = read_loose_object(git_dir, sha)
        return _parse_commit_object(raw) if raw is not None else None
    if not exists:
        return None
    # Not a checkout readable from files: hardened git, same posture as _head_from_git.
    try:
        proc = run(
            ["git", *_GIT_HARDEN, "-C", str(folder), "show", "-s", "--format=%s%n%x00%ct", sha],
            capture_output=True, text=True, timeout=5, check=False, env=_git_hardened_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if int(getattr(proc, "returncode", 1) or 0) != 0:
        return None
    out = str(getattr(proc, "stdout", "") or "").strip()
    subject, _, epoch = out.partition("\x00")
    info: dict[str, Any] = {"subject": _clean_subject(subject), "committer_at": _epoch_to_dt(epoch)}
    return info


def _parse_commit_object(raw: bytes) -> Optional[dict[str, Any]]:
    """The subject and committer time from a decompressed loose commit object."""
    text = raw.decode("utf-8", errors="replace")
    nul = text.find("\x00")
    if nul < 0:
        return None
    header_fields = text[:nul].split()
    if len(header_fields) != 2 or header_fields[0] != "commit" or not header_fields[1].isdigit():
        return None
    body = text[nul + 1:]
    header, _, message = body.partition("\n\n")
    committer_at = None
    for line in header.splitlines():
        if line.startswith("committer "):
            parts = line.split()
            if len(parts) >= 4:
                committer_at = _epoch_to_dt(parts[-2])
            break
    subject = ""
    for line in message.splitlines():
        if line.strip():
            subject = line
            break
    return {"subject": _clean_subject(subject), "committer_at": committer_at}


def _clean_subject(subject: Any) -> str:
    return " ".join(str(subject or "").split())[:_COMMIT_SUBJECT_MAX]


def _epoch_to_dt(value: Any) -> Optional[datetime]:
    try:
        return datetime.fromtimestamp(int(str(value).strip()), timezone.utc)
    except (TypeError, ValueError, OSError, OverflowError):
        return None


# --- run-window credit (#4714) -----------------------------------------------------------------

# Short on purpose. The carry prompt cuts the ledger line (LEDGER_LINE_MAX in Hub's intention_order.py),
# and the experience label is cut at 300 characters (issue #5000), so the sha and the clock have to sit in front of the window.
OUT_OF_WINDOW_NOTE = "outside"


def _iso_z(at: datetime) -> str:
    return at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def out_of_window_note(sha: Optional[str], committer_at: datetime,
                       window_start: datetime, window_end: datetime) -> str:
    """The refused-credit note, carrying its own evidence (Orion r2 on PR #4776, q2 and q5).

    A produced-0 row has no artifact column to hold the refused commit, and the run window lives
    in tables Orion's read role cannot read (issue #4171). So the note names the commit, its
    committer clock, and the window Hub compared it to. Anyone who can read the row and the
    folder can check the verdict, and a later rule (issue #4800) can re-judge the row.
    """
    sha_s = (sha or "").strip()
    # An empty id must not look like a name. A real close always has the after-HEAD here:
    # produced 1 requires a non-empty after, and "outside" is only reached from that path.
    named = sha_s if sha_s else "commit id unread"
    return (f"{OUT_OF_WINDOW_NOTE}: {named} clocked {_iso_z(committer_at)}; "
            f"window {_iso_z(window_start)} to {_iso_z(window_end)}")
# A commit clocked at most this far before the run was created is still this step's: the
# carry facts can lag object writes by seconds, and a few minutes of skew between the
# committer clock and the run store is normal. Farther back is another turn's work.
WINDOW_SLACK_SEC = 900.0
# The end is the run's terminal event, written by durable-runs (Postgres clock_timestamp())
# only after the turn finished — after its last commit. Its only error is clock skew between
# the committer's host and Postgres, so the end gets a small slack, not the start's 15 min:
# a commit minutes after the run completed is a later turn's work (Orion r1 on PR #4776, q2).
WINDOW_END_SLACK_SEC = 120.0


def credit_commit_in_window(committer_at: Optional[datetime], *, window_start: Optional[datetime],
                            window_end: Optional[datetime], slack_sec: float = WINDOW_SLACK_SEC,
                            end_slack_sec: float = WINDOW_END_SLACK_SEC,
                            ) -> str:
    """``"credit"`` | ``"outside"`` | ``"unknown"`` for one commit against the step's run window.

    A missing clock or a missing window boundary is ``unknown`` — never assume inside.
    """
    if committer_at is None or window_start is None or window_end is None:
        return "unknown"
    if (window_start - timedelta(seconds=slack_sec) <= committer_at
            <= window_end + timedelta(seconds=end_slack_sec)):
        return "credit"
    return "outside"


def step_close_from_commit(before_head: Optional[str], after_head: Optional[str],
                           commit_info: Optional[dict[str, Any]], *,
                           before_known: bool = True,
                           window_start: Optional[datetime] = None,
                           window_end: Optional[datetime] = None,
                           ) -> tuple[int, Optional[str], Optional[str]]:
    """(produced, artifact, note) with the commit read and the run window checked.

    Same produced/artifact verdict as ``step_close_from_heads``, plus:
    - a credited commit's note is its subject, quoted and labeled ``commit: "..."`` so another
      author's words never read as Orion's own account (the label stops being only a hash);
    - a commit clocked outside the step's run window is not this step's work — produced 0,
      note ``outside: <sha> clocked <when>; window <start> to <end>``
      (#4714; the Done-when test pins exactly this);
    - an unread commit or window still credits the head change but says so in the note.
    """
    produced, artifact, base_note = step_close_from_heads(
        before_head, after_head, before_known=before_known)
    if produced != 1:
        return produced, artifact, base_note
    verdict = credit_commit_in_window(
        (commit_info or {}).get("committer_at"), window_start=window_start, window_end=window_end)
    if verdict == "outside":
        # "outside" is only returned when the clock and both window ends were read.
        return 0, None, out_of_window_note(
            after_head, commit_info["committer_at"], window_start, window_end)
    if commit_info is None:
        return produced, artifact, _UNTRUSTED_NOTE
    subject = _clean_subject(commit_info.get("subject"))
    note = commit_subject_note(subject) if subject else NO_SUBJECT_NOTE
    if verdict == "unknown":
        note += WINDOW_UNCHECKED_SUFFIX
    return produced, artifact, note


# --- the plan and the review: which files a step changed ----------------------------------------

PLAN_FILE = "PLAN.md"
REVIEW_FILE = "REVIEW.json"
_PLANNING_FILES = frozenset({PLAN_FILE, REVIEW_FILE})
PLAN_ONLY_NOTE = "plan only"
REVIEW_ONLY_NOTE = "review only"
NO_FILES_NOTE = "commit changed no files"


@dataclass(frozen=True)
class StepVerdict:
    produced: int
    artifact: Optional[str]
    note: Optional[str]
    plan_updated: Optional[bool] = None


def judge_step(before_head: Optional[str], after_head: Optional[str], *, before_known: bool = True,
               commit_info: Optional[dict[str, Any]] = None,
               window_start: Optional[datetime] = None, window_end: Optional[datetime] = None,
               changed: Optional[Mapping[str, bool]] = None) -> StepVerdict:
    """The one close rule, for every writer of a step row.

    First the HEAD and window rules. Then, for a credited commit, the names it changed
    (``project_plan.changed_names``: top-level name -> is it a file there now). Only the plan or the
    review changed: produced 0, note ``plan only``, or ``review only`` when the plan did not change; then
    ``plan_updated`` is True or None, never False, because no work ran ahead of the plan. Nothing changed: produced 0. Other files changed:
    produced 1, and ``plan_updated`` says whether the plan moved with them. ``changed=None`` means the
    names could not be read: the HEAD verdict stands, ``plan_updated`` stays None and the note says so. A
    produced 1 row with neither was closed before this rule existed.
    """
    if commit_info is not None or (window_start is not None and window_end is not None):
        produced, artifact, note = step_close_from_commit(
            before_head, after_head, commit_info, before_known=before_known,
            window_start=window_start, window_end=window_end)
    else:
        produced, artifact, note = step_close_from_heads(before_head, after_head, before_known=before_known)
    if produced != 1:
        return StepVerdict(produced, artifact, note)
    if changed is None:
        return StepVerdict(produced, artifact, f"{note or ''}{FILES_UNREAD_SUFFIX}".strip())
    if not changed:
        return StepVerdict(0, None, NO_FILES_NOTE)
    plan_updated = bool(changed.get(PLAN_FILE, False))
    if set(changed) <= _PLANNING_FILES:
        note = PLAN_ONLY_NOTE if PLAN_FILE in changed else REVIEW_ONLY_NOTE
        return StepVerdict(0, None, note, plan_updated or None)
    return StepVerdict(produced, artifact, note, plan_updated)


def close_project_step(store: ProjectStore, project_id: str, correlation_id: str,
                       before_head: Optional[str], after_head: Optional[str],
                       *, before_known: bool = True, workdir: Optional[str] = None,
                       commit_info: Optional[dict[str, Any]] = None,
                       window_start: Optional[datetime] = None,
                       window_end: Optional[datetime] = None,
                       changed: Optional[Mapping[str, bool]] = None,
                       review: Optional[StepReview] = None) -> StepRow:
    """Write one ``orion_project_step`` from HEAD before the turn and HEAD after.

    Hub's deliver path calls this when an ``intention.carry`` whose source is ``project_step``
    finishes (``notes_only``: no chat ping). The row is the close. ``workdir`` is the folder
    whose HEAD was judged, so the experience row can say which folder the step ran in.

    When ``commit_info`` and the run window are given, the commit is read and credited only
    inside that window (#4707 subject-as-note, #4714 window credit). Without them the close
    keeps its old head-compare verdict — the caller says why they were unavailable.
    """
    verdict = judge_step(before_head, after_head, before_known=before_known, commit_info=commit_info,
                         window_start=window_start, window_end=window_end, changed=changed)
    return store.record_step(project_id, correlation_id, verdict.produced, verdict.artifact, verdict.note,
                             workdir=workdir, plan_updated=verdict.plan_updated, review=review)


# --- which note is landing (Orion r2 on PR #4776, q4) -------------------------------------------

STEP_NOTE_UNREAD = "commit unread"
STEP_NOTE_OTHER = "other"
# Printed even at 0, so a missing kind is a line and not silence. ``other`` is omitted until a row
# has a note this code does not write.
CENSUS_KINDS = (
    "subject quoted",
    "subject quoted, window unchecked",
    "no subject line",
    "no subject line, window unchecked",
    "commit unread",
    "commit outside the window",
    "before head unread",
    "no lasting trace",
    "plan only",
    "review only",
    "commit changed no files",
    "empty note",
)
# The whole row, so the read also works on a table that has no plan_updated yet (migration v5).
_STEPS_SQL = "SELECT row_to_json(t) FROM (SELECT * FROM orion_project_step ORDER BY closed_at) t"


def files_unread(note: Optional[str]) -> bool:
    return (note or "").rstrip().endswith(FILES_UNREAD_SUFFIX.strip())


def step_note_kind(note: Optional[str]) -> str:
    """Which close rule wrote this note. ``other`` means a note this code does not write."""
    text = (note or "").strip()
    if files_unread(text):
        text = text[:-len(FILES_UNREAD_SUFFIX.strip())].rstrip()
    if not text:
        return "empty note"
    if text.startswith(OUT_OF_WINDOW_NOTE + ":"):
        return "commit outside the window"
    if text == _UNTRUSTED_NOTE:
        return STEP_NOTE_UNREAD
    if text == HEAD_UNREAD_NOTE:
        return "before head unread"
    if text == NO_TRACE_NOTE:
        return "no lasting trace"
    if text in (PLAN_ONLY_NOTE, REVIEW_ONLY_NOTE, NO_FILES_NOTE):
        return text
    unchecked = text.endswith(WINDOW_UNCHECKED_SUFFIX)
    body = text[:-len(WINDOW_UNCHECKED_SUFFIX)] if unchecked else text
    if body == NO_SUBJECT_NOTE:
        kind = "no subject line"
    elif body.startswith(COMMIT_NOTE_PREFIX + '"'):
        kind = "subject quoted"
    else:
        return STEP_NOTE_OTHER
    return f"{kind}, window unchecked" if unchecked else kind


def cmd_steps(runner: PsqlRunner) -> tuple[list[str], dict[str, Any]]:
    """`project steps`: how many closed steps carry each kind of note, and the newest of each.

    The commit subject is read from loose objects only. After git packs a folder, every close
    there turns into ``commit unread`` and the window check is skipped. Each row says so, but
    nothing counted them; this is the count.
    """
    try:
        rows = _psql_rows(runner, _STEPS_SQL)
    except RuntimeError as exc:
        raise ProjectError(_readonly_hint(exc)) from exc
    if not rows:
        return ["no project steps yet"], {"steps": 0, "kinds": {}}
    kinds: dict[str, dict[str, Any]] = {
        kind: {"count": 0, "produced": 0, "newest": "", "step_id": "", "project_id": ""}
        for kind in CENSUS_KINDS
    }
    for row in rows:  # oldest first, so the last one seen is the newest
        entry = kinds.setdefault(step_note_kind(row.get("note")), {
            "count": 0, "produced": 0, "newest": "", "step_id": "", "project_id": "",
        })
        entry["count"] += 1
        entry["produced"] += 1 if str(row.get("produced")) == "1" else 0
        if row.get("closed_at"):
            entry["newest"] = row.get("closed_at")
            entry["step_id"] = row.get("step_id") or ""
            entry["project_id"] = row.get("project_id") or ""
    lines = [f"{len(rows)} project step(s)"]
    # ``SELECT *`` names every column, so a missing key means the table is behind this code.
    v5_missing = "plan_updated" not in rows[-1]
    for kind, entry in sorted(kinds.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        if entry["count"] == 0 and kind == STEP_NOTE_OTHER:
            continue
        if entry["count"] == 0:
            lines.append(f"0 {kind}")
            continue
        newest = entry["newest"] or "close time missing"
        step = entry["step_id"] or "step id missing"
        project = entry["project_id"] or "project id missing"
        lines.append(
            f"{entry['count']} {kind} (produced {entry['produced']}, "
            f"newest {newest}, {step}, {project})"
        )
    made = [row for row in rows if str(row.get("produced")) == "1"]
    unread = sum(1 for row in made if files_unread(row.get("note")))
    old_rule = sum(1 for row in made if not row.get("plan_updated") and not files_unread(row.get("note")))
    lines.append(f"{unread} produced with the changed files unread (a plan-only commit would still count there)")
    lines.append(f"{old_rule} produced under the old rule, before a plan-only commit stopped counting")
    reviews: dict[str, dict[str, str]] = {}
    for row in rows:  # oldest first, so each project keeps its newest recorded review
        if row.get("review_verdict"):
            reviews[str(row.get("project_id") or "project id missing")] = {
                "verdict": str(row["review_verdict"]), "closed_at": str(row.get("closed_at") or "close time missing")}
    for pid, review in sorted(reviews.items()):
        lines.append(f"{pid}: your newest review said {review['verdict']} at {review['closed_at']} "
                     "(your own judgement, not checked)")
    if v5_missing:
        lines.append("migration v5 is not applied here: a Hub with this code cannot close any step, so a finished "
                     "step writes no row and Prime keeps sending the close until its deadline")
    if kinds.get(STEP_NOTE_UNREAD, {}).get("count"):
        lines.append("commit unread: Hub could not read the commit (packed after gc, missing, or git failed), "
                     "so those steps have no subject and no window check")
    if kinds.get(STEP_NOTE_OTHER, {}).get("count"):
        lines.append("other: a note this code does not write; read the rows")
    return lines, {"steps": len(rows), "kinds": kinds, "files_unread": unread, "old_rule": old_rule,
                   "v5_missing": v5_missing, "reviews": reviews}


# --- Postgres store (live) -------------------------------------------------------------------

_INSERT_SQL = (
    "INSERT INTO orion_project "
    "(project_id, title, why, status, workdir, opened_at, closed_at, last_step_corr, active_slot) "
    "VALUES (%s, %s, %s, %s, %s, %s::timestamptz, NULL, NULL, %s)"
)
_COUNT_SQL = "SELECT count(*) FROM orion_project WHERE status = 'active'"
_USED_SLOTS_SQL = (
    "SELECT active_slot FROM orion_project "
    "WHERE status = 'active' AND active_slot IS NOT NULL"
)
_LOCK_SQL = "SELECT pg_advisory_xact_lock(%s)"
_LIST_SQL = (
    "SELECT project_id, title, why, status, workdir, opened_at, closed_at, last_step_corr, active_slot "
    "FROM orion_project ORDER BY opened_at DESC"
)
_CLOSE_SQL = (
    "UPDATE orion_project SET status = 'closed', closed_at = %s::timestamptz, active_slot = NULL "
    "WHERE project_id = %s AND status <> 'closed'"
)
_LAST_STEP_SQL = "UPDATE orion_project SET last_step_corr = %s WHERE project_id = %s"
_STEP_COLS = (
    "step_id, project_id, correlation_id, produced, artifact, note, closed_at, workdir, "
    "plan_updated, review_verdict, review_quote, review_commits, review_refused"
)
_INSERT_STEP_SQL = (
    "INSERT INTO orion_project_step "
    f"({_STEP_COLS}) "
    "VALUES (%s, %s, %s, %s, %s, %s, %s::timestamptz, %s, %s, %s, %s, %s, %s)"
)
_STEP_BY_CORR_SQL = (
    f"SELECT {_STEP_COLS} "
    "FROM orion_project_step WHERE correlation_id = %s ORDER BY closed_at DESC LIMIT 1"
)
_LAST_ARTIFACT_SQL = (
    "SELECT artifact FROM orion_project_step "
    "WHERE project_id = %s AND produced = 1 AND artifact IS NOT NULL "
    "ORDER BY closed_at DESC LIMIT 1"
)
_PROJECT_EXISTS_SQL = "SELECT 1 FROM orion_project WHERE project_id = %s"
_WHY_AND_STEPS_SQL = (
    "SELECT p.why, (SELECT count(*) FROM orion_project_step s WHERE s.project_id = p.project_id) AS closed_steps "
    "FROM orion_project p WHERE p.project_id = %s"
)


# The newest recorded review, as both readers must see it: the step's prompt (LEDGER_SQL) and Prime's choice
# (orion/prime/project_concerns.py). step_id settles two steps closed at the same moment.
def newest_review_sql(column: str, project: str) -> str:
    return (f"(SELECT r.{column} FROM orion_project_step r WHERE r.project_id = {project} "
            "AND r.review_verdict IS NOT NULL ORDER BY r.closed_at DESC, r.step_id DESC LIMIT 1)")


# The last closed steps of one project, for every step's prompt (Hub). Title and why are already in the prompt, so
# a row holds only what the step did. The newest is always first. closed_steps counts all of them (the window runs
# before LIMIT): it says when a review is due. last_verdict is the newest recorded review, however old.
LEDGER_SQL = f"""
SELECT s.produced, s.artifact, s.note, s.closed_at, s.plan_updated, s.review_verdict, s.review_refused,
       count(*) OVER () AS closed_steps,
       {newest_review_sql("review_verdict", "$1")} AS last_verdict
FROM orion_project_step s
WHERE s.project_id = $1
ORDER BY s.closed_at DESC
LIMIT 3
"""


def _step_params(step: StepRow) -> tuple[Any, ...]:
    """The insert's values, in ``_STEP_COLS`` order."""
    return (step.step_id, step.project_id, step.correlation_id, step.produced, step.artifact, step.note,
            _require_aware(step.closed_at), step.workdir, step.plan_updated, step.review_verdict,
            step.review_quote, list(step.review_commits) if step.review_commits is not None else None,
            step.review_refused)


def _step_from_tuple(r: Any) -> StepRow:
    """A positional row in ``_STEP_COLS`` order. A shorter row leaves the later fields None."""
    return _step_from_row(dict(zip(_STEP_COLS.split(", "), r)))


def is_unique_violation(exc: BaseException) -> bool:
    """Postgres 23505 (unique_violation), including asyncpg and psycopg2."""
    code = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
    if str(code or "") == "23505":
        return True
    name = type(exc).__name__.lower()
    if "uniqueviolation" in name:
        return True
    return "duplicate key" in str(exc).lower()


class PsqlStore:
    """Sync writer for dig's own DSN (ORION_MESH_EDGE_PG_DSN).

    Hub's step close does not use this class. Hub writes through the asyncpg pool
    it already holds for the intention adapter (``AsyncpgProjectStore``).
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
                slot = None
                if row.status == "active":
                    cur.execute(_LOCK_SQL, (ACTIVE_SLOT_LOCK,))
                    cur.fetchone()
                    cur.execute(_COUNT_SQL)
                    counted = cur.fetchone()
                    active_n = int(counted[0]) if counted else 0
                    cur.execute(_USED_SLOTS_SQL)
                    used = {int(r[0]) for r in cur.fetchall()}
                    slot = _assign_slot(active_n, used)
                cur.execute(
                    _INSERT_SQL,
                    (row.project_id, row.title, row.why, row.status, row.workdir, row.opened_at, slot),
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
                        active_slot=int(r[8]) if len(r) > 8 and r[8] is not None else None,
                    ))
                return out
        return self._run(_do)

    def close(self, project_id: str, closed_at: str) -> bool:
        def _do(conn: Any) -> bool:
            with conn.cursor() as cur:
                cur.execute(_CLOSE_SQL, (closed_at, project_id))
                n = cur.rowcount
                if n == 0:
                    cur.execute(_PROJECT_EXISTS_SQL, (project_id,))
                    return cur.fetchone() is not None
            return True
        return self._run(_do)

    def set_last_step_corr(self, project_id: str, correlation_id: str) -> None:
        def _do(conn: Any) -> None:
            with conn.cursor() as cur:
                cur.execute(_LAST_STEP_SQL, (correlation_id, project_id))
                if cur.rowcount == 0:
                    raise ProjectError(f"no project {project_id}")
        self._run(_do)

    def record_step(self, project_id: str, correlation_id: str, produced: int,
                    artifact: Optional[str] = None, note: Optional[str] = None,
                    workdir: Optional[str] = None, plan_updated: Optional[bool] = None,
                    review: Optional[StepReview] = None) -> StepRow:
        step = _new_step_row(project_id, correlation_id, produced, artifact, note, workdir, plan_updated, review)

        def _do(conn: Any) -> StepRow:
            with conn.cursor() as cur:
                cur.execute(_PROJECT_EXISTS_SQL, (project_id,))
                if cur.fetchone() is None:
                    raise ProjectError(f"no project {project_id}")
                cur.execute(_INSERT_STEP_SQL, _step_params(step))
                cur.execute(_LAST_STEP_SQL, (correlation_id, project_id))
            return step
        try:
            return self._run(_do)
        except Exception as exc:
            if not is_unique_violation(exc):
                raise
            # A unique index on correlation_id (migration v4) means this carry already closed.
            existing = self.step_by_correlation(correlation_id)
            if existing is None:
                raise
            return existing

    def step_by_correlation(self, correlation_id: str) -> Optional[StepRow]:
        def _do(conn: Any) -> Optional[StepRow]:
            with conn.cursor() as cur:
                cur.execute(_STEP_BY_CORR_SQL, (correlation_id,))
                row = cur.fetchone()
                return _step_from_tuple(row) if row else None
        return self._run(_do)

    def last_artifact(self, project_id: str) -> Optional[str]:
        def _do(conn: Any) -> Optional[str]:
            with conn.cursor() as cur:
                cur.execute(_LAST_ARTIFACT_SQL, (project_id,))
                row = cur.fetchone()
                return str(row[0]) if row and row[0] is not None else None
        return self._run(_do)

    def why_and_closed_steps(self, project_id: str) -> Optional[tuple[str, int]]:
        def _do(conn: Any) -> Optional[tuple[str, int]]:
            with conn.cursor() as cur:
                cur.execute(_WHY_AND_STEPS_SQL, (project_id,))
                row = cur.fetchone()
                return (str(row[0] or ""), int(row[1])) if row else None
        return self._run(_do)


def _step_from_row(row: Any) -> StepRow:
    if isinstance(row, Mapping):
        workdir = row.get("workdir")
        artifact = row.get("artifact")
        note = row.get("note")
        commits = row.get("review_commits")
        return StepRow(
            step_id=str(row.get("step_id")),
            project_id=str(row.get("project_id")),
            correlation_id=str(row.get("correlation_id")),
            produced=int(row.get("produced") or 0),
            artifact=str(artifact) if artifact is not None else None,
            note=str(note) if note is not None else None,
            closed_at=_closed_at_from_db(row.get("closed_at")),
            workdir=str(workdir) if workdir is not None else None,
            plan_updated=row.get("plan_updated"),
            review_verdict=row.get("review_verdict"),
            review_quote=row.get("review_quote"),
            review_commits=tuple(commits) if commits is not None else None,
            review_refused=row.get("review_refused"),
        )
    return _step_from_tuple(row)


_INSERT_STEP_ASYNC = (
    "INSERT INTO orion_project_step "
    f"({_STEP_COLS}) "
    "VALUES ($1, $2, $3, $4, $5, $6, $7::timestamptz, $8, $9, $10, $11, $12, $13)"
)
_STEP_BY_CORR_ASYNC = (
    f"SELECT {_STEP_COLS} "
    "FROM orion_project_step WHERE correlation_id = $1 ORDER BY closed_at DESC LIMIT 1"
)
_LAST_ARTIFACT_ASYNC = (
    "SELECT artifact FROM orion_project_step "
    "WHERE project_id = $1 AND produced = 1 AND artifact IS NOT NULL "
    "ORDER BY closed_at DESC LIMIT 1"
)
_PROJECT_EXISTS_ASYNC = "SELECT 1 FROM orion_project WHERE project_id = $1"
_WHY_AND_STEPS_ASYNC = _WHY_AND_STEPS_SQL.replace("%s", "$1")
_LAST_STEP_ASYNC = "UPDATE orion_project SET last_step_corr = $1 WHERE project_id = $2"


class AsyncpgProjectStore:
    """Step reads and the step close on Hub's existing asyncpg pool.

    That pool is ``app.state.memory_pg_pool`` (``RECALL_PG_DSN``), the same pool
    the project-step adapter uses to fetch ``orion_project``. Hub does not open a
    second DSN for the close. The example DSN user is ``postgres``
    (``services/orion-hub/.env_example``), who already owns these tables.
    ``orion_readonly`` is select-only and does not authorize this write.
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def step_by_correlation(self, correlation_id: str) -> Optional[StepRow]:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(_STEP_BY_CORR_ASYNC, correlation_id)
            return _step_from_row(row) if row else None

    async def last_artifact(self, project_id: str) -> Optional[str]:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(_LAST_ARTIFACT_ASYNC, project_id)
            if not row:
                return None
            value = row.get("artifact") if isinstance(row, Mapping) else row[0]
            return str(value) if value is not None else None

    async def why_and_closed_steps(self, project_id: str) -> Optional[tuple[str, int]]:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(_WHY_AND_STEPS_ASYNC, project_id)
            return (str(row["why"] or ""), int(row["closed_steps"])) if row else None

    async def record_step(self, project_id: str, correlation_id: str, produced: int,
                          artifact: Optional[str] = None, note: Optional[str] = None,
                          workdir: Optional[str] = None, plan_updated: Optional[bool] = None,
                          review: Optional[StepReview] = None) -> StepRow:
        step = _new_step_row(project_id, correlation_id, produced, artifact, note, workdir, plan_updated, review)
        try:
            async with self._pool.acquire() as conn:
                async with conn.transaction():
                    found = await conn.fetchval(_PROJECT_EXISTS_ASYNC, project_id)
                    if not found:
                        raise ProjectError(f"no project {project_id}")
                    await conn.execute(_INSERT_STEP_ASYNC, *_step_params(step))
                    await conn.execute(_LAST_STEP_ASYNC, correlation_id, project_id)
            return step
        except ProjectError:
            raise
        except Exception as exc:
            if not is_unique_violation(exc):
                raise
            existing = await self.step_by_correlation(correlation_id)
            if existing is None:
                raise
            return existing


def default_store() -> ProjectStore:
    return PsqlStore()
