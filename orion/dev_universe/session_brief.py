"""Resume labels and exit briefs for one Claude Code session.

Reads ``custom-title.json`` (``/rename``), the dev-universe ``snapshot.json``, and
Hub ``GET /api/session-threads`` for Orion's question rounds. Missing files are
named in the brief (``session: missing``, ``snapshot: missing``). Hub failure
is the word ``unavailable``. An empty thread list is ``no thread``. A draft
pull request counts with the open ones. The CLI does not raise.

``next`` names the session this one handed off to, from the coordination log
(``log.jsonl``), with the command that opens it. It follows later handoffs too,
so the answer is the newest session in the line, not one that has also ended.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from orion.dev_universe.control.log import EventLog
from orion.dev_universe.snapshot import DEFAULT_PROJECTS_ROOT, DEFAULT_STATE_DIR
from orion.session_threads.core import MAX_QUESTION_ROUNDS_PER_THREAD, question_rounds_used

LIST_CLIP = 80
BRIEF_CLIP = 200
MAX_BRIEF_FILES = 12
MAX_HUB_PRS = 5
HUB_BUDGET_S = 2.0
# The hook gives "next" 3 s in all. No tmux check starts after the first number of seconds,
# and one check takes at most the second, so the checks end within 2 s.
TMUX_BUDGET_S = 1.0
TMUX_CHECK_TIMEOUT_S = 1.0
DEFAULT_SNAPSHOT_PATH = DEFAULT_STATE_DIR / "snapshot.json"
DEFAULT_HUB_URL = "http://localhost:8080"

HubGet = Callable[[str, float], dict[str, Any]]
Clock = Callable[[], float]
# True: running. False: no such server. None: tmux did not answer, so nobody knows.
TmuxAlive = Callable[[str], bool | None]


def project_dir_name(cwd: str) -> str:
    """Claude's project folder: the absolute path with each ``/`` turned into ``-``."""
    text = str(cwd or "").strip()
    if not text:
        return ""
    if not text.startswith("/"):
        text = "/" + text
    text = text.rstrip("/") or "/"
    return text.replace("/", "-")


def _norm(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def clip(text: str, n: int) -> str:
    text = _norm(text)
    if len(text) <= n:
        return text
    if n <= 1:
        return "…"
    return text[: n - 1] + "…"


def _safe_session_id(session_id: str) -> str | None:
    sid = (session_id or "").strip()
    if not sid or sid in {".", ".."} or "/" in sid or "\\" in sid or ".." in sid:
        return None
    return sid


def _read_custom_title(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(data, dict):
        return None
    title = data.get("customTitle")
    if not isinstance(title, str):
        return None
    return _norm(title) or None


def load_rename(session_id: str, *, claude_projects_root: Path | str, cwd: str | None = None) -> str | None:
    """``customTitle`` for this session. The cwd's project dir wins; otherwise any project dir."""
    sid = _safe_session_id(session_id)
    if sid is None:
        return None
    root = Path(claude_projects_root)
    ordered: list[Path] = []
    if cwd:
        encoded = project_dir_name(cwd)
        if encoded:
            ordered.append(root / encoded / sid / "custom-title.json")
    try:
        found = list(root.glob(f"*/{sid}/custom-title.json"))
    except OSError:
        found = []
    seen: set[str] = set()
    for path in ordered + found:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        title = _read_custom_title(path)
        if title:
            return title
    return None


def load_snapshot(snapshot_path: Path | str) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def load_snapshot_session(session_id: str, *, snapshot_path: Path | str) -> dict[str, Any] | None:
    snap = load_snapshot(snapshot_path)
    if not snap:
        return None
    for row in snap.get("sessions") or []:
        if isinstance(row, dict) and row.get("id") == session_id:
            return row
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _bodies_by_number(bodies: list | None, kind: str) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for body in bodies or []:
        if not isinstance(body, dict) or body.get("kind") != kind:
            continue
        number = _as_int(body.get("number"))
        if number is None or number in out:
            continue
        out[number] = body
    return out


def _numbers(values: Any) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for value in values or []:
        number = _as_int(value)
        if number is None or number in seen:
            continue
        seen.add(number)
        out.append(number)
    return out


def _is_open_state(state: Any) -> bool:
    return _norm(state).lower() in {"open", "draft"}


def open_pr_numbers(session: dict[str, Any] | None, bodies: list | None) -> list[int]:
    """Pull request numbers on this session whose snapshot body state is open or draft."""
    if not session:
        return []
    by_number = _bodies_by_number(bodies, "pr")
    return [n for n in _numbers(session.get("prs")) if _is_open_state((by_number.get(n) or {}).get("state"))]


def _folder_label(folder: str | None) -> str:
    if not folder:
        return ""
    text = str(folder).rstrip("/")
    name = Path(text).name
    return name or text


def format_list_entry(
    *,
    state: str,
    tmux: str,
    folder: str | None,
    rename: str | None,
    title: str | None,
    last_prompt: str | None,
    open_pr_count: int,
) -> tuple[str, str | None]:
    """One resume row: primary label, then last prompt and an open-PR hint when they add something."""
    rename_n = _norm(rename)
    title_n = _norm(title)
    last_n = _norm(last_prompt)
    if rename_n:
        primary_raw = rename_n
    elif title_n:
        primary_raw = title_n
    else:
        primary_raw = _norm(tmux)
    primary = clip(primary_raw, LIST_CLIP) if primary_raw else _norm(tmux)
    folder_n = _folder_label(folder)
    tmux_n = _norm(tmux)
    if tmux_n and folder_n:
        paren = f"{tmux_n} · {folder_n}"
    else:
        paren = tmux_n or folder_n
    left = "  ".join(part for part in (_norm(state), primary) if part)
    line1 = f"{left}  ({paren})" if paren else left
    parts: list[str] = []
    # Compare to the label on line 1 (rename wins), not only the first prompt.
    if last_n and last_n != primary_raw:
        parts.append(clip(last_n, LIST_CLIP))
    if isinstance(open_pr_count, int) and not isinstance(open_pr_count, bool) and open_pr_count > 0:
        parts.append(f"open PRs: {open_pr_count}")
    line2 = "  ".join(parts) if parts else None
    return line1, line2


def _thread_status(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return _norm(value)


def _post_merge(turns: list[dict[str, Any]]) -> bool:
    for turn in turns:
        meta = turn.get("meta")
        if isinstance(meta, dict) and meta.get("post_merge_findings"):
            return True
    return False


def orion_rounds_for_pr(pr: int, *, hub_get: HubGet, timeout: float, now: Clock | None = None) -> str:
    """How far Orion's review of this pull request has gone.

    ``no thread`` when Hub has no thread. ``post-merge`` when any turn carries
    ``meta.post_merge_findings``. Otherwise ``N/3``, plus Hub's thread status
    when it sent one (``1/3 asked``). ``unavailable`` when Hub does not answer.
    """
    clock = now or time.monotonic
    start = clock()

    def left() -> float:
        return timeout - (clock() - start)

    try:
        if left() <= 0:
            return "unavailable"
        listed = hub_get(f"/api/session-threads?pr={int(pr)}", left())
        if not isinstance(listed, dict) or "threads" not in listed:
            return "unavailable"
        threads = listed.get("threads")
        if not isinstance(threads, list):
            return "unavailable"
        if not threads:
            return "no thread"
        thread_id = ""
        listed_status = ""
        for row in threads:
            if not isinstance(row, dict) or not isinstance(row.get("thread_id"), str):
                continue
            thread_id = row["thread_id"].strip()
            if thread_id:
                listed_status = _thread_status(row.get("status"))
                break
        if not thread_id:
            return "unavailable"
        if left() <= 0:
            return "unavailable"
        detail = hub_get("/api/session-threads/" + quote(thread_id, safe=""), left())
        if not isinstance(detail, dict) or not isinstance(detail.get("turns"), list):
            return "unavailable"
        turns = [turn for turn in detail["turns"] if isinstance(turn, dict)]
        if _post_merge(turns):
            return "post-merge"
        used = question_rounds_used(turns)
        label = f"{used}/{MAX_QUESTION_ROUNDS_PER_THREAD}"
        status = _thread_status(detail.get("status")) or listed_status
        if status:
            return f"{label} {status}"
        return label
    except Exception:  # noqa: BLE001 -- Hub failure is a label, not a crash
        return "unavailable"


def tmux_alive(name: str) -> bool | None:
    """Whether a tmux server with this name still holds its session. None when it did not answer."""
    try:
        proc = subprocess.run(["tmux", "-L", name, "has-session"], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=TMUX_CHECK_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.returncode == 0


def tmux_names_for_session(session_id: str, ended_dir: Path | str) -> list[str]:
    """Every cc-* name that has held this session, newest first.

    A resumed session gets a new tmux name. The hook's ``track`` writes the session id to
    ``ended/<name>.live`` while it runs, and ``ended`` moves it to ``<name>.txt``. Files only:
    asking every tmux socket is too slow for the hook's time limit.
    """
    found: dict[str, float] = {}
    try:
        paths = [p for p in Path(ended_dir).iterdir() if p.suffix in {".live", ".txt"}]
    except OSError:
        return []
    for path in paths:
        name = _safe_tmux(path.name.removesuffix(path.suffix))
        if name is None or name.endswith(".brief") or _parse_ended(path).get("session") != session_id:
            continue
        try:
            found[name] = max(found.get(name, 0.0), path.stat().st_mtime)
        except OSError:
            continue
    return sorted(found, key=lambda n: found[n], reverse=True)


def next_session(session_id: str, events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest session in this one's line of handoffs, or None when it never handed off.

    ``{tmux, session_id, folder, hops}``. A session that handed off twice (it was
    resumed) counts its last handoff, and a successor she stopped does not count.
    ``tmux`` is None when the log has no spawn row.
    """
    last_spawn: dict[str, str] = {}
    spawned: dict[str, dict[str, Any]] = {}
    bound: dict[str, str] = {}
    for event in events:
        kind, spawn_id = event.get("kind"), event.get("spawn_id")
        if kind == "successor_stopped" and isinstance(event.get("from_session"), str):
            last_spawn.pop(event["from_session"], None)  # this event carries no spawn_id
            continue
        if not isinstance(spawn_id, str) or not spawn_id:
            continue
        if kind == "handoff" and isinstance(event.get("from_session"), str):
            last_spawn[event["from_session"]] = spawn_id
        elif kind == "spawned":
            spawned.setdefault(spawn_id, event)
        elif kind == "session_bound" and isinstance(event.get("session_id"), str):
            bound.setdefault(spawn_id, event["session_id"])
    current: str | None = session_id
    seen: set[str] = set()
    found: dict[str, Any] | None = None
    while current and current not in seen and current in last_spawn:
        seen.add(current)
        spawn_id = last_spawn[current]
        row = spawned.get(spawn_id) or {}
        current = bound.get(spawn_id)
        found = {"tmux": _safe_tmux(row.get("tmux") or ""), "session_id": _safe_session_id(current or ""),
                 "folder": _norm(row.get("folder")), "hops": len(seen)}
    return found


def next_session_lines(
    session_id: str | None,
    *,
    state: Path | str | None = None,
    ended_dir: Path | str,
    alive: TmuxAlive = tmux_alive,
    now: Clock | None = None,
) -> list[str]:
    """What to print about the next session. Empty when this session did not hand off.

    A successor that was resumed runs under another tmux name, so every name that held its
    session id is checked. Running wins over an ended pane, and that over no answer.
    """
    if not session_id:
        return []
    log = EventLog(state)
    if not log.path.is_file():
        return ["next session: unknown (no handoff log)"]
    found = next_session(session_id, log.all())
    if found is None:
        return []
    tmux, sid, folder = found["tmux"], found["session_id"], found["folder"]
    later = f", {found['hops']} handoffs on" if found["hops"] > 1 else ""
    names = [tmux] if tmux else []
    if sid:
        names += [n for n in tmux_names_for_session(sid, ended_dir) if n != tmux]
    clock = now or time.monotonic
    start = clock()
    ended = silent = None
    for name in names:
        up = alive(name) if clock() - start < TMUX_BUDGET_S else None
        if up is None:
            silent = silent or name
        elif up and (Path(ended_dir) / f"{name}.showing").exists():
            ended = ended or name
        elif up:
            return [f"next session: {name} (running{later})", f"  tmux -L {name} attach"]
    if ended:
        return [f"next session: {ended} (ended{later}; open it and press r to resume)",
                f"  tmux -L {ended} attach"]
    if silent:
        return [f"next session: {silent} (tmux did not answer{later}; it may still be running)",
                f"  tmux -L {silent} attach"]
    name = tmux or "name not logged"
    if sid:
        go = f"cd {shlex.quote(folder)} && " if folder else ""
        return [f"next session: {name} (closed{later}; this resumes it)", f"  {go}claude --resume {sid}"]
    return [f"next session: {name} (closed{later}; its session id was not logged)"]


def _review_rounds(
    open_nums: list[int],
    *,
    hub_get: HubGet,
    hub_budget_s: float,
    now: Clock | None,
) -> dict[int, str]:
    clock = now or time.monotonic
    start = clock()
    rounds: dict[int, str] = {}
    fetched = 0
    for number in open_nums:
        if fetched >= MAX_HUB_PRS:
            rounds[number] = "skipped"
            continue
        remaining = hub_budget_s - (clock() - start)
        if remaining <= 0:
            rounds[number] = "unavailable"
            fetched += 1
            continue
        rounds[number] = orion_rounds_for_pr(number, hub_get=hub_get, timeout=remaining, now=clock)
        fetched += 1
    return rounds


def _add(lines: list[str], label: str, value: Any, *, limit: int | None = None) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int):
        text = str(value)
    else:
        text = _norm(value)
        if not text:
            return
        if limit is not None:
            text = clip(text, limit)
    if text == "":
        return
    lines.append(f"{label}: {text}")


def _section(lines: list[str], title: str, rows: list[str]) -> None:
    if not rows:
        return
    if lines:
        lines.append("")
    lines.append(title)
    lines.extend(rows)


def format_brief(
    *,
    session: dict[str, Any] | None,
    bodies: list | None,
    rename: str | None,
    ended: dict[str, Any] | None,
    hub_get: HubGet | None = None,
    hub_budget_s: float = HUB_BUDGET_S,
    now: Clock | None = None,
    session_missing: bool = False,
    snapshot_note: str | None = None,
    snapshot_built_at: str | None = None,
    next_lines: list[str] | None = None,
) -> str:
    """Full exit brief. Open and draft PRs get Orion review rounds.

    ``snapshot_note`` is ``missing`` or ``no-row``. ``snapshot_built_at`` is the
    snapshot file's ``built_at`` when it loaded. ``next_lines`` go first, because
    the pane cuts a long brief from the bottom.
    """
    lines: list[str] = []
    if next_lines:
        lines.extend(next_lines)
        lines.append("")
    if session_missing:
        lines.append("session: missing")
    built = _norm(snapshot_built_at)
    if built:
        lines.append(f"snapshot: {built}")
    if snapshot_note == "missing":
        lines.append("snapshot: missing")
    elif snapshot_note == "no-row":
        lines.append("snapshot: no row for this session")
    _add(lines, "rename", rename, limit=BRIEF_CLIP)
    session = session if isinstance(session, dict) else None
    if session:
        _add(lines, "first prompt", session.get("title"), limit=BRIEF_CLIP)
        _add(lines, "last prompt", session.get("last_prompt"), limit=BRIEF_CLIP)
        _add(lines, "workstream", session.get("workstream"))
        if isinstance(session.get("human_turns"), int) and not isinstance(session.get("human_turns"), bool):
            _add(lines, "human turns", session.get("human_turns"))
        _add(lines, "model", session.get("model"))
    ended = ended if isinstance(ended, dict) else None
    cwd = _norm((ended or {}).get("cwd")) or (_norm((session or {}).get("cwd")) if session else "")
    _add(lines, "cwd", cwd)
    if ended:
        _add(lines, "ended_at", ended.get("ended_at"))
        _add(lines, "status", ended.get("status"))

    pr_bodies = _bodies_by_number(bodies, "pr")
    issue_bodies = _bodies_by_number(bodies, "issue")
    pr_nums = _numbers((session or {}).get("prs")) if session else []
    open_nums = open_pr_numbers(session, bodies)
    getter = hub_get or default_hub_get
    rounds = _review_rounds(open_nums, hub_get=getter, hub_budget_s=hub_budget_s, now=now) if open_nums else {}

    handoffs: list[str] = []
    for item in (session or {}).get("derived_from") or []:
        if not isinstance(item, dict):
            continue
        parent = item.get("id")
        parent_s = parent.strip() if isinstance(parent, str) else ""
        if not parent_s:
            continue
        via = _norm(item.get("via"))
        handoffs.append(f"- {parent_s} via {via}" if via else f"- {parent_s}")
    _section(lines, "Handoffs", handoffs)

    specs = [f"- {path}" for path in ((session or {}).get("specs") or []) if isinstance(path, str) and path.strip()]
    _section(lines, "Specs", specs)

    pr_rows: list[str] = []
    for number in pr_nums:
        body = pr_bodies.get(number) or {}
        parts = [f"PR #{number}"]
        title = _norm(body.get("title"))
        state = _norm(body.get("state"))
        if title:
            parts.append(title)
        if state:
            parts.append(state)
        pr_rows.append("- " + "  ".join(parts))
        if number in rounds:
            pr_rows.append(f"  Orion reviews: {rounds[number]}")
    _section(lines, "Pull requests", pr_rows)

    issue_rows: list[str] = []
    for number in _numbers((session or {}).get("issues_filed")) if session else []:
        body = issue_bodies.get(number) or {}
        title = _norm(body.get("title"))
        issue_rows.append(f"- issue #{number}  {title}" if title else f"- issue #{number}")
    _section(lines, "Issues", issue_rows)

    files = [path for path in ((session or {}).get("files") or []) if isinstance(path, str) and path.strip()]
    total = session.get("files_total") if session else None
    if not isinstance(total, int) or isinstance(total, bool) or total < len(files):
        total = len(files)
    shown = files[:MAX_BRIEF_FILES]
    file_rows = [f"- {path}" for path in shown]
    extra = total - len(shown)
    if extra > 0:
        file_rows.append(f"- ({extra} more)")
    _section(lines, "Files", file_rows)
    return "\n".join(lines)


def default_hub_get(path: str, timeout: float) -> dict[str, Any]:
    """One Hub GET. Raises on failure; callers turn that into ``unavailable``."""
    base = (os.environ.get("ORION_HUB_URL") or DEFAULT_HUB_URL).rstrip("/")
    if not path.startswith("/"):
        path = "/" + path
    req = urllib.request.Request(base + path, method="GET", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- Hub on this host
        payload = json.loads(resp.read().decode("utf-8") or "{}")
    if not isinstance(payload, dict):
        raise ValueError("hub payload was not an object")
    return payload


def list_label_lines(
    *,
    session_id: str,
    tmux: str,
    cwd: str,
    state: str,
    snapshot_path: Path | str,
    projects_root: Path | str,
) -> tuple[str, str | None]:
    snap = load_snapshot(snapshot_path)
    session = None
    bodies: list = []
    if snap:
        for row in snap.get("sessions") or []:
            if isinstance(row, dict) and row.get("id") == session_id:
                session = row
                break
        raw_bodies = snap.get("bodies")
        if isinstance(raw_bodies, list):
            bodies = raw_bodies
    folder = cwd or (_norm((session or {}).get("cwd")) if session else "")
    rename = load_rename(session_id, claude_projects_root=projects_root, cwd=folder or None)
    return format_list_entry(
        state=state,
        tmux=tmux,
        folder=folder,
        rename=rename,
        title=(session or {}).get("title") if session else None,
        last_prompt=(session or {}).get("last_prompt") if session else None,
        open_pr_count=len(open_pr_numbers(session, bodies)),
    )


def _parse_ended(path: Path) -> dict[str, str]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {}
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            out[key] = value.strip()
    return out


def _safe_tmux(name: str) -> str | None:
    name = (name or "").strip()
    if not name or "/" in name or "\\" in name or name.startswith(".") or ".." in name:
        return None
    return name


def write_brief_file(
    *,
    tmux: str,
    ended_dir: Path | str,
    snapshot_path: Path | str,
    projects_root: Path | str,
    hub_get: HubGet | None = None,
    state: Path | str | None = None,
    alive: TmuxAlive = tmux_alive,
) -> Path | None:
    """Write ``ended/<tmux>.brief.txt`` whenever that tmux name's ended row exists.

    A missing session id or a missing snapshot is written as its own line. The
    file is not written when the tmux name is unsafe or the ended row is absent.
    """
    name = _safe_tmux(tmux)
    if name is None:
        return None
    directory = Path(ended_dir)
    ended_path = directory / f"{name}.txt"
    if not ended_path.is_file():
        return None
    meta = _parse_ended(ended_path)
    session_id = meta.get("session") or ""
    safe_sid = _safe_session_id(session_id)
    snap = load_snapshot(snapshot_path)
    session = None
    bodies: list = []
    built_at = None
    snapshot_note: str | None = "missing"
    if isinstance(snap, dict):
        snapshot_note = None
        raw_built = snap.get("built_at")
        if isinstance(raw_built, str):
            built_at = _norm(raw_built) or None
        if safe_sid:
            for row in snap.get("sessions") or []:
                if isinstance(row, dict) and row.get("id") == safe_sid:
                    session = row
                    break
            if session is None:
                snapshot_note = "no-row"
        raw_bodies = snap.get("bodies")
        if isinstance(raw_bodies, list):
            bodies = raw_bodies
    cwd = meta.get("cwd") or (_norm((session or {}).get("cwd")) if session else "")
    rename = load_rename(safe_sid, claude_projects_root=projects_root, cwd=cwd or None) if safe_sid else None
    text = format_brief(
        session=session,
        bodies=bodies,
        rename=rename,
        ended=meta,
        hub_get=hub_get or default_hub_get,
        session_missing=safe_sid is None,
        snapshot_note=snapshot_note,
        snapshot_built_at=built_at,
        next_lines=next_session_lines(safe_sid, state=state, ended_dir=directory, alive=alive),
    )
    if not text.endswith("\n"):
        text += "\n"
    dest = directory / f"{name}.brief.txt"
    tmp = directory / f"{name}.brief.txt.tmp"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(dest)
    except OSError:
        return None
    return dest


def _main(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(prog="orion.dev_universe.session_brief")
    sub = parser.add_subparsers(dest="cmd", required=True)

    list_p = sub.add_parser("list-label", help="print the resume row for one session")
    list_p.add_argument("--session", default="")
    list_p.add_argument("--tmux", default="")
    list_p.add_argument("--cwd", default="")
    list_p.add_argument("--state", default="")
    list_p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT_PATH)
    list_p.add_argument("--projects-root", type=Path, default=DEFAULT_PROJECTS_ROOT)

    write_p = sub.add_parser("write-brief", help="write ended/<tmux>.brief.txt")
    write_p.add_argument("--tmux", required=True)
    write_p.add_argument("--ended-dir", type=Path, required=True)
    write_p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT_PATH)
    write_p.add_argument("--projects-root", type=Path, default=DEFAULT_PROJECTS_ROOT)

    next_p = sub.add_parser("next", help="print the session this one handed off to, if any")
    next_p.add_argument("--tmux", required=True)
    next_p.add_argument("--ended-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "next":
        name = _safe_tmux(args.tmux)
        sid = _safe_session_id(_parse_ended(args.ended_dir / f"{name}.txt").get("session") or "") if name else None
        for line in next_session_lines(sid, ended_dir=args.ended_dir):
            print(line)
        return 0
    if args.cmd == "list-label":
        line1, line2 = list_label_lines(
            session_id=args.session,
            tmux=args.tmux,
            cwd=args.cwd,
            state=args.state,
            snapshot_path=args.snapshot,
            projects_root=args.projects_root,
        )
        print(line1)
        if line2:
            print(f"  {line2}")
        return 0
    write_brief_file(
        tmux=args.tmux,
        ended_dir=args.ended_dir,
        snapshot_path=args.snapshot,
        projects_root=args.projects_root,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 -- the resume list must keep going
        return 0


if __name__ == "__main__":
    sys.exit(main())
