"""Which Claude sessions are running right now, and which ones the map can open.

Live list: ``claude agents --json`` (documented "for scripts; works without a terminal").
Openable: an interactive session whose process is the pane of a ``cc-*`` tmux server,
the one-server-per-session layout scripts/claude_tmux.bash creates. A session started
outside tmux is live but cannot be opened from a browser: its terminal is a window on
another machine.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

TMUX_NAME_RE = re.compile(r"^cc-[A-Za-z0-9_-]{1,60}$")
Runner = Callable[[list[str]], str]


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout).strip()[:300] or f"{cmd[0]} exit {proc.returncode}")
    return proc.stdout


def tmux_socket_dir() -> Path:
    return Path(os.environ.get("TMUX_TMPDIR", "/tmp")) / f"tmux-{os.getuid()}"


# What tmux says when a socket file is all that is left of a server.
_NO_SERVER = ("no server running", "No such file or directory", "Connection refused")


def tmux_panes(run: Runner = _run, socket_dir: Path | None = None,
               failed: dict[str, str] | None = None) -> dict[int, dict[str, Any]]:
    """pane pid -> {tmux, attached} for every live cc-* server. A dead socket is skipped. A server
    that did not answer for another reason, such as a timeout, is put in failed: name -> why."""
    out: dict[int, dict[str, Any]] = {}
    d = socket_dir or tmux_socket_dir()
    if not d.is_dir():
        return out
    names = [s.name for s in sorted(d.glob("cc-*")) if TMUX_NAME_RE.match(s.name)]

    def read(name: str) -> str:
        try:
            return run(["tmux", "-L", name, "list-panes", "-a", "-F", "#{pane_pid}\t#{session_attached}"])
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if failed is not None and not any(m in str(exc) for m in _NO_SERVER):
                failed[name] = "timed out" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)[:120]
            return ""

    # One tmux process per server, and there can be hundreds of servers.
    with ThreadPoolExecutor(max_workers=16) as pool:
        texts = list(pool.map(read, names))
    for name, text in zip(names, texts):
        for line in text.splitlines():
            parts = line.split("\t")
            if len(parts) == 2 and parts[0].isdigit():
                out[int(parts[0])] = {"tmux": name, "attached": int(parts[1] or 0)}
    return out


_RESUME_ARG_RE = re.compile(r"--resume[ =]['\"]?([0-9a-fA-F-]{36})")


def tmux_resumed(run: Runner = _run, socket_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """session id -> {tmux, attached, dead} for every cc-* server whose pane was started
    with `--resume <id>` (claude or cursor-agent). This is how a session resumed from the
    sessions table, or with r on a brief pane, is found while it runs: `claude agents`
    does not list Cursor sessions, and a fresh resume has no Claude pid yet."""
    out: dict[str, dict[str, Any]] = {}
    d = socket_dir or tmux_socket_dir()
    if not d.is_dir():
        return out
    names = [s.name for s in sorted(d.glob("cc-*")) if TMUX_NAME_RE.match(s.name)]

    def read(name: str) -> str:
        try:
            return run(["tmux", "-L", name, "list-panes", "-a", "-F",
                        "#{pane_dead}\t#{session_attached}\t#{pane_start_command}"])
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return ""

    # Same shape as tmux_panes: one tmux process per server, and there can be hundreds.
    with ThreadPoolExecutor(max_workers=16) as pool:
        texts = list(pool.map(read, names))
    for name, text in zip(names, texts):
        for line in text.splitlines():
            parts = line.split("\t", 2)
            if len(parts) != 3:
                continue
            m = _RESUME_ARG_RE.search(parts[2])
            if m:
                out[m.group(1).lower()] = {"tmux": name, "attached": int(parts[1] or 0), "dead": parts[0] == "1"}
    return out


def tmux_exists(name: str, run: Runner = _run) -> bool:
    if not TMUX_NAME_RE.match(name or ""):
        return False
    try:
        run(["tmux", "-L", name, "has-session"])
        return True
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return False


def live_sessions(run: Runner = _run, socket_dir: Path | None = None,
                  panes: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    """panes: what tmux_panes gave, when the caller has already read it."""
    checked_at = time.time()
    try:
        agents = json.loads(run(["claude", "agents", "--json"]) or "[]")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "error": str(exc)[:300], "checked_at": checked_at, "sessions": []}
    failed: dict[str, str] = {}
    panes = tmux_panes(run, socket_dir, failed) if panes is None else panes
    sessions = []
    for a in agents if isinstance(agents, list) else []:
        if not isinstance(a, dict) or not a.get("sessionId"):
            continue
        kind = a.get("kind")
        pid = a.get("pid")
        pane = panes.get(pid) if isinstance(pid, int) else None
        if kind == "interactive" and pane:
            open_ = {"tmux": pane["tmux"], "attached": pane["attached"]}
            why_not = None
        elif kind == "interactive":
            open_ = None
            why_not = "Started outside tmux: its terminal is a window on another machine. Sessions started from now on can be opened."
            if failed:
                why_not = (f"Not found in a tmux terminal, but {len(failed)} tmux servers did not answer just now. "
                           "It may be in one of those, so look again in a moment.")
        else:
            open_ = None
            why_not = "A Claude Code background session (claude --bg). The map does not open these yet."
        sessions.append({
            "session_id": a["sessionId"],
            "kind": kind,
            "name": a.get("name"),
            "status": a.get("status") or a.get("state"),
            "waiting_for": a.get("waitingFor"),
            "pid": pid,
            "cwd": a.get("cwd"),
            "started_at": a.get("startedAt"),
            "open": open_,
            "why_not": why_not,
        })
    return {"status": "ok", "error": None, "checked_at": checked_at, "sessions": sessions,
            "not_answering": failed}
