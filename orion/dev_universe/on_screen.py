"""The Claude terminals that had a window, saved so a dropped connection can bring that set back.

Each Claude session on athena lives in its own cc-* tmux server. The laptop only holds the
windows. When the internet drops, those windows die and the sessions keep running, but the
mark that a window was attached is gone. This file keeps the last non-empty set of attached
cc-* names in ~/.orion/dev-universe/on-screen.json.

An empty attached set does not overwrite the save: that is what a drop looks like. Closing
every window on purpose leaves the last set, which restore can ignore.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from orion.dev_universe import live as live_mod
from orion.dev_universe import touched as touched_mod

SAVE_NAME = "on-screen.json"
CARBON_HOST = "carbon-x1"
CARBON_USER = "juniper"
ATHENA_SSH = "athena"


def save_path(state: Path) -> Path:
    return state / SAVE_NAME


def attached_now(panes: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per cc-* server that has at least one window, name order."""
    by: dict[str, int] = {}
    for pane in panes.values():
        name = pane.get("tmux")
        n = int(pane.get("attached") or 0)
        if isinstance(name, str) and live_mod.TMUX_NAME_RE.match(name) and n > 0:
            by[name] = max(by.get(name, 0), n)
    return [{"tmux": name, "attached": by[name]} for name in sorted(by)]


def load(state: Path) -> dict[str, Any] | None:
    path = save_path(state)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("sessions"), list):
        return None
    sessions = []
    for row in data["sessions"]:
        if isinstance(row, dict) and isinstance(row.get("tmux"), str) and live_mod.TMUX_NAME_RE.match(row["tmux"]):
            attached = row.get("attached")
            sessions.append({"tmux": row["tmux"], "attached": 1 if attached is None else int(attached)})
    if not sessions:
        return None
    return {"saved_at": data.get("saved_at"), "sessions": sessions, "frozen": bool(data.get("frozen"))}


def write(state: Path, sessions: list[dict[str, Any]], *, now: float | None = None,
          frozen: bool = False) -> dict[str, Any]:
    state.mkdir(parents=True, exist_ok=True)
    os.chmod(state, 0o700)
    payload = {
        "saved_at": datetime.fromtimestamp(time.time() if now is None else now, timezone.utc).isoformat(),
        "sessions": sessions,
        "frozen": frozen,
    }
    path = save_path(state)
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh)
        fh.write("\n")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)
    return payload


def tick(state: Path, *, run: live_mod.Runner = live_mod._run, socket_dir: Path | None = None,
         now: float | None = None) -> dict[str, Any] | None:
    """Save the on-screen set when at least one window is open.

    An empty attached set freezes the last names instead of clearing them: that is
    what a drop looks like. While frozen, a partial reattach keeps the other saved
    names that still run. An intentional close, with other windows still open, drops
    the closed name.
    """
    failed: dict[str, str] = {}
    panes = live_mod.tmux_panes(run, socket_dir, failed)
    current = attached_now(panes)
    previous = load(state)
    if not current:
        if not previous:
            return None
        frozen_rows = [{"tmux": s["tmux"], "attached": 0} for s in previous["sessions"]]
        if previous.get("frozen") and [s["tmux"] for s in previous["sessions"]] == [s["tmux"] for s in frozen_rows] and \
                all(int(s.get("attached") or 0) == 0 for s in previous["sessions"]):
            return previous
        return write(state, frozen_rows, now=now, frozen=True)
    alive = {p["tmux"] for p in panes.values()} | set(failed)
    merged = {s["tmux"]: s for s in current}
    frozen = False
    if previous and previous.get("frozen"):
        prev_attached = {row["tmux"]: int(row.get("attached") or 0) for row in previous["sessions"]}
        for row in previous["sessions"]:
            name = row["tmux"]
            # Keep a saved name that has not come back since the drop. Once it has
            # been attached again, a later detach is an intentional close.
            if name not in merged and name in alive and prev_attached.get(name, 0) == 0:
                merged[name] = {"tmux": name, "attached": 0}
        still = [name for name in merged if name in alive]
        frozen = any(merged[name]["attached"] == 0 for name in still)
    sessions = [merged[name] for name in sorted(merged)]
    if previous and previous.get("frozen") == frozen and \
            [s["tmux"] for s in previous["sessions"]] == [s["tmux"] for s in sessions] and \
            [s["attached"] for s in previous["sessions"]] == [s["attached"] for s in sessions]:
        return previous
    return write(state, sessions, now=now, frozen=frozen)


def saved_names(state: Path) -> list[str]:
    data = load(state)
    return [s["tmux"] for s in data["sessions"]] if data else []


def _iso(at: float | None) -> str | None:
    if at is None:
        return None
    return datetime.fromtimestamp(at, timezone.utc).isoformat()


def restore_rows(state: Path, *, history: Path | None = None, run: live_mod.Runner = live_mod._run,
                 socket_dir: Path | None = None, sessions_dir: Path | None = None,
                 args_of=touched_mod.launch_args, now: float | None = None) -> dict[str, Any]:
    """The saved set, each with whether it still runs, its title, and when Juniper last typed."""
    now = time.time() if now is None else now
    saved = load(state)
    names = [s["tmux"] for s in saved["sessions"]] if saved else []
    failed: dict[str, str] = {}
    panes = live_mod.tmux_panes(run, socket_dir, failed)
    live = live_mod.live_sessions(run, socket_dir, panes)
    by_tmux = {p["tmux"]: (pid, p) for pid, p in panes.items()}
    by_pid = {s["pid"]: s for s in live.get("sessions") or [] if s.get("pid") is not None}
    touches: dict[str, dict[str, Any]] = {}
    ledger: dict[str, Any] = {}
    typed_ledger = "ok"
    try:
        prompts, ledger = touched_mod.read_ledger(history, now)
        known = list(dict.fromkeys([*(p[0] for p in prompts), *(s["session_id"] for s in live.get("sessions") or [])]))
        launched: dict[str, tuple[str, ...]] = {}
        ids_of: dict[int, tuple[list[str], bool]] = {}
        for pid, pane in panes.items():
            args = args_of(pid)
            ids_of[pid] = touched_mod.pane_ids(pid, pane["tmux"], args, by_pid.get(pid), known, state / "ended",
                                               sessions_dir or touched_mod.SESSIONS_DIR)
            for i in ids_of[pid][0]:
                launched[i] = launched.get(i, ()) + args
        touches = touched_mod.last_touches(prompts, launched, ledger)
    except (OSError, ValueError):
        ids_of = {}
        known = []
        typed_ledger = "UNREAD"
        ledger = {}
    rows = []
    for name in names:
        hit = by_tmux.get(name)
        pid, pane = hit if hit else (None, None)
        agent = by_pid.get(pid) if pid is not None else None
        ids = ids_of.get(pid, ([], False))[0] if pid is not None else []
        sid = max((i for i in ids if i in touches), key=lambda i: touches[i]["at"], default=ids[0] if ids else None)
        touch = touches.get(sid or "") or {}
        silent = name in failed
        alive = pane is not None or silent
        rows.append({
            "tmux": name,
            "alive": alive,
            "attached": int((pane or {}).get("attached") or 0),
            "title": (agent or {}).get("name"),
            "session_id": sid or (agent or {}).get("session_id"),
            "state": "not answering" if silent and pane is None else
                     (((agent or {}).get("status") or "running") if alive and agent else
                      ("waiting" if alive else "gone")),
            "last_typed_at": _iso(touch.get("at")),
            "last_typed_epoch": touch.get("at"),
            "last_text": touch.get("text"),
            "failed": failed.get(name),
        })
    if typed_ledger == "UNREAD":
        rows.sort(key=lambda r: r["tmux"])
    else:
        rows.sort(key=lambda r: r["last_typed_epoch"] or 0, reverse=True)
    return {
        "saved_at": saved.get("saved_at") if saved else None,
        "sessions": rows,
        "ledger": ledger,
        "typed_ledger": typed_ledger,
        "live_error": live.get("error"),
        "not_answering": failed,
    }


def render(report: dict[str, Any], *, now: float | None = None) -> str:
    now = time.time() if now is None else now
    rows = report.get("sessions") or []
    if not rows:
        return ("No on-screen set is saved. While the windows are open, the map server writes one, "
                "or run: scripts/universe on-screen save")
    saved = report.get("saved_at") or "unknown time"
    unread = report.get("typed_ledger") == "UNREAD"
    lines = [f"{len(rows)} terminals were on screen (saved {saved}). Last typed is the last prompt you submitted:"]
    if unread:
        lines.append("The prompt ledger could not be read, so last typed is unread, not never typed.")
    saved_names = {r.get("tmux") for r in rows}
    silent = {name: why for name, why in (report.get("not_answering") or {}).items() if name in saved_names}
    if silent:
        names = ", ".join(sorted(silent))
        lines.append(f"{len(silent)} tmux server{'s' if len(silent) != 1 else ''} did not answer: {names}.")
    for i, r in enumerate(rows, 1):
        if unread:
            when = "unread"
        else:
            when = touched_mod.ago(r.get("last_typed_epoch"), now) if r.get("last_typed_epoch") else "never typed"
        title = touched_mod._clip(r.get("title") or "", 40)
        said = f'  "{touched_mod._clip(r["last_text"], 50)}"' if r.get("last_text") else ""
        if r.get("state") == "not answering":
            state = "not answering"
        elif not r.get("alive"):
            state = "gone"
        else:
            state = "open" if r.get("attached") else "waiting"
        lines.append(f"  {i}) {when:>10}  {state:<13}  cc {r['tmux']}  {title}{said}".rstrip())
    lines.append("Open one: cc <name>. Open the list: scripts/universe on-screen restore. "
                 "Open every still-running one in a laptop window: scripts/universe on-screen restore --all")
    return "\n".join(lines)


def attach(name: str) -> int:
    if not live_mod.TMUX_NAME_RE.match(name):
        raise ValueError(f"not a Claude tmux name: {name}")
    return subprocess.call(["tmux", "-L", name, "attach"])


def _carbon_env_prefix() -> str:
    return (
        'uid=$(id -u); '
        'export XDG_RUNTIME_DIR=/run/user/$uid; '
        'export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus; '
        'export DISPLAY="${DISPLAY:-:0}"; '
        'export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"; '
    )


def open_laptop_windows(names: list[str], *, hostname: str | None = None,
                        run: Callable[[list[str]], int] | None = None) -> list[str]:
    """Open one carbon-x1 gnome-terminal window per still-running saved session. Returns errors."""
    host = hostname if hostname is not None else socket.gethostname()
    errors = []
    runner = run or (lambda cmd: subprocess.call(cmd))
    for name in names:
        if not live_mod.TMUX_NAME_RE.match(name):
            errors.append(f"{name}: not a Claude tmux name")
            continue
        remote = (
            _carbon_env_prefix()
            + f'gnome-terminal --window --title {json.dumps(name)} -- '
            + f'ssh -t {ATHENA_SSH} tmux -L {name} attach'
        )
        if host.split(".")[0] == CARBON_HOST:
            cmd = ["bash", "-lc", remote]
        else:
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                   f"{CARBON_USER}@{CARBON_HOST}", remote]
        rc = runner(cmd)
        if rc != 0:
            errors.append(f"{name}: could not open a laptop window (exit {rc})")
    return errors
