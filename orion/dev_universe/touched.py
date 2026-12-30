"""When Juniper last typed into each open Claude terminal, and which ones she has left behind.

The ledger is Claude Code's own ``~/.claude/history.jsonl``: one line per submitted prompt, with
the time and the session id. Nothing here writes a second one. Lines the control plane typed
(budget.MACHINE_PREFIXES) are skipped, so a handoff's first prompt does not count as her. So
is a prompt given on the command line (``claude "..."``): other sessions start sessions that way.

A terminal is a live cc-* tmux pane, also when Claude in it has ended and only the brief is
left. "Never" means she has not typed there: most are handoff successors, and one that says
busy is working right now.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from orion.dev_universe import live as live_mod
from orion.dev_universe.control.budget import machine_typed

HISTORY = Path.home() / ".claude" / "history.jsonl"
DEFAULT_DAYS = 5.0
DAY = 86400.0


def launch_args(pid: int) -> frozenset[str]:
    """The words a running process was started with; empty when it is gone."""
    try:
        return frozenset(Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\0"))
    except OSError:
        return frozenset()


def last_touches(path: Path | None = None,
                 launched: dict[str, frozenset[str]] | None = None) -> dict[str, dict[str, Any]]:
    """session id -> {at, text} of the last prompt a person submitted there. launched holds each
    running session's own command line, whose prompt nobody typed. A missing or unreadable
    ledger raises OSError: an empty answer would call every terminal an orphan."""
    out: dict[str, dict[str, Any]] = {}
    with open(path or HISTORY, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                row = json.loads(line)
                sid, at, text = row["sessionId"], float(row["timestamp"]) / 1000, row["display"]
            except (ValueError, KeyError, TypeError):
                continue  # a line being written right now, or not a prompt
            if not isinstance(sid, str) or not isinstance(text, str) or not text.strip() or machine_typed(text):
                continue
            if text in (launched or {}).get(sid, ()):
                continue
            if sid not in out or at >= out[sid]["at"]:
                out[sid] = {"at": at, "text": " ".join(text.split())}
    return out


def _saved(ended_dir: Path, name: str) -> tuple[str | None, bool]:
    """(session id, Claude has ended) from the files scripts/claude_tmux_hook.sh keeps."""
    for suffix, ended in ((".txt", True), (".live", False)):
        try:
            text = (ended_dir / f"{name}{suffix}").read_text()
        except OSError:
            continue
        return next((ln[8:] for ln in text.splitlines() if ln.startswith("session=")), None), ended
    return None, False


def terminals(touches: dict[str, dict[str, Any]], live: dict[str, Any], panes: dict[int, dict[str, Any]],
              ended_dir: Path) -> list[dict[str, Any]]:
    by_pid = {s["pid"]: s for s in live.get("sessions") or [] if s.get("pid") is not None}
    rows = []
    for pid, pane in panes.items():
        s = by_pid.get(pid)
        if s:
            sid, state = s["session_id"], s.get("status") or "running"
        else:
            sid, ended = _saved(ended_dir, pane["tmux"])
            state = "ended" if ended else "unknown"
        t = touches.get(sid or "") or {}
        started = (s or {}).get("started_at")
        rows.append({"tmux": pane["tmux"], "session_id": sid, "state": state, "attached": pane["attached"],
                     "title": (s or {}).get("name"), "cwd": (s or {}).get("cwd"),
                     "started_at": started / 1000 if isinstance(started, (int, float)) else None,
                     "touched_at": t.get("at"), "last_text": t.get("text")})
    return rows


def split(rows: list[dict[str, Any]], days: float, now: float) -> dict[str, list[dict[str, Any]]]:
    """recent (newest first), old (longest untouched first), never (oldest start first)."""
    cut = now - days * DAY
    typed = [r for r in rows if r["touched_at"] is not None]
    return {"recent": sorted((r for r in typed if r["touched_at"] >= cut), key=lambda r: -r["touched_at"]),
            "old": sorted((r for r in typed if r["touched_at"] < cut), key=lambda r: r["touched_at"]),
            "never": sorted((r for r in rows if r["touched_at"] is None),
                            key=lambda r: (r["started_at"] is None, r["started_at"] or 0, r["tmux"]))}


def ago(at: float | None, now: float) -> str:
    if at is None:
        return "?"
    s = max(0.0, now - at)
    return f"{int(s // 60)}m" if s < 3600 else f"{int(s // 3600)}h" if s < DAY else f"{s / DAY:.1f}d"


def _clip(text: str, n: int) -> str:
    text = "".join(c for c in text if c.isprintable())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _line(r: dict[str, Any], now: float) -> str:
    when = ago(r["touched_at"], now) if r["touched_at"] is not None else f"started {ago(r['started_at'], now)}"
    said = f'  "{_clip(r["last_text"], 50)}"' if r["last_text"] else ""
    return f"  {when:>7}  {r['state']:<7}  cc {r['tmux']}  {_clip(r['title'] or '', 40)}{said}".rstrip()


def render(groups: dict[str, list[dict[str, Any]]], days: float, now: float, *, orphans: bool = False,
           live_error: str | None = None) -> str:
    n, d = {k: len(v) for k, v in groups.items()}, f"{days:g}"
    out = []
    if live_error:
        out.append(f"Claude's list of running sessions could not be read ({live_error}), so states are missing.")
    if not orphans:
        out.append(f"{n['recent']} open terminals you typed in during the last {d} days, newest first:")
        out += [_line(r, now) for r in groups["recent"]]
        out.append(f"Also open: {n['old']} you last typed in longer ago, {n['never']} you never typed in. "
                   f"To list those: scripts/universe touched --orphans --days {d}")
    else:
        out.append(f"{n['old']} open terminals you last typed in more than {d} days ago, longest first:")
        out += [_line(r, now) for r in groups["old"]]
        out.append(f"{n['never']} open terminals you never typed in, oldest first. Most were started by a handoff. "
                   "One that says busy is working now:")
        out += [_line(r, now) for r in groups["never"]]
    return "\n".join(out)


def report(state: Path, days: float = DEFAULT_DAYS, *, orphans: bool = False, as_json: bool = False,
           history: Path | None = None, run=live_mod._run, socket_dir: Path | None = None,
           args_of=launch_args, now: float | None = None) -> str:
    live = live_mod.live_sessions(run, socket_dir)
    launched = {s["session_id"]: args_of(s["pid"]) for s in live["sessions"] if isinstance(s.get("pid"), int)}
    touches = last_touches(history, launched)
    rows = terminals(touches, live, live_mod.tmux_panes(run, socket_dir), state / "ended")
    now = time.time() if now is None else now
    groups = split(rows, days, now)
    if as_json:
        return json.dumps({"days": days, "live_error": live.get("error"), **groups}, indent=2)
    return render(groups, days, now, orphans=orphans, live_error=live.get("error"))
