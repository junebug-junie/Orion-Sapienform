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
SESSIONS_DIR = Path.home() / ".claude" / "sessions"
DEFAULT_DAYS = 5.0
DAY = 86400.0
EARLIEST = 1577836800.0  # 2020-01-01, before Claude Code existed


def launch_args(pid: int) -> tuple[str, ...]:
    """The words a running process was started with; empty when it is gone."""
    try:
        return tuple(Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\0"))
    except OSError:
        return ()


def read_ledger(path: Path | None = None, now: float | None = None) -> tuple[list[tuple[str, float, str]], dict[str, Any]]:
    """([(session id, time, text)], {lines, unreadable, newest_at}). A missing ledger raises OSError, and one
    with no readable line raises ValueError: an empty answer would call every terminal an orphan.
    A time before 2020 or after tomorrow counts as unreadable, so a change of unit is not read
    as "last typed in 1970"."""
    latest = (time.time() if now is None else now) + DAY
    rows, n = [], {"lines": 0, "unreadable": 0}
    with open(path or HISTORY, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            n["lines"] += 1
            try:
                row = json.loads(line)
                sid, at, text = row["sessionId"], float(row["timestamp"]) / 1000, row["display"]
                if not isinstance(sid, str) or not isinstance(text, str) or not EARLIEST <= at <= latest:
                    raise ValueError("not a prompt line")
            except (ValueError, KeyError, TypeError):
                n["unreadable"] += 1  # a line being written right now, or a format this does not know
                continue
            rows.append((sid, at, text))
    if not rows:
        raise ValueError(f"no line of {path or HISTORY} could be read as a prompt ({n['lines']} lines). "
                         "Claude Code may have changed its format, so no terminal can be judged.")
    n["newest_at"] = max(r[1] for r in rows)
    return rows, n


def last_touches(rows: list[tuple[str, float, str]], launched: dict[str, tuple[str, ...]],
                 counts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """session id -> {at, text} of the last prompt a person submitted there. launched holds each
    running session's own command line, whose prompt nobody typed. counts gets how many were
    skipped as machine text and as a launch prompt."""
    out: dict[str, dict[str, Any]] = {}
    counts.update(machine=0, launch=0)
    for sid, at, text in rows:
        if not text.strip():
            continue
        if machine_typed(text):
            counts["machine"] += 1
        elif text in launched.get(sid, ()):
            counts["launch"] += 1
        elif sid not in out or at >= out[sid]["at"]:
            out[sid] = {"at": at, "text": " ".join(text.split())}
    return out


def _saved(ended_dir: Path, name: str) -> tuple[list[str], bool]:
    """(session ids, newest first; Claude has ended) from the files scripts/claude_tmux_hook.sh
    keeps. A was= line is an id this terminal had before a /clear."""
    for suffix, ended in ((".txt", True), (".live", False)):
        try:
            lines = (ended_dir / f"{name}{suffix}").read_text().splitlines()
        except OSError:
            continue
        ids = [ln[8:] for ln in lines if ln.startswith("session=")]
        return [i for i in ids + [ln[4:] for ln in reversed(lines) if ln.startswith("was=")] if i], ended
    return [], False


def _clear_tracked(ended_dir: Path, name: str) -> bool:
    """Whether this terminal's own tracker keeps the ids from before a /clear. A tracker runs the
    hook text it started with, so an install does not change the terminals already open."""
    for suffix in (".txt", ".live"):
        try:
            return "keeps=was" in (ended_dir / f"{name}{suffix}").read_text().splitlines()
        except OSError:
            continue
    return False


def _own_file_ids(sessions_dir: Path, pid: int) -> list[str]:
    """The ids in Claude's own file for this process. A session parked in the background goes on
    under parkedJobId (a short id), while the pane keeps the old sessionId."""
    try:
        d = json.loads((sessions_dir / f"{pid}.json").read_text())
        return [i for i in (d.get("parkedJobId"), d.get("sessionId")) if isinstance(i, str) and i]
    except (OSError, ValueError, AttributeError):
        return []


def pane_ids(pid: int, name: str, args: tuple[str, ...], agent: dict[str, Any] | None, known: list[str],
             ended_dir: Path, sessions_dir: Path) -> tuple[list[str], bool]:
    """Every session id tied to this terminal, and whether Claude in it has ended. A short id
    is widened to the full one that starts with it. When several do, no id is given: which session
    this is cannot be told, and a guess could give it another terminal's touch."""
    saved, ended = _saved(ended_dir, name)
    attached = [b for a, b in zip(args, args[1:]) if a == "attach"]
    raw = attached + ([agent["session_id"]] if agent else []) + _own_file_ids(sessions_dir, pid) + saved
    ids: list[str] = []
    for i in raw:
        full = [k for k in known if len(k) >= 36 and k.startswith(i)] if 8 <= len(i) < 36 else []
        if len(full) > 1:
            return [], ended and agent is None
        ids += full or [i]
    return list(dict.fromkeys(ids)), ended and agent is None


def terminals(touches: dict[str, dict[str, Any]], live: dict[str, Any], panes: dict[int, dict[str, Any]],
              ids_of: dict[int, tuple[list[str], bool]]) -> list[dict[str, Any]]:
    by_pid = {s["pid"]: s for s in live.get("sessions") or [] if s.get("pid") is not None}
    by_sid = {s["session_id"]: s for s in live.get("sessions") or []}
    rows = []
    for pid, pane in panes.items():
        ids, ended = ids_of[pid]
        s = by_pid.get(pid) or (None if ended else next((by_sid[i] for i in ids if i in by_sid), None))
        sid = max((i for i in ids if i in touches), key=lambda i: touches[i]["at"], default=ids[0] if ids else None)
        t = touches.get(sid or "") or {}
        started = (s or {}).get("started_at")
        rows.append({"tmux": pane["tmux"], "pid": pid, "ids": ids, "session_id": sid, "attached": pane["attached"],
                     "state": (s.get("status") or "running") if s else "ended" if ended else "unknown",
                     "title": (s or {}).get("name"), "cwd": (s or {}).get("cwd"),
                     "started_at": started / 1000 if isinstance(started, (int, float)) else None,
                     "touched_at": t.get("at"), "last_text": t.get("text")})
    for r in rows:  # the ledger names a session, so it cannot say which of two terminals she used
        r["same_session"] = [o["tmux"] for o in rows if r["session_id"] and o is not r
                             and o["session_id"] == r["session_id"]]
    return rows


def split(rows: list[dict[str, Any]], days: float, now: float) -> dict[str, list[dict[str, Any]]]:
    """recent (newest first), old (longest untouched first), never (oldest start first), and
    unsure: no touch was found, but the terminal's session is not known for certain either."""
    cut = now - days * DAY
    typed = [r for r in rows if r["touched_at"] is not None]
    rest = sorted((r for r in rows if r["touched_at"] is None),
                  key=lambda r: (r["started_at"] is None, r["started_at"] or 0, r["tmux"]))

    def lost(r: dict[str, Any]) -> bool:
        return not r["session_id"] or r["state"] == "unknown"

    return {"recent": sorted((r for r in typed if r["touched_at"] >= cut), key=lambda r: -r["touched_at"]),
            "old": sorted((r for r in typed if r["touched_at"] < cut), key=lambda r: r["touched_at"]),
            "never": [r for r in rest if not lost(r)], "unsure": [r for r in rest if lost(r)]}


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
    same = f"  (same session as {', '.join(r['same_session'])})" if r["same_session"] else ""
    return f"  {when:>7}  {r['state']:<7}  cc {r['tmux']}  {_clip(r['title'] or '', 40)}{said}{same}".rstrip()


def render(groups: dict[str, list[dict[str, Any]]], days: float, now: float, *, orphans: bool = False,
           live_error: str | None = None, failed: dict[str, str] | None = None,
           ledger: dict[str, Any] | None = None) -> str:
    n, d = {k: len(v) for k, v in groups.items()}, f"{days:g}"
    out = []
    if live_error:
        out.append(f"Claude's list of running sessions could not be read ({live_error}), so states are missing.")
    if failed:
        out.append(f"{len(failed)} terminals did not answer and are in no list or count below: "
                   + ", ".join(f"cc {k} ({_clip(v, 60)})" for k, v in sorted(failed.items())))
    ledger = ledger or {}
    if ledger.get("unreadable", 0) > 1:  # one can be a line being written right now
        out.append(f"{ledger['unreadable']} of {ledger['lines']} ledger lines could not be read, so a terminal can "
                   "look untouched when it is not. Claude Code may have changed its format.")
    if ledger:  # a ledger that stopped keeps its format, and only its age shows it
        out.append(f"Newest prompt in the ledger, from any session: {ago(ledger['newest_at'], now)} ago. If you typed "
                   "after that, the ledger has stopped and these times are wrong.")
    blind = sum(not r.get("clear_tracked") for r in groups["never"])
    if not orphans:
        out.append(f"{n['recent']} open terminals you typed in during the last {d} days, newest first:")
        out += [_line(r, now) for r in groups["recent"]]
        out.append(f"Also open: {n['old']} you last typed in longer ago, {n['never']} you never typed in"
                   + (f" ({blind} of them can be ones you used and then cleared with /clear)" if blind else "")
                   + f", {n['unsure']} that could not be matched to a session. "
                   f"To list those: scripts/universe touched --orphans --days {d}. "
                   "To see which are safe to close: scripts/universe close-old")
    else:
        out.append(f"{n['old']} open terminals you last typed in more than {d} days ago, longest first:")
        out += [_line(r, now) for r in groups["old"]]
        out.append(f"{n['never']} open terminals you never typed in, oldest first. Most were started by a handoff. "
                   "One that says busy is working now."
                   + (f" In {blind} of them a /clear is not tracked, because they were opened before that was installed: "
                      "if you typed there and then used /clear, it looks untouched until your next prompt."
                      if blind else ""))
        out += [_line(r, now) for r in groups["never"]]
        out.append(f"{n['unsure']} open terminals that could not be matched to a session. You may have typed in "
                   "these, so look before you close one:")
        out += [_line(r, now) for r in groups["unsure"]]
        if ledger:
            out.append(f"Not counted as your typing, in the whole ledger (every session and date, not only the terminals above): {ledger['machine']} prompts that start like the "
                       f"control plane's, {ledger['launch']} on the command line of a terminal open now.")
    return "\n".join(out)


def report(state: Path, days: float = DEFAULT_DAYS, *, orphans: bool = False, as_json: bool = False,
           history: Path | None = None, run=live_mod._run, socket_dir: Path | None = None,
           sessions_dir: Path | None = None, args_of=launch_args, now: float | None = None) -> str:
    failed: dict[str, str] = {}
    panes = live_mod.tmux_panes(run, socket_dir, failed)
    live = live_mod.live_sessions(run, socket_dir, panes)
    by_pid = {s["pid"]: s for s in live["sessions"] if s.get("pid") is not None}
    prompts, ledger = read_ledger(history, now)
    known = list(dict.fromkeys([*(p[0] for p in prompts), *(s["session_id"] for s in live["sessions"])]))
    ids_of, launched = {}, {}
    for pid, pane in panes.items():
        args = args_of(pid)
        ids_of[pid] = pane_ids(pid, pane["tmux"], args, by_pid.get(pid), known, state / "ended",
                               sessions_dir or SESSIONS_DIR)
        for i in ids_of[pid][0]:
            launched[i] = launched.get(i, ()) + args
    rows = terminals(last_touches(prompts, launched, ledger), live, panes, ids_of)
    for r in rows:
        r["clear_tracked"] = _clear_tracked(state / "ended", r["tmux"])
    now = time.time() if now is None else now
    groups = split(rows, days, now)
    if as_json:
        return json.dumps({"days": days, "live_error": live.get("error"), "not_answering": failed,
                           "ledger": ledger, **groups}, indent=2)
    return render(groups, days, now, orphans=orphans, live_error=live.get("error"), failed=failed,
                  ledger=ledger)
