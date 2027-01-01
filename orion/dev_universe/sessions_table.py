"""The sessions table: the latest Claude and Cursor sessions as rows, with the fastest way
back into each one. Built from the map snapshot plus live state; read-only.

Served by serve.py as /sessions.json (data) and /sessions (page). Each row says:

- what the session is (display title, source, workstream, branch, model, prompt count),
- whether it runs now: "live" (Claude Code lists it, with idle or busy), "tmux" (its pane
  runs in a cc-* tmux server, for example after a resume), or "ended",
- when Juniper last typed a prompt, and when it started,
- the PRs (with state) and issues it touched, and Claude Code's cost estimate (not a bill),
- how to get back in: Open for a live cc-* session, Resume for an ended one, and always
  the plain shell command to copy.

Nothing here sums cost_estimate_usd: a resumed or compacted session starts from its
parent's running total, so a sum counts the parent again.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from orion.dev_universe.snapshot import is_headless
from orion.dev_universe import cursor_sessions
from orion.dev_universe import on_screen
from orion.dev_universe import touched as touched_mod

SESSION_ID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
COST_NOTE = "Claude Code's own list-price estimate. Not a bill. Never add these up."
# Cursor sessions are not in Claude Code's live list. One whose transcript changed this
# recently may still be running in Cursor, so it is "unknown", not "ended".
CURSOR_ACTIVE_SECONDS = 180
# A headless run (claude -p, entrypoint sdk-cli), such as Orion's PR keep-up runs
# (scripts/orion_review_keepup.py). Its tool denies (--disallowedTools) live on its own command
# line, not in the transcript, so "claude --resume <id>" would restart it with wider tool rights.
HEADLESS_LABEL = "Headless run (claude -p), for example Orion's PR keep-up"
HEADLESS_RESUME_NOTE = ("Headless run (claude -p), for example Orion's PR keep-up. Resuming it starts a new "
                        "interactive session without the original run's --disallowedTools denies, so there is no "
                        "one-click Resume. Use Copy command if you mean it.")
# Unpaired readers (and Hub, which is always unpaired) get headless prompts cut this short:
# a scripted prompt is a long brief, not something Juniper typed.
UNPAIRED_HEADLESS_CHARS = 80
LINGER_OFF_NOTE = "Linger is off: a resumed session stops when athena's last login ends."


def resume_argv(source: str, session_id: str) -> list[str]:
    return ["cursor-agent", "--resume", session_id] if source == "cursor" else ["claude", "--resume", session_id]


def shell_command(source: str, session_id: str, folder: str | None) -> str:
    cmd = " ".join(shlex.quote(a) for a in resume_argv(source, session_id))
    return f"cd {shlex.quote(folder)} && {cmd}" if folder else cmd


def _gh_items(snapshot: dict[str, Any], kind: str, numbers: list[int]) -> list[dict[str, Any]]:
    bodies = {b["id"]: b for b in snapshot.get("bodies") or [] if b.get("kind") == kind}
    out = []
    for n in numbers or []:
        b = bodies.get(f"{kind}:{n}") or {}
        out.append({"number": n, "state": b.get("state"), "title": b.get("title"), "url": b.get("url")})
    return out


def _branch(s: dict[str, Any], snapshot: dict[str, Any]) -> str | None:
    """The branch of the worktree the session worked in. Claude's gitBranch is the branch of
    the folder it was started in, which is main for a session that worked in a worktree."""
    ws = s.get("workstream")
    if ws and ws != "main":
        wt = next((b for b in snapshot.get("bodies") or [] if b.get("id") == f"worktree:{ws}"), None)
        if wt and wt.get("branch"):
            return wt["branch"]
    return s["branch"] if s.get("branch") and s.get("branch") != "HEAD" else None


def live_state(sid: str, live_by_id: dict[str, Any], resumed: dict[str, Any], live_status: str, *,
               source: str = "claude", last_at: str | None = None, now: float | None = None) -> dict[str, Any]:
    lv = live_by_id.get(sid)
    if lv:
        return {"state": "live", "status": lv.get("status"), "kind": lv.get("kind"),
                "tmux": (lv.get("open") or {}).get("tmux"), "attached": (lv.get("open") or {}).get("attached", 0),
                "why_not_open": lv.get("why_not")}
    tm = resumed.get(sid.lower())
    if tm and not tm.get("dead"):
        return {"state": "tmux", "status": "waiting" if not tm.get("attached") else "open",
                "tmux": tm["tmux"], "attached": tm.get("attached", 0), "why_not_open": None}
    # "unknown" when Claude Code's live list could not be read: ended would be a guess.
    if live_status != "ok" and source != "cursor":
        return {"state": "unknown", "status": None, "tmux": None, "attached": 0,
                "why_not_open": "Claude Code's live list could not be read, so it may still be running."}
    if source == "cursor" and last_at:
        try:
            age = (now or time.time()) - datetime.fromisoformat(last_at.replace("Z", "+00:00")).timestamp()
        except ValueError:
            age = None
        if age is not None and age < CURSOR_ACTIVE_SECONDS:
            return {"state": "unknown", "status": None, "tmux": None, "attached": 0,
                    "why_not_open": "Its transcript changed in the last 3 minutes, so it may still be running in Cursor."}
    return {"state": "ended", "status": None, "tmux": None, "attached": 0, "why_not_open": None}


def resume_plan(row: dict[str, Any], *, folder_exists: Callable[[str], bool] = os.path.isdir) -> dict[str, Any]:
    """Can this row be resumed from the browser, and if not, why not (in plain words)."""
    folder = row.get("folder")
    why = None
    if row["live"]["state"] in ("live", "tmux"):
        why = "Already running. Use Open instead of starting a second copy."
    elif row["live"]["state"] == "unknown":
        why = (row["live"].get("why_not_open") or "Cannot tell if it is running.") + " Use Copy command if you are sure."
    elif not SESSION_ID_RE.match(row["id"]):
        why = "This session id is not a normal session id."
    elif row.get("transcript_missing"):
        why = "No transcript yet, so there is nothing to resume."
    elif not folder:
        why = "The folder this session ran in is unknown."
    elif not folder_exists(folder):
        why = f"The folder {folder} no longer exists (the worktree was probably removed)."
    elif row.get("headless"):
        why = HEADLESS_RESUME_NOTE
    elif row["source"] == "cursor" and not row.get("cli_resumable"):
        why = ("Made in the Cursor app, not cursor-agent, so cursor-agent cannot resume it here. "
               "Reopen it in the Cursor app.")
    return {"available": why is None, "why_not": why, "argv": resume_argv(row["source"], row["id"]),
            "shell": shell_command(row["source"], row["id"], folder)}


def _is_headless(s: dict[str, Any]) -> bool:
    """snapshot.is_headless, the same predicate that gives a session its "headless:" title: the
    snapshot's own flag, else the predicate on its fields (a snapshot built before the flag),
    else a title that came from a scripted prompt."""
    return (bool(s.get("headless"))
            or is_headless(s.get("entrypoint"), s.get("scripted_prompt"), s.get("title"), s.get("source") or "claude")
            or (s.get("title_source") or "").startswith("headless"))


_TYPED_CACHE: dict[tuple, tuple[tuple[float, int], tuple[dict[str, float], str]]] = {}
_CURSOR_TYPED_CACHE: dict[str, tuple[float, str | None]] = {}


def _iso_from_epoch(at: float | None) -> str | None:
    if at is None:
        return None
    return datetime.fromtimestamp(at, tz=timezone.utc).isoformat()


def claude_last_typed(history: Path | None, launched: dict[str, tuple[str, ...]] | None = None) -> tuple[dict[str, float], str]:
    """session id -> epoch seconds of the last prompt a person submitted.

    The second value is "ok" or "UNREAD". A failed read is never an empty ledger:
    that would print "never typed" on every row and silently change the sort.
    """
    if history is None:
        return {}, "UNREAD"
    try:
        info = history.stat()
        stamp = (info.st_mtime, info.st_size)
    except OSError:
        return {}, "UNREAD"
    launched = launched or {}
    cache_key = (str(history), tuple(sorted((sid, args) for sid, args in launched.items())))
    hit = _TYPED_CACHE.get(cache_key)
    if hit and hit[0] == stamp:
        return hit[1]
    try:
        rows, counts = touched_mod.read_ledger(history)
        typed = {sid: item["at"] for sid, item in touched_mod.last_touches(rows, launched, counts).items()}
    except (OSError, ValueError):
        _TYPED_CACHE.pop(cache_key, None)
        return {}, "UNREAD"
    _TYPED_CACHE[cache_key] = (stamp, (typed, "ok"))
    return typed, "ok"


def cursor_last_typed(path: str | None) -> str | None:
    """ISO time of the last Cursor prompt Juniper typed, from the transcript's own timestamp tag."""
    if not path:
        return None
    p = Path(path)
    try:
        stamp = p.stat().st_mtime
    except OSError:
        return None
    hit = _CURSOR_TYPED_CACHE.get(str(p))
    if hit and hit[0] == stamp:
        return hit[1]
    last = None
    try:
        with p.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(obj, dict) or obj.get("role") != "user":
                    continue
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                content = msg.get("content")
                if not cursor_sessions.typed_prompt(content):
                    continue
                text = cursor_sessions._text_of(content)
                m = cursor_sessions._TIMESTAMP_RE.search(text)
                parsed = cursor_sessions.parse_cursor_time(m.group(1)) if m else None
                if parsed:
                    last = parsed
    except OSError:
        last = None
    _CURSOR_TYPED_CACHE[str(p)] = (stamp, last)
    return last


def build_rows(snapshot: dict[str, Any], live: dict[str, Any], resumed: dict[str, Any], *,
               folder_exists: Callable[[str], bool] = os.path.isdir, now: float | None = None,
               history: Path | None = None, ledger_out: dict[str, str] | None = None) -> list[dict[str, Any]]:
    live_by_id = {s["session_id"]: s for s in (live or {}).get("sessions") or [] if s.get("session_id")}
    live_status = (live or {}).get("status") or "unknown"
    launched = {}
    for s in (live or {}).get("sessions") or []:
        sid, pid = s.get("session_id"), s.get("pid")
        if isinstance(sid, str) and isinstance(pid, int):
            launched[sid] = touched_mod.launch_args(pid)
    typed, ledger = claude_last_typed(history, launched)
    if ledger_out is not None:
        ledger_out["typed_ledger"] = ledger
    rows = []
    for s in snapshot.get("sessions") or []:
        source = s.get("source") or "claude"
        headless = _is_headless(s)
        if source == "cursor":
            last_typed = cursor_last_typed(s.get("transcript_path"))
        else:
            last_typed = _iso_from_epoch(typed.get(s["id"]))
        row = {
            "id": s["id"],
            "source": source,
            "title": s.get("display_title") or s.get("title") or f"session {s['id'][:8]}",
            "title_source": s.get("title_source") or ("first_prompt" if s.get("title") else "id"),
            "first_prompt": s.get("title"),
            "last_prompt": s.get("last_prompt"),
            "first_at": s.get("first_at"),
            "last_at": s.get("last_at"),
            "last_typed_at": last_typed,
            "workstream": s.get("workstream"),
            "folder": s.get("cwd"),
            "worktree_path": (s.get("worktree_roots") or {}).get(s.get("workstream") or ""),
            "branch": _branch(s, snapshot),
            "model": s.get("model"),
            # A scripted run (claude -p), such as a PR keep-up run. Nobody typed in it. Either signal
            # counts, so a row titled "headless:" can never offer one-click Resume (Orion r2, PR #4685).
            "headless": headless,
            "kind_label": HEADLESS_LABEL if headless else None,
            "prompts": s.get("human_turns"),
            "prs": _gh_items(snapshot, "pr", s.get("prs") or []),
            "issues": _gh_items(snapshot, "issue", s.get("issues_filed") or []),
            "cost_estimate_usd": s.get("cost_estimate_usd"),
            "cost_includes_parent": bool(s.get("derived_from")),
            "transcript_path": s.get("transcript_path"),
            "transcript_missing": bool(s.get("transcript_missing")),
            "cli_resumable": s.get("cli_resumable"),
            "live": live_state(s["id"], live_by_id, resumed, live_status, source=source, last_at=s.get("last_at"), now=now),
        }
        row["resume"] = resume_plan(row, folder_exists=folder_exists)
        rows.append(row)
    if ledger == "UNREAD":
        rows.sort(key=lambda r: r["last_at"] or "", reverse=True)
    else:
        # A session with no typed prompt sorts on last activity, so a running
        # headless run is not buried under every typed row.
        rows.sort(key=lambda r: (r["last_typed_at"] or r["last_at"] or "", r["last_at"] or ""), reverse=True)
    return rows


def filter_rows(rows: list[dict[str, Any]], *, q: str = "", source: str = "", live: str = "",
                limit: int = DEFAULT_LIMIT, headless: str = "",
                on_screen_names: set[str] | None = None) -> list[dict[str, Any]]:
    """q: every word must appear in the title, prompts, workstream, branch, id or PR/issue
    numbers. source: claude or cursor. live: running (live or tmux), ended, or on-screen
    (the saved set of terminals that had a window).
    headless: "" hides headless runs (the default), "show" includes them, "only" shows only them."""
    words = [w for w in (q or "").lower().split() if w]
    saved = on_screen_names or set()
    out = []
    for r in rows:
        if source and r["source"] != source:
            continue
        if headless == "only" and not r.get("headless") or headless not in ("show", "only") and r.get("headless"):
            continue
        running = r["live"]["state"] in ("live", "tmux")
        if live == "running" and not running or live == "ended" and running:
            continue
        if live == "on-screen" and (r["live"].get("tmux") not in saved):
            continue
        if words:
            hay = " ".join(str(v or "") for v in (
                r["title"], r["first_prompt"], r["last_prompt"], r["workstream"], r["branch"], r["id"], r["folder"],
                " ".join(f"#{p['number']} {p.get('title') or ''}" for p in r["prs"]),
                " ".join(f"#{i['number']} {i.get('title') or ''}" for i in r["issues"]),
            )).lower()
            if not all(w in hay for w in words):
                continue
        out.append(r)
    return out[: max(1, min(int(limit or DEFAULT_LIMIT), MAX_LIMIT))]


def sessions_payload(snapshot: dict[str, Any], live: dict[str, Any], resumed: dict[str, Any], *,
                     q: str = "", source: str = "", live_filter: str = "", limit: int = DEFAULT_LIMIT,
                     paired: bool = False, folder_exists: Callable[[str], bool] = os.path.isdir,
                     headless: str = "", linger: bool | None = None,
                     history: Path | None = None, state_dir: Path | None = None) -> dict[str, Any]:
    ledger_out: dict[str, str] = {}
    rows = build_rows(snapshot, live, resumed, folder_exists=folder_exists, history=history,
                      ledger_out=ledger_out)
    ledger = ledger_out.get("typed_ledger") or "UNREAD"
    saved_data = on_screen.load(state_dir) if state_dir is not None else None
    saved = {s["tmux"] for s in saved_data["sessions"]} if saved_data else set()
    shown = filter_rows(rows, q=q, source=source, live=live_filter, limit=limit, headless=headless,
                        on_screen_names=saved)
    for r in shown:
        if r["resume"]["available"] and linger is False:
            r["resume"]["note"] = LINGER_OFF_NOTE
        if r.get("headless") and not paired:
            n = UNPAIRED_HEADLESS_CHARS
            for k in ("first_prompt", "last_prompt", "title"):
                v = r.get(k)
                if isinstance(v, str) and len(v) > n:
                    r[k] = v[: n - 1].rstrip() + "…"
            r["prompts_clipped"] = True
    counts = {"total": len(rows), "shown": len(shown),
              "claude": sum(1 for r in rows if r["source"] == "claude"),
              "cursor": sum(1 for r in rows if r["source"] == "cursor"),
              "running": sum(1 for r in rows if r["live"]["state"] in ("live", "tmux")),
              "headless": sum(1 for r in rows if r.get("headless"))}
    return {
        "schema": "orion.dev_universe.sessions.v1",
        "snapshot_built_at": snapshot.get("built_at"),
        "window_days": snapshot.get("window_days"),
        "live_status": (live or {}).get("status"),
        "live_error": (live or {}).get("error"),
        "github_status": ((snapshot.get("sources") or {}).get("github") or {}).get("status"),
        "paired": paired,
        "headless_filter": headless if headless in ("show", "only") else "hide",
        "linger": linger,
        "cost_note": COST_NOTE,
        "counts": counts,
        "typed_ledger": ledger,
        "on_screen": sorted(saved),
        "on_screen_saved": saved_data is not None,
        "sessions": shown,
    }
