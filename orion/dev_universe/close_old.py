"""Which old Claude terminals are safe to close, and closing exactly the ones Juniper said yes to.

Listing closes nothing. It saves the safe ones as a plan and prints the plan's code. Closing needs
that code: it takes only terminals in that plan, and judges each one again first, because the plan
can be hours old. So her yes covers the names she saw, and never a terminal that turned up later.

A terminal is safe only when every check could be made and none found a reason to keep it. What
could not be read keeps it open, with that as the reason.

Activity is the newest dated line of the session's own transcript, not her typing: a handoff
successor works for days with no prompt from her. This also covers a /clear nobody tracked: one
inside the window leaves a newer transcript, or none, and both keep the terminal open.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from orion.dev_universe import live as live_mod
from orion.dev_universe import touched as touched_mod

PROJECTS = Path.home() / ".claude" / "projects"
REPO = Path(__file__).resolve().parents[2]
PLAN = "close-plan.json"
_AT = re.compile(rb'"timestamp":"([^"]+)"')
_PULL = re.compile(rb"/pull/(\d+)")
_CWD = re.compile(rb'"cwd":"([^"]+)"')
_STATE_WHY = {"busy": "working now", "waiting": "waiting for an answer", "shell": "a command it started is still running",
              "unknown": "its state could not be read"}


def _git(folder: str, *args: str) -> str:
    """A read-only git answer. --no-optional-locks: a status must not take the index lock of a
    worktree another session is working in."""
    p = subprocess.run(["git", "--no-optional-locks", "-C", folder, *args], capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip()[:200])
    return p.stdout


def open_prs() -> set[int]:
    p = subprocess.run(["gh", "pr", "list", "--state", "open", "--limit", "1000", "--json", "number"],
                       capture_output=True, text=True, timeout=60, cwd=REPO)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip()[:200])
    return {int(r["number"]) for r in json.loads(p.stdout)}


def worktrees() -> list[str]:
    """Every linked worktree. The primary checkout comes first in git's list and is left out:
    it is shared, so what is unsaved there says nothing about one session."""
    out = [ln[9:] for ln in _git(str(REPO), "worktree", "list", "--porcelain").splitlines() if ln.startswith("worktree ")]
    return out[1:]


def unsaved(folder: str) -> str | None:
    """What this worktree holds that is nowhere else, or None."""
    n = len(_git(folder, "status", "--porcelain").splitlines())
    if n:
        return f"{n} uncommitted files in {Path(folder).name}"
    ahead = int(_git(folder, "rev-list", "--count", "HEAD", "--not", "--remotes").strip() or 0)
    return f"{ahead} commits not pushed in {Path(folder).name}" if ahead else None


def read_transcript(path: Path) -> dict[str, Any]:
    """{last_at, pulls, folders}: the newest dated line, the pull requests it links to, and the
    folders it worked in (its own folder at each line, and files it wrote)."""
    last, pulls, folders = None, set(), set()
    with open(path, "rb") as fh:
        for line in fh:
            m = _AT.search(line)
            if m:
                try:
                    at = datetime.fromisoformat(m.group(1).decode().replace("Z", "+00:00")).timestamp()
                    last = at if last is None or at > last else last
                except ValueError:
                    pass
            pulls.update(int(n) for n in _PULL.findall(line))
            folders.update(f.decode("utf-8", "replace") for f in _CWD.findall(line))
            if b'"file_path"' in line and (b'"Edit"' in line or b'"Write"' in line):
                try:
                    parts = json.loads(line)["message"]["content"]
                    folders.update(p["input"]["file_path"] for p in parts if isinstance(p, dict)
                                   and p.get("type") == "tool_use" and p.get("name") in ("Edit", "Write"))
                except (ValueError, KeyError, TypeError):
                    pass
    return {"last_at": last, "pulls": pulls, "folders": folders}


def judge(row: dict[str, Any], *, cut: float, transcript: Path | None, prs: set[int], trees: list[str],
          unsaved_of: Callable[[str], str | None], keep: dict[str, str]) -> str | None:
    """Why this terminal stays open, or None when it is safe to close."""
    if row["tmux"] in keep:
        return keep[row["tmux"]]
    if not row["session_id"]:
        return "its session could not be told, so look inside first"
    if row["same_session"]:
        return f"the same session is open in {', '.join(row['same_session'])}"
    if row["touched_at"] is not None and row["touched_at"] >= cut:
        return "typed in since"
    if row["state"] not in ("idle", "ended"):
        return _STATE_WHY.get(row["state"], f"its state is {row['state']}")
    if transcript is None:
        return "its transcript was not found"
    try:
        t = read_transcript(transcript)
    except OSError as exc:
        return f"its transcript could not be read ({exc.strerror})"
    if t["last_at"] is None:
        return "its transcript has no dates"
    if t["last_at"] >= cut:
        return "it was active in this time without you"
    mine = sorted(t["pulls"] & prs)
    if mine:
        return "it links to open " + ", ".join(f"PR #{n}" for n in mine[:4]) + (" and more" if len(mine) > 4 else "")
    for tree in trees:
        if any(f == tree or f.startswith(tree + "/") for f in t["folders"]):
            try:
                left = unsaved_of(tree)
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                return f"git could not read {Path(tree).name} ({str(exc)[:80]})"
            if left:
                return left
    return None


def survey(state: Path, days: float, *, now: float, me: str | None = None, history: Path | None = None,
           run=live_mod._run, socket_dir: Path | None = None, sessions_dir: Path | None = None,
           args_of=touched_mod.launch_args, projects: Path | None = None, prs_of=open_prs, trees_of=worktrees,
           unsaved_of=unsaved, only: set[str] | None = None) -> dict[str, Any]:
    """{safe, kept, recent, not_answering}. only: judge just these terminals. Raises when a list
    that every judgment needs (her prompts, Claude's sessions, open PRs, worktrees) is missing."""
    got = json.loads(touched_mod.report(state, days, as_json=True, history=history, run=run, socket_dir=socket_dir,
                                        sessions_dir=sessions_dir, args_of=args_of, now=now))
    if got["live_error"]:
        raise RuntimeError(f"Claude's list of running sessions could not be read ({got['live_error']})")
    if got["ledger"]["unreadable"] > 1:
        raise RuntimeError(f"{got['ledger']['unreadable']} lines of the prompt record could not be read, "
                           "so a terminal can look untouched when it is not")
    rows = [r for g in ("old", "never", "unsure", "recent") for r in got[g] if g != "recent" or only]
    rows = [r for r in rows if only is None or r["tmux"] in only]
    prs, trees = prs_of(), trees_of()
    keep = {r["tmux"]: "this command is running in it" for r in rows if me and r["session_id"] == me}
    try:
        keep[json.loads((state / "prime.json").read_text())["tmux"]] = "it is the Prime seat"
    except (OSError, ValueError, KeyError, TypeError):
        pass  # no Prime seat
    paths = {p.stem: p for p in (projects or PROJECTS).glob("*/*.jsonl")}
    left: dict[str, str | None] = {}

    def once(tree: str) -> str | None:  # many sessions share a worktree
        if tree not in left:
            left[tree] = unsaved_of(tree)
        return left[tree]

    with ThreadPoolExecutor(max_workers=8) as pool:
        whys = list(pool.map(lambda r: judge(r, cut=now - days * touched_mod.DAY, prs=prs, trees=trees, keep=keep,
                                             transcript=paths.get(r["session_id"] or ""), unsaved_of=once), rows))
    return {"safe": [r for r, w in zip(rows, whys) if w is None],
            "kept": [{**r, "why": w} for r, w in zip(rows, whys) if w is not None],
            "recent": len(got["recent"]), "not_answering": got["not_answering"]}


def plan(state: Path, days: float, *, now: float | None = None, me: str | None = None, **kw: Any) -> str:
    now = time.time() if now is None else now
    got = survey(state, days, now=now, me=me, **kw)
    d = f"{days:g}"
    out = []
    if got["not_answering"]:
        out.append(f"{len(got['not_answering'])} terminals did not answer and stay open: "
                   + ", ".join(sorted(got["not_answering"])))
    out.append(f"{len(got['kept'])} terminals not typed in for {d} days that stay open, and why:")
    out += [f"{touched_mod._line(r, now)}\n             {r['why']}" for r in sorted(got["kept"], key=lambda r: r["why"])]
    out.append(f"{len(got['safe'])} look safe to close: no typing and no activity for {d} days, no unsaved work, no open PR:")
    out += [touched_mod._line(r, now) for r in got["safe"]]
    out.append(f"{got['recent']} you typed in during the last {d} days are not judged. Nothing has been closed.")
    if got["safe"]:
        names = [{"tmux": r["tmux"], "session_id": r["session_id"]} for r in got["safe"]]
        code = hashlib.sha256(json.dumps([names, now]).encode()).hexdigest()[:6]
        tmp = state / (PLAN + ".tmp")
        tmp.write_text(json.dumps({"code": code, "at": now, "days": days, "terminals": names}))
        tmp.replace(state / PLAN)
        out.append(f"To close those {len(names)}: {REPO}/scripts/universe close-old --yes {code}")
    return "\n".join(out)


def _saved_lines(ended: Path, name: str, cwd: str | None) -> list[str]:
    """The folder and older ids of a running terminal, from the file its tracker keeps."""
    try:
        return [ln for ln in (ended / f"{name}.live").read_text().splitlines()
                if ln and not ln.startswith(("session=", "resume="))]
    except OSError:
        return [f"cwd={cwd}"] if cwd else []


def _save_ended(ended: Path, name: str, sid: str, lines: list[str], now: float) -> None:
    """The row claude-reopen lists. tmux's own hook writes it when Claude exits, but not when the
    whole server is stopped. status is not a number, so the shell does not report it as Claude's
    exit status."""
    row = ended / f"{name}.txt"
    if row.exists():
        return
    at = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ended.mkdir(parents=True, exist_ok=True)
    tmp = ended / f"{name}.txt.tmp"
    tmp.write_text("\n".join([f"ended_at={at}", "status=closed", f"session={sid}", *lines]) + "\n")
    tmp.replace(row)


def close(state: Path, code: str, *, now: float | None = None, me: str | None = None, run=live_mod._run,
          socket_dir: Path | None = None, **kw: Any) -> tuple[str, bool]:
    """(what happened, whether every terminal in the plan is closed)."""
    now = time.time() if now is None else now
    try:
        saved = json.loads((state / PLAN).read_text())
    except (OSError, ValueError):
        raise RuntimeError("there is no list to close. Run scripts/universe close-old first") from None
    if saved.get("code") != code:
        raise RuntimeError(f"{code} is not the newest list. Run scripts/universe close-old again")
    want = {t["tmux"]: t["session_id"] for t in saved["terminals"]}
    got = survey(state, saved["days"], now=now, me=me, run=run, socket_dir=socket_dir, only=set(want), **kw)
    skipped = {r["tmux"]: r["why"] for r in got["kept"]}
    skipped.update({n: "it did not answer" for n in got["not_answering"] if n in want})
    done = []
    for r in got["safe"]:
        name = r["tmux"]
        if r["session_id"] != want[name]:
            skipped[name] = "it holds another session now"
            continue
        lines = _saved_lines(state / "ended", name, r["cwd"])  # read before the tracker cleans up
        try:
            run(["tmux", "-L", name, "kill-server"])
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            pass  # what counts is whether it is still there
        if live_mod.tmux_exists(name, run):
            skipped[name] = "tmux did not stop it"
        else:
            _save_ended(state / "ended", name, r["session_id"], lines, now)
            done.append(name)
    gone = sorted(set(want) - set(done) - set(skipped))
    out = [f"Closed {len(done)} of {len(want)}."]
    out += [f"  {n}" for n in done]
    if gone:
        out.append(f"{len(gone)} had already closed: " + ", ".join(gone))
    if skipped:
        out.append(f"{len(skipped)} stay open:")
        out += [f"  {n}  {w}" for n, w in sorted(skipped.items())]
    if done:
        out.append("The conversations are kept. For 3 days, claude-reopen <part of the name> gets one back. After that, "
                   f"the id and folder are in {state / 'ended'}.")
    return "\n".join(out), not skipped
