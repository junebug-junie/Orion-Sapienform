"""Which old Claude terminals are safe to close, and closing exactly the ones Juniper said yes to.

Listing closes nothing. It saves the safe ones as a plan and prints the plan's code. Closing needs
that code: it takes only terminals in that plan, and judges each one again first, because the plan
can be hours old. So her yes covers the names she saw, and never a terminal that turned up later.

A terminal is safe only when every check could be made and none found a reason to keep it. What
could not be read keeps it open, with that as the reason.

Activity is the newest dated line of every transcript tied to the terminal, its subagents' too, not
her typing: a handoff successor works for days with no prompt from her. This also covers a /clear
nobody tracked: one inside the window leaves a newer transcript, or none, and both keep the
terminal open.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from orion.dev_universe import live as live_mod
from orion.dev_universe import session_brief as brief_mod
from orion.dev_universe import touched as touched_mod

PROJECTS = Path.home() / ".claude" / "projects"
REPO = Path(__file__).resolve().parents[2]
PLAN = "close-plan.json"
LOG = "close-old.jsonl"
PR_LIMIT = 1000
_AT = re.compile(rb'"timestamp":"([^"]+)"')
_PULL = re.compile(rb"/pull/(\d+)")
_PATH = re.compile(rb"/[A-Za-z0-9_][A-Za-z0-9_./-]*")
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


def open_prs(run: live_mod.Runner = live_mod._run) -> set[int]:
    """Every open pull request. No answer, an empty one or a cut-off one raises: read as "none
    open", it would call a terminal with an open pull request safe."""
    out = run(["gh", "pr", "list", "--repo", "junebug-junie/Orion-Sapienform", "--state", "open",
               "--limit", str(PR_LIMIT), "--json", "number"])
    try:
        got = {int(r["number"]) for r in json.loads(out)}
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("GitHub's list of open pull requests could not be read") from None
    if not got:
        raise RuntimeError("GitHub named no open pull request. That is more likely a failed answer than the truth")
    if len(got) >= PR_LIMIT:
        raise RuntimeError(f"GitHub's list of open pull requests is cut off at {PR_LIMIT}")
    return got


def worktrees() -> list[str]:
    """Every checkout of this repo, the primary one first."""
    return [ln[9:] for ln in _git(str(REPO), "worktree", "list", "--porcelain").splitlines() if ln.startswith("worktree ")]


def repo_of(folder: str) -> str | None:
    """The checkout this folder is in, or None when it is in none or is gone."""
    if not Path(folder).is_dir():
        return None
    try:
        return _git(folder, "rev-parse", "--show-toplevel").strip()
    except RuntimeError as exc:
        if "not a git repository" in str(exc):
            return None
        raise


def unsaved(folder: str) -> str | None:
    """What this worktree holds that is nowhere else, or None."""
    n = len(_git(folder, "status", "--porcelain").splitlines())
    if n:
        return f"{n} uncommitted files in {Path(folder).name}"
    ahead = int(_git(folder, "rev-list", "--count", "HEAD", "--not", "--remotes").strip() or 0)
    return f"{ahead} commits not pushed in {Path(folder).name}" if ahead else None


def transcripts(main: Path) -> list[Path]:
    """A session's own transcript and those of its subagents."""
    return [main, *sorted((main.parent / main.stem).glob("subagents/**/*.jsonl"))]


def read_transcripts(paths: list[Path]) -> dict[str, Any]:
    """{last_at, pulls, cwds, paths}: the newest dated line, the pull requests linked to, the folders
    it ran in, and every path in a line that calls a tool. A path in a command can be one it
    only looked at. That keeps a terminal open for nothing now and then, which is the safe mistake."""
    last, pulls, cwds, named = None, set(), set(), set()
    for path in paths:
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
                cwds.update(f.decode("utf-8", "replace") for f in _CWD.findall(line))
                if b'"tool_use"' in line:
                    named.update(f.decode().rstrip("./") for f in _PATH.findall(line))
    return {"last_at": last, "pulls": pulls, "cwds": cwds, "paths": named}


def _within(paths: set[str], trees: list[str]) -> set[str]:
    """The checkouts that hold any of these paths."""
    known = set(trees)
    return {next(t for t in (p, *map(str, Path(p).parents)) if t in known)
            for p in paths if any(t in known for t in (p, *map(str, Path(p).parents)))}


def judge(row: dict[str, Any], *, cut: float, found: dict[str, Path], prs: set[int], trees: list[str],
          unsaved_of: Callable[[str], str | None], repo_of: Callable[[str], str | None],
          keep: dict[str, str]) -> str | None:
    """Why this terminal stays open, or None when it is safe to close. trees: the primary checkout
    first. That one is shared, so what is unsaved there says nothing about one session."""
    if row["tmux"] in keep:
        return keep[row["tmux"]]
    if row["attached"]:
        return "a window is showing it"
    if not row["session_id"]:
        return "its session could not be told, so look inside first"
    if row["shares"]:
        return f"the same session is open in {', '.join(row['shares'])}"
    if row["touched_at"] is not None and row["touched_at"] >= cut:
        return "typed in since"
    if row["state"] not in ("idle", "ended"):
        return _STATE_WHY.get(row["state"], f"its state is {row['state']}")
    if any(i not in found for i in row["ids"]):  # one can be the session it runs now, after a /clear
        return "a transcript of it was not found"
    newest, folders, pulls = {}, set(), set()
    for i in row["ids"]:
        try:
            t = read_transcripts(transcripts(found[i]))
        except OSError as exc:
            return f"its transcript could not be read ({exc.strerror})"
        if t["last_at"] is None:
            return "its transcript has no dates"
        newest[i] = t["last_at"]
        pulls |= t["pulls"]
        folders |= _within(t["cwds"] | t["paths"], trees)
        try:  # work in a checkout of some other repo
            folders |= {r for r in map(repo_of, sorted(c for c in t["cwds"] if not _within({c}, trees))) if r}
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            return f"git could not read a folder it ran in ({str(exc)[:80]})"
    if max(newest.values()) >= cut:
        return "it was active in this time without you"
    row["last_id"] = max(newest, key=lambda i: newest[i])  # the one to resume
    mine = sorted(pulls & prs)
    if mine:
        return "it links to open " + ", ".join(f"PR #{n}" for n in mine[:4]) + (" and more" if len(mine) > 4 else "")
    for tree in sorted(folders - set(trees[:1])):
        try:
            left = unsaved_of(tree)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            return f"git could not read {Path(tree).name} ({str(exc)[:80]})"
        if left:
            return left
    return None


def _mark(row: dict[str, Any], found: dict[str, Path], sessions_dir: Path) -> list[Any]:
    """What changes when anything happens in this terminal: its transcripts, and the session and
    state in Claude's own file."""
    out: list[Any] = []
    for i in row["ids"]:
        for p in transcripts(found[i]):
            try:
                st = p.stat()
                out.append([str(p), st.st_size, st.st_mtime_ns])
            except OSError:
                out.append([str(p), None, None])
    try:
        d = json.loads((sessions_dir / f"{row['pid']}.json").read_text())
        out.append([d.get(k) for k in ("sessionId", "parkedJobId", "status")])
    except (OSError, ValueError, AttributeError):
        out.append(None)
    return out


def survey(state: Path, days: float, *, now: float, me: str | None = None, history: Path | None = None,
           run=live_mod._run, socket_dir: Path | None = None, sessions_dir: Path | None = None,
           args_of=touched_mod.launch_args, projects: Path | None = None, prs_of=open_prs, trees_of=worktrees,
           unsaved_of=unsaved, repo_of=repo_of, only: set[str] | None = None) -> dict[str, Any]:
    """{safe, kept, recent, not_answering}. only: judge just these terminals. Raises when a list
    that every judgment needs (her prompts, Claude's sessions, open PRs, worktrees) is missing."""
    got = json.loads(touched_mod.report(state, days, as_json=True, history=history, run=run, socket_dir=socket_dir,
                                        sessions_dir=sessions_dir, args_of=args_of, now=now))
    if got["live_error"]:
        raise RuntimeError(f"Claude's list of running sessions could not be read ({got['live_error']})")
    if got["ledger"]["unreadable"] > 1:
        raise RuntimeError(f"{got['ledger']['unreadable']} lines of the prompt record could not be read, "
                           "so a terminal can look untouched when it is not")
    every = [r for g in ("old", "never", "unsure", "recent") for r in got[g]]
    for r in every:  # any id in common, not only the newest one
        r["shares"] = sorted({o["tmux"] for o in every if o is not r and set(o["ids"]) & set(r["ids"])})
    rows = [r for r in every if only or r not in got["recent"]]
    rows = [r for r in rows if only is None or r["tmux"] in only]
    prs, trees = prs_of(), trees_of()
    keep = {r["tmux"]: "this command is running in it" for r in rows if me and r["session_id"] == me}
    try:
        keep[json.loads((state / "prime.json").read_text())["tmux"]] = "it is the Prime seat"
    except FileNotFoundError:
        pass  # no Prime seat
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"which terminal is the Prime seat could not be read ({exc})") from None
    found = {p.stem: p for p in (projects or PROJECTS).glob("*/*.jsonl")}
    left: dict[str, str | None] = {}

    def once(tree: str) -> str | None:  # many sessions share a worktree
        if tree not in left:
            left[tree] = unsaved_of(tree)
        return left[tree]

    def one(r: dict[str, Any]) -> str | None:
        if all(i in found for i in r["ids"]):  # before the reading, so nothing slips in between
            r["mark"] = _mark(r, found, sessions_dir or touched_mod.SESSIONS_DIR)
        return judge(r, cut=now - days * touched_mod.DAY, prs=prs, trees=trees, keep=keep, found=found,
                     unsaved_of=once, repo_of=repo_of)

    with ThreadPoolExecutor(max_workers=8) as pool:
        whys = list(pool.map(one, rows))
    stays = {r["tmux"] for r, w in zip(rows, whys) if w}  # stopping a server stops all its panes
    whys = [w or ("another pane in it stays open" if r["tmux"] in stays else None) for r, w in zip(rows, whys)]
    return {"safe": [r for r, w in zip(rows, whys) if w is None],
            "kept": [{**r, "why": w} for r, w in zip(rows, whys) if w is not None],
            "found": found, "recent": len(got["recent"]), "not_answering": got["not_answering"]}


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
    out.append(f"{len(got['safe'])} look safe to close: no typing and no activity for {d} days, and no unsaved work or open PR was found:")
    out += [touched_mod._line(r, now) for r in got["safe"]]
    out.append(f"{got['recent']} you typed in during the last {d} days are not judged. Nothing has been closed.")
    if got["safe"]:
        ids: dict[str, list[str]] = {}
        for r in got["safe"]:
            ids.setdefault(r["tmux"], []).extend(r["ids"])
        names = [{"tmux": n, "ids": i} for n, i in ids.items()]
        code = hashlib.sha256(json.dumps([names, now]).encode()).hexdigest()[:6]
        tmp = state / (PLAN + ".tmp")
        tmp.write_text(json.dumps({"code": code, "at": now, "days": days, "terminals": names,
                                   "kept": [{"tmux": r["tmux"], "why": r["why"]} for r in got["kept"]]}))
        tmp.replace(state / PLAN)
        out.append(f"To close those {len(names)}: {REPO}/scripts/universe close-old --yes {code}")
        out.append("To try a few first, add: --only <name> <name>")
    return "\n".join(out)


def _saved_lines(ended: Path, name: str, cwd: str | None) -> list[str]:
    """The folder and older ids of a running terminal, from the file its tracker keeps."""
    try:
        return [ln for ln in (ended / f"{name}.live").read_text().splitlines()
                if ln and not ln.startswith(("session=", "resume="))]
    except OSError:
        return [f"cwd={cwd}"] if cwd else []


def _home(transcript: Path) -> str | None:
    """The folder a session belongs to. claude --resume finds it only from there, and a terminal can
    have moved on since. Claude names the transcript's own folder after it."""
    try:
        with open(transcript, "rb") as fh:
            for line in fh:
                for raw in _CWD.findall(line):
                    cwd = raw.decode("utf-8", "replace")
                    if re.sub(r"[^A-Za-z0-9]", "-", cwd) == transcript.parent.name:
                        return cwd
    except OSError:
        pass
    return None


def _save_ended(ended: Path, name: str, sid: str, lines: list[str], now: float) -> bool:
    """The row claude-reopen lists. tmux's own hook writes it when Claude exits, but not when the
    whole server is stopped. status is not a number, so the shell does not report it as Claude's
    exit status. True when a row was there and named another session, or none."""
    row = ended / f"{name}.txt"
    if row.exists():  # Claude had ended before. claude-reopen lists 3 days by the file's date
        had = row.read_text().splitlines()
        old = next((ln[8:] for ln in had if ln.startswith("session=")), "")
        if old == sid:
            os.utime(row)
            return False
        # The row, the record and the brief must name one session. The older one stays as was=.
        cwd = [ln for ln in lines if ln.startswith("cwd=")] or [ln for ln in had if ln.startswith("cwd=")]
        keep = [ln for ln in had if not ln.startswith(("session=", "cwd=")) and ln != f"was={sid}"] + cwd
        tmp = ended / f"{name}.txt.tmp"
        tmp.write_text("\n".join([f"session={sid}", *keep, *([f"was={old}"] if old else [])]) + "\n")
        tmp.replace(row)
        return True
    at = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ended.mkdir(parents=True, exist_ok=True)
    tmp = ended / f"{name}.txt.tmp"
    tmp.write_text("\n".join([f"ended_at={at}", "status=closed", f"session={sid}", *lines]) + "\n")
    tmp.replace(row)
    return False


def _gone(name: str, run: live_mod.Runner) -> bool:
    """Whether tmux says there is no such server. No answer is not that."""
    for _ in range(10):  # a server can answer for a moment after it was told to stop
        try:
            run(["tmux", "-L", name, "has-session"])
        except subprocess.TimeoutExpired:
            return False
        except (OSError, RuntimeError) as exc:  # while it stops, tmux can say something else first
            if any(m in str(exc) for m in live_mod._NO_SERVER):
                return True
        time.sleep(0.1)
    return False


def _log(state: Path, rows: list[dict[str, Any]]) -> None:
    """One line per terminal, never rewritten: what a run closed and kept, and why."""
    with open(state / LOG, "a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


def _brief(state: Path, name: str, projects: Path, *, again: bool = False) -> bool:
    """Write the brief a normal exit leaves, and say whether there is one. tmux's own hook does not
    run when the whole server is stopped. One that is there already, from Claude's own exit, stays,
    unless it is about another session (again)."""
    path = state / "ended" / f"{name}.brief.txt"
    if not again and path.exists():
        return True
    try:
        path.unlink(missing_ok=True)
        return brief_mod.write_brief_file(tmux=name, ended_dir=state / "ended", snapshot_path=state / "snapshot.json",
                                          projects_root=projects) is not None
    except Exception:  # noqa: BLE001 -- the terminal is closed already, and the log says there is no brief
        return False


def _close_one(name: str, rows: list[dict[str, Any]], ids: list[str], found: dict[str, Path], state: Path,
               run: live_mod.Runner, sessions_dir: Path) -> str | None:
    """Close one terminal and return None, or say why it was left. The judging of the whole list
    was a while ago, and closing it takes time too, so this looks again first."""
    if sorted(i for r in rows for i in r["ids"]) != sorted(ids):
        return "it holds another session now"
    try:
        windows = run(["tmux", "-L", name, "list-panes", "-a", "-F", "#{session_attached}"]).split()
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return "it did not answer"
    if any(w != "0" for w in windows):
        return "a window is showing it"
    if any(_mark(r, found, sessions_dir) != r["mark"] for r in rows):
        return "something happened in it just now"
    rows[0]["saved_lines"] = _saved_lines(state / "ended", name, rows[0]["cwd"])  # before the tracker cleans up
    home = _home(found[rows[0]["last_id"]])
    if home:
        rows[0]["cwd"] = home
        rows[0]["saved_lines"] = [f"cwd={home}", *(ln for ln in rows[0]["saved_lines"] if not ln.startswith("cwd="))]
    try:
        run(["tmux", "-L", name, "kill-server"])
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        pass  # what counts is whether it is still there
    return None if _gone(name, run) else "tmux did not confirm that it stopped, so look at it"


def close(state: Path, code: str, *, now: float | None = None, me: str | None = None, run=live_mod._run,
          socket_dir: Path | None = None, sessions_dir: Path | None = None, only: list[str] | None = None,
          **kw: Any) -> tuple[str, bool]:
    """(what happened, whether every terminal asked for is closed). only: just these names from the
    plan. The plan and its code stay, so the rest can follow. An exception means nothing was
    closed: once the closing has begun, what goes wrong ends it and is in the answer."""
    now = time.time() if now is None else now
    try:
        saved = json.loads((state / PLAN).read_text())
    except (OSError, ValueError):
        raise RuntimeError("there is no list to close. Run scripts/universe close-old first") from None
    if saved.get("code") != code:
        raise RuntimeError(f"{code} is not the newest list. Run scripts/universe close-old again")
    want = {t["tmux"]: t["ids"] for t in saved["terminals"]}
    listed = len(want)
    if only:
        strange = sorted(set(only) - set(want))
        if strange:
            raise RuntimeError(f"not on that list: {', '.join(strange)}")
        want = {n: want[n] for n in want if n in only}
    got = survey(state, saved["days"], now=now, me=me, run=run, socket_dir=socket_dir, sessions_dir=sessions_dir,
                 only=set(want), **kw)
    skipped = {r["tmux"]: r["why"] for r in got["kept"]}
    skipped.update({n: "it did not answer" for n in got["not_answering"] if n in want})
    by_name: dict[str, list[dict[str, Any]]] = {}
    for r in got["safe"]:
        by_name.setdefault(r["tmux"], []).append(r)
    done: list[str] = []
    broke = None

    def note(name: str | None, what: str, why: str | None = None, **more: Any) -> dict[str, Any]:
        return {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "code": code, "tmux": name,
                "what": what, "why": why, "by": me, **more}

    # Before the first close: when this cannot be written, nothing is closed. Always one real line,
    # because opening the file alone does not notice a full disk.
    _log(state, [note(None, "start", asked=len(want), only=only)] + ([] if only else [note(k["tmux"], "kept", k["why"]) for k in saved.get("kept") or []]))
    lost, unbriefed = [], []
    for name, rows in by_name.items():
        try:
            why = _close_one(name, rows, want[name], got["found"], state, run, sessions_dir or touched_mod.SESSIONS_DIR)
            if why:
                skipped[name] = why
                continue
            done.append(name)  # first, so that it counts whatever fails after this
            lost.append(rows[0])  # until its row is saved
            other = _save_ended(state / "ended", name, rows[0]["last_id"], rows[0]["saved_lines"], now)
            lost.pop()
            brief = _brief(state, name, kw.get("projects") or PROJECTS, again=other)
            if not brief:
                unbriefed.append(name)
            _log(state, [note(name, "closed", was=rows[0]["state"], session_id=rows[0]["last_id"], cwd=rows[0]["cwd"],
                              brief=brief)])
        except (OSError, RuntimeError, ValueError) as exc:
            broke = f"{name}: {exc}"
            break
    for n in want:
        if broke and n in by_name and n not in done and n not in skipped:
            skipped[n] = "not tried, because the run stopped early"
    try:
        _log(state, [note(n, "kept", w) for n, w in sorted(skipped.items())])
    except OSError as exc:
        broke = broke or str(exc)
    gone = sorted(set(want) - set(done) - set(skipped))
    out = [f"Closed {len(done)} of {len(want)}."]
    if broke:
        out.insert(0, f"Stopped early: something could not be read or written ({broke}). What follows is what really "
                      f"happened, but {state / LOG} is not complete.")
    if only:
        out.append(f"You named {len(want)} of the {listed} on that list. The code still works for the others.")
    out += [f"  {n}" for n in done]
    if gone:
        out.append(f"{len(gone)} had already closed: " + ", ".join(gone))
    if skipped:
        out.append(f"{len(skipped)} were not closed:")
        out += [f"  {n}  {w}" for n, w in sorted(skipped.items())]
    if unbriefed:
        out.append("Closed, but no brief could be written for: " + ", ".join(unbriefed))
    for r in lost:
        out.append(f"claude-reopen will not find {r['tmux']}, because its row was not saved. To get it back: "
                   f"cd {shlex.quote(r['cwd'] or '?')} && claude --resume {r['last_id']}")
    if len(done) > len(lost):
        out.append(f"What was closed and kept, and why: {state / LOG}")
        out.append("The conversations are kept. For 3 days, claude-reopen <part of the name> gets "
                   + ("any of the others" if lost else "one") + " back. After that, "
                   f"the id and folder are in {state / 'ended'}.")
    return "\n".join(out), not skipped and not broke
