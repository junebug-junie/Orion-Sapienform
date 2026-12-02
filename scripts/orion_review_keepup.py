#!/usr/bin/env python3
"""Answer Orion's PR reviews with nobody watching.

Cron runs this every 5 minutes (scripts/install_orion_review_keepup_cron.sh). Each run:

1. Lists Hub's session threads touched in the last LOOKBACK_H hours.
2. Keeps each thread of an open PR whose newest Orion turn asks questions, has no session turn after
   it, and is at least GRACE_S old (the session's own waiter, wait_for_orion_answer.py, goes first).
3. Skips a thread a live waiter still follows (its lock is held), a thread whose owning session is
   running, busy, and wrote its transcript in the last BUSY_STALE_S (a session busy and silent for
   longer is stuck on a permission prompt, so it does not count), a thread a keep-up run already works, and an Orion turn that already had
   MAX_ATTEMPTS runs.
4. Starts `claude -p` in the PR's worktree, cut at RUN_TIMEOUT_S, the prompt on stdin. It forks the
   owning session's transcript when one exists (the run starts with that session's memory of the PR);
   when that resume fails within RESUME_FAIL_S, it starts fresh. A worktree with uncommitted changes
   is skipped: another agent may be mid-edit there. One run per PR at a time (lock keyed by PR). Permission mode auto. Juniper, 2026-12-02: "Claude can do whatever to the PR. i still
   have final approval of the merge." The prompt forbids merge and deploy.

At most MAX_PARALLEL runs at once. Logs: ~/.orion/review_keepup/ (keepup.log, one file per run).
Kill switch: ORION_REVIEW_KEEPUP=0. --dry-run prints what it would start and starts nothing.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orion_session_thread_lib as lib  # noqa: E402

STATE_DIR = Path(os.environ.get("ORION_REVIEW_KEEPUP_DIR", "~/.orion/review_keepup")).expanduser()
WAITER_LOCK_DIR = Path(os.environ.get("ORION_ANSWER_WAIT_LOCK_DIR", "~/.orion/session_threads_waiting")).expanduser()
SESSIONS_DIR = Path(os.environ.get("CLAUDE_SESSIONS_DIR", "~/.claude/sessions")).expanduser()
PROJECTS_DIR = Path(os.environ.get("CLAUDE_PROJECTS_DIR", "~/.claude/projects")).expanduser()
GRACE_S = float(os.environ.get("ORION_REVIEW_KEEPUP_GRACE_S") or 600)
LOOKBACK_H = float(os.environ.get("ORION_REVIEW_KEEPUP_LOOKBACK_H") or 168)
MAX_PARALLEL = int(os.environ.get("ORION_REVIEW_KEEPUP_MAX_PARALLEL") or 3)
MAX_ATTEMPTS = int(os.environ.get("ORION_REVIEW_KEEPUP_MAX_ATTEMPTS") or 2)
RETRY_AFTER_S = float(os.environ.get("ORION_REVIEW_KEEPUP_RETRY_AFTER_S") or 1800)
BUSY_STALE_S = float(os.environ.get("ORION_REVIEW_KEEPUP_BUSY_STALE_S") or 900)
RESUME_FAIL_S = float(os.environ.get("ORION_REVIEW_KEEPUP_RESUME_FAIL_S") or 120)
RUN_TIMEOUT_S = int(os.environ.get("ORION_REVIEW_KEEPUP_RUN_TIMEOUT_S") or 3600)
CLAUDE_BIN = os.environ.get("ORION_REVIEW_KEEPUP_CLAUDE") or "claude"
PERMISSION_MODE = os.environ.get("ORION_REVIEW_KEEPUP_PERMISSION_MODE") or "auto"
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def enabled() -> bool:
    return os.environ.get("ORION_REVIEW_KEEPUP", "1").strip().lower() not in ("0", "false", "off", "no")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _when(text: object) -> datetime | None:
    try:
        when = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def log(line: str) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        with (STATE_DIR / "keepup.log").open("a", encoding="utf-8") as fh:
            fh.write(f"{_now().isoformat(timespec='seconds')} {line}\n")
    except OSError:
        pass


# --- which Orion turn waits on a session ---------------------------------------------------------


def waiting_turn(thread: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest Orion turn with questions that no session turn follows, or None."""
    if thread.get("status") == "closed" or not thread.get("pr_number"):
        return None
    ordered = sorted(turns, key=lambda t: int(t.get("seq") or 0))
    orion = [t for t in ordered if t.get("speaker") == "orion" and not (t.get("meta") or {}).get("requeued")]
    if not orion:
        return None
    last = orion[-1]
    if not lib.has_questions(last):
        return None
    seq = int(last.get("seq") or 0)
    if any(t.get("speaker") == "session" and int(t.get("seq") or 0) > seq for t in ordered):
        return None
    return last


def _held(lock_path: Path) -> bool:
    """True when another process holds an flock on `lock_path`."""
    if not lock_path.exists():
        return False
    try:
        with lock_path.open("a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(fh, fcntl.LOCK_UN)
    except OSError:
        return False
    return False


def session_state(session_id: str) -> str:
    """'busy' or 'idle' for a running Claude Code session, '' when it is not running."""
    if not session_id or not SESSIONS_DIR.is_dir():
        return ""
    for path in SESSIONS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("sessionId") != session_id:
            continue
        try:
            os.kill(int(data.get("pid") or 0), 0)
        except (OSError, ValueError):
            continue
        return "busy" if data.get("status") == "busy" else "idle"
    return ""


def _transcripts(session_id: str) -> list[Path]:
    if not session_id or SAFE_ID_RE.match(session_id) is None:
        return []
    return list(PROJECTS_DIR.glob(f"*/{session_id}.jsonl"))


def transcript_exists(session_id: str) -> bool:
    return bool(_transcripts(session_id))


def transcript_age_s(session_id: str, *, now: float) -> float | None:
    """Seconds since the session last wrote its transcript, or None when there is none."""
    mtimes = []
    for path in _transcripts(session_id):
        try:
            mtimes.append(path.stat().st_mtime)
        except OSError:
            pass
    return now - max(mtimes) if mtimes else None


def owner_working(session_id: str, *, now: float) -> bool:
    """True when the owning session runs, says busy, and wrote its transcript in the last BUSY_STALE_S.
    A session busy for longer with a still transcript waits on a permission prompt or a stuck command:
    it is not answering Orion, so a keep-up run goes ahead."""
    if session_state(session_id) != "busy":
        return False
    age = transcript_age_s(session_id, now=now)
    return age is not None and age < BUSY_STALE_S


# --- attempts --------------------------------------------------------------------------------------


def _attempts_path() -> Path:
    return STATE_DIR / "attempts.json"


def load_attempts() -> dict[str, list[float]]:
    try:
        data = json.loads(_attempts_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def record_attempt(turn_id: str) -> None:
    data = load_attempts()
    data.setdefault(turn_id, []).append(time.time())
    if len(data) > 2000:   # oldest first out
        data = dict(sorted(data.items(), key=lambda kv: max(kv[1]))[-2000:])
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _attempts_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(_attempts_path())


def attempt_allowed(turn_id: str, attempts: dict[str, list[float]], *, now: float) -> bool:
    past = attempts.get(turn_id) or []
    return len(past) < MAX_ATTEMPTS and (not past or now - max(past) >= RETRY_AFTER_S)


# --- where the run works ----------------------------------------------------------------------------


def _git(args: list[str], *, cwd: Path | str, timeout: float = 60) -> subprocess.CompletedProcess:
    """git, never raising: a hang or a missing git reads as a failed command (returncode 124)."""
    try:
        return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
                              check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(["git", *args], 124, stdout="", stderr=f"{type(exc).__name__}: {exc}")


def worktree_dirty(path: str) -> bool:
    """Tracked files changed (or git cannot tell): another agent may be mid-edit, so no run here."""
    proc = _git(["status", "--porcelain", "--untracked-files=no"], cwd=path, timeout=30)
    return proc.returncode != 0 or bool(proc.stdout.strip())


def _branch_of(path: str) -> str:
    proc = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=path, timeout=10)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def ensure_worktree(thread: dict[str, Any], *, create: bool = True) -> str:
    """A checkout of the PR's branch: the thread's worktree, any worktree on the branch, or a new one."""
    branch = str(thread.get("branch") or "")
    if not branch or branch.startswith("-") or _git(["check-ref-format", "--branch", branch],
                                                      cwd=lib.REPO_ROOT, timeout=10).returncode != 0:
        return ""
    for candidate in (str(thread.get("worktree") or ""), lib.worktree_for_branch(branch)):
        if candidate and Path(candidate).is_dir() and _branch_of(candidate) == branch:
            return candidate
    if not create:
        return "(new worktree)"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", branch)[:80]   # keep the type: feat/x and fix/x differ
    path = lib.REPO_ROOT.parent / f"{lib.REPO_ROOT.name}-keepup-{slug}"
    if _git(["fetch", "origin", branch], cwd=lib.REPO_ROOT).returncode != 0:
        log(f"worktree_fetch_failed branch={branch}")
        return ""
    has_local = _git(["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=lib.REPO_ROOT).returncode == 0
    args = ["worktree", "add", str(path), branch] if has_local else \
        ["worktree", "add", "--track", "-b", branch, str(path), f"origin/{branch}"]
    proc = _git(args, cwd=lib.REPO_ROOT, timeout=120)
    if proc.returncode != 0:
        log(f"worktree_add_failed branch={branch} err={proc.stderr.strip()[:200]!r}")
        return ""
    # A local branch behind origin would push non-fast-forward; one that split from origin is left alone.
    ff = _git(["merge", "--ff-only", f"origin/{branch}"], cwd=path, timeout=60)
    if ff.returncode != 0:
        log(f"worktree_not_ff branch={branch} err={ff.stderr.strip()[:200]!r}")
        return ""
    try:
        subprocess.run([sys.executable, "scripts/graphify_storage.py", "init"], cwd=str(path),
                       capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        log(f"graphify_init_failed path={path}")
    return str(path)


# --- the run ----------------------------------------------------------------------------------------


def build_prompt(thread: dict[str, Any], turn: dict[str, Any]) -> str:
    row = {**turn, "thread_id": thread.get("thread_id"), "title": thread.get("title"), "pr_number": thread.get("pr_number")}
    number = thread.get("pr_number")
    return "\n\n".join([
        f"Nobody is watching this run. Juniper set up scripts/orion_review_keepup.py so Orion's PR reviews get "
        f"answered within minutes, without her prompting a session. Orion answered PR #{number} "
        f"(branch {thread.get('branch')}) and no session has replied. You own this PR now. Juniper's rule: "
        f"you may do anything to this PR; she alone merges.",
        lib.pending_text([row], woke=True),
        "Also, in this run:\n"
        "- Merge origin/main into the branch and resolve any conflicts. Never force-push, never rewrite history.\n"
        f"- Check CI (gh pr checks {number}). Fix real failures and push.\n"
        "- Never merge the PR. Never deploy (no scripts/safe_docker_build.sh up, no live writes). "
        "Never touch the primary checkout at " + str(lib.REPO_ROOT) + ".\n"
        "- Work only in this worktree. Follow CLAUDE.md.\n"
        f"- End with one line: KEEPUP_DONE pr={number} replied=<yes|no> ready=<yes|no> and one line on what is left.",
    ])


def command(owner: str, *, resume: bool) -> list[str]:
    """The claude command line; the prompt goes on stdin (an argument can be too long for exec)."""
    cmd = [CLAUDE_BIN, "-p", "--permission-mode", PERMISSION_MODE, "--output-format", "text"]
    if resume and transcript_exists(owner):
        cmd += ["--resume", owner, "--fork-session"]
    return cmd


def run_lock(pr_number: object) -> Path:
    return STATE_DIR / f"pr-{int(pr_number)}.lock"


def run_job(job_path: Path) -> int:
    """The run itself (under flock, detached from the sweep): resume the owner's transcript as a fork; a
    resume that fails within RESUME_FAIL_S (no transcript found, say) falls back to a fresh session."""
    job = json.loads(job_path.read_text(encoding="utf-8"))
    prompt, owner = job["prompt"], job.get("owner") or ""
    tries = [True, False] if transcript_exists(owner) else [False]
    code = 1
    for resume in tries:
        cmd = command(owner, resume=resume)
        print(f"# {_now().isoformat()} {shlex.join(cmd)} <prompt on stdin>", flush=True)
        start = time.monotonic()
        try:
            code = subprocess.run(cmd, input=prompt, text=True, timeout=RUN_TIMEOUT_S, check=False).returncode
        except subprocess.TimeoutExpired:
            print(f"# cut at {RUN_TIMEOUT_S}s", flush=True)
            return 124
        if code == 0 or not resume or time.monotonic() - start > RESUME_FAIL_S:
            break
        print(f"# resume failed in {time.monotonic() - start:.0f}s (exit {code}); starting fresh", flush=True)
    log(f"run_ended pr={job.get('pr')} thread={job.get('thread')} exit={code}")
    return code


def launch(thread: dict[str, Any], turn: dict[str, Any], worktree: str) -> int:
    """Start the run detached, holding the thread's keep-up lock for its whole life. Returns the pid."""
    thread_id = str(thread["thread_id"])
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{_now().strftime('%Y%m%dT%H%M%S')}-pr{thread.get('pr_number')}-{thread_id}"
    out = STATE_DIR / f"{stem}.log"
    job = STATE_DIR / f"{stem}.job.json"
    job.write_text(json.dumps({"prompt": build_prompt(thread, turn), "owner": str(thread.get("session_id") or ""),
                               "pr": thread.get("pr_number"), "thread": thread_id}), encoding="utf-8")
    # flock -o: the lock is not handed to claude's own children, so a straggler never holds it.
    argv = ["flock", "-n", "-o", str(run_lock(thread["pr_number"])),
            "timeout", "--kill-after=60", str(RUN_TIMEOUT_S * 2 + 120),
            sys.executable, str(Path(__file__).resolve()), "--run-job", str(job)]
    env = {**os.environ, "ORION_REVIEW_KEEPUP_RUN": "1", "ORION_SESSION_NAME": f"keepup-pr{thread.get('pr_number')}"}
    with out.open("w", encoding="utf-8") as fh:
        fh.write(f"# {_now().isoformat()} cwd={worktree}\n# {shlex.join(argv)}\n")
        fh.flush()
        proc = subprocess.Popen(argv, cwd=worktree, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, start_new_session=True)
    record_attempt(str(turn["turn_id"]))
    log(f"started pr={thread.get('pr_number')} thread={thread_id} turn={turn.get('turn_id')} pid={proc.pid} "
        f"log={out}")
    return proc.pid


# --- one sweep ---------------------------------------------------------------------------------------


def _closed_path() -> Path:
    return STATE_DIR / "closed_prs.json"


def _closed_prs() -> set[int]:
    try:
        return {int(n) for n in json.loads(_closed_path().read_text(encoding="utf-8"))}
    except (OSError, ValueError, TypeError):
        return set()


def pr_is_open(number: int) -> bool:
    """True when GitHub says OPEN. A PR seen merged or closed is remembered: it never reopens here."""
    if number in _closed_prs():
        return False
    try:
        proc = subprocess.run(["gh", "pr", "view", str(number), "--json", "state", "--jq", ".state"],
                              cwd=str(lib.REPO_ROOT), capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    state = proc.stdout.strip() if proc.returncode == 0 else ""
    if state in ("MERGED", "CLOSED"):
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            _closed_path().write_text(json.dumps(sorted(_closed_prs() | {number})[-5000:]), encoding="utf-8")
        except OSError:
            pass
    return state == "OPEN"


def decide(thread: dict[str, Any], turn: dict[str, Any] | None, *, now: datetime,
           attempts: dict[str, list[float]]) -> str:
    """'' to start a run, else the reason to skip. Pure apart from lock files and the sessions dir."""
    if turn is None:
        return "nothing_waiting"
    age = (now - (_when(turn.get("created_at")) or now)).total_seconds()
    if age < GRACE_S:
        return "in_grace"
    thread_id = str(thread.get("thread_id"))
    if _held(run_lock(thread.get("pr_number") or 0)):
        return "run_in_flight"
    if _held(WAITER_LOCK_DIR / f"{thread_id}.lock"):
        return "live_waiter"
    if owner_working(str(thread.get("session_id") or ""), now=now.timestamp()):
        return "owner_working"
    if not attempt_allowed(str(turn.get("turn_id")), attempts, now=now.timestamp()):
        return "attempts_spent"
    return ""


def running_runs() -> int:
    """Keep-up runs alive now: thread locks held by a run. The sweep's own lock is not a run."""
    if not STATE_DIR.is_dir():
        return 0
    return sum(1 for p in STATE_DIR.glob("*.lock") if p.name != "sweep.lock" and _held(p))


def sweep(*, dry_run: bool = False) -> list[dict[str, Any]]:
    now = _now()
    resp = lib.request("GET", f"/api/session-threads?hours={LOOKBACK_H}&limit=300", timeout=10.0)
    threads = list(resp.get("threads") or [])
    attempts = load_attempts()
    slots = MAX_PARALLEL - running_runs()
    report: list[dict[str, Any]] = []
    seen_prs: set[int] = set()
    for thread in threads:
        if thread.get("status") == "closed" or not thread.get("pr_number"):
            continue
        try:
            full, turns = lib.thread_view(str(thread["thread_id"]))
        except Exception as exc:  # noqa: BLE001 -- one thread's error never stops the sweep
            log(f"thread_view_failed thread={thread.get('thread_id')} err={type(exc).__name__}")
            continue
        thread = {**thread, **full}
        turn = waiting_turn(thread, turns)
        why = decide(thread, turn, now=now, attempts=attempts)
        if why == "nothing_waiting":
            continue
        if not why and not pr_is_open(int(thread["pr_number"])):
            why = "pr_not_open"
        if not why and int(thread["pr_number"]) in seen_prs:
            why = "pr_already_taken"
        if not why and slots <= 0:
            why = "no_free_slot"
        row = {"pr": thread.get("pr_number"), "thread": thread.get("thread_id"),
               "turn": (turn or {}).get("turn_id"), "skip": why}
        if not why:
            seen_prs.add(int(thread["pr_number"]))
            try:
                worktree = ensure_worktree(thread, create=not dry_run)
                if not worktree:
                    row["skip"] = "no_worktree"
                elif worktree != "(new worktree)" and worktree_dirty(worktree):
                    row["skip"] = "worktree_dirty"
                else:
                    row["worktree"] = worktree
                    row["resume"] = transcript_exists(str(thread.get("session_id") or ""))
                    if not dry_run:
                        row["pid"] = launch(thread, turn, worktree)
                    slots -= 1
            except Exception as exc:  # noqa: BLE001 -- one thread's failure never stops the sweep
                row["skip"] = f"error:{type(exc).__name__}"
        if row["skip"] not in ("in_grace",):
            log("decision " + json.dumps(row, sort_keys=True))
        report.append(row)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print what would start; start nothing")
    parser.add_argument("--run-job", help=argparse.SUPPRESS)   # internal: the detached run
    args = parser.parse_args(argv)
    if args.run_job:
        return run_job(Path(args.run_job))
    if not enabled():
        return 0
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with (STATE_DIR / "sweep.lock").open("w") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return 0   # the last sweep still runs
        try:
            report = sweep(dry_run=args.dry_run)
        except Exception as exc:  # noqa: BLE001 -- Hub down: try again next tick
            log(f"sweep_failed err={type(exc).__name__}: {exc}")
            print(f"sweep failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    for row in report:
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
