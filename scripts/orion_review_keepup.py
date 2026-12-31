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
   when that resume fails within RESUME_FAIL_S, it starts fresh. A second attempt always starts fresh, so
   a retry does not repeat a fork that already failed. The reply's first line says which start it had. A worktree with uncommitted changes
   is skipped: another agent may be mid-edit there. One run per PR at a time (lock keyed by PR). Permission mode auto. Juniper, 2026-12-02: "Claude can do whatever to the PR. i still
   have final approval of the merge." The prompt forbids merge and deploy.

At most MAX_PARALLEL runs at once. Logs: ~/.orion/review_keepup/ (keepup.log, one file per run).
A PR labelled needs-juniper is never touched. The run's command line denies merge, deploy, force-push,
docker, sudo and crontab (DENIED_TOOLS); the repo's hooks still load in -p mode. A last try that fails
posts a PR comment. While Claude's plan limit pauses keep-up, each PR whose Orion questions wait gets one
comment per limit episode (again daily if it lasts). keepup.log records each run's tried= (command lines) and
origin= (fork, fork_failed, fresh: what the output shows ran). Kill switch: ORION_REVIEW_KEEPUP=0, or Hub's
More chat tools button (GET /api/review-keepup). --dry-run prints what it would start and starts nothing.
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
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import orion_session_thread_lib as lib  # noqa: E402

STATE_DIR = Path(os.environ.get("ORION_REVIEW_KEEPUP_DIR", "~/.orion/review_keepup")).expanduser()
WAITER_LOCK_DIR = Path(os.environ.get("ORION_ANSWER_WAIT_LOCK_DIR", "~/.orion/session_threads_waiting")).expanduser()
SESSIONS_DIR = Path(os.environ.get("CLAUDE_SESSIONS_DIR", "~/.claude/sessions")).expanduser()
PROJECTS_DIR = Path(os.environ.get("CLAUDE_PROJECTS_DIR", "~/.claude/projects")).expanduser()
_BAD_ENV: list[str] = []   # env values that did not parse; main() logs them (the sweep must not die at import)


def _env_num(name: str, default: float, cast: type = float) -> Any:
    """An env number, or `default` when it is unset or does not parse (recorded in _BAD_ENV)."""
    raw = os.environ.get(name)
    if not raw:
        return cast(default)
    try:
        return cast(raw)
    except ValueError:
        _BAD_ENV.append(name)
        return cast(default)


GRACE_S = _env_num("ORION_REVIEW_KEEPUP_GRACE_S", 600)
LOOKBACK_H = _env_num("ORION_REVIEW_KEEPUP_LOOKBACK_H", 168)
MAX_PARALLEL = _env_num("ORION_REVIEW_KEEPUP_MAX_PARALLEL", 3, int)
MAX_ATTEMPTS = _env_num("ORION_REVIEW_KEEPUP_MAX_ATTEMPTS", 2, int)
RETRY_AFTER_S = _env_num("ORION_REVIEW_KEEPUP_RETRY_AFTER_S", 1800)
BUSY_STALE_S = _env_num("ORION_REVIEW_KEEPUP_BUSY_STALE_S", 900)
RESUME_FAIL_S = _env_num("ORION_REVIEW_KEEPUP_RESUME_FAIL_S", 120)
RUN_TIMEOUT_S = _env_num("ORION_REVIEW_KEEPUP_RUN_TIMEOUT_S", 3600, int)
CLAUDE_BIN = os.environ.get("ORION_REVIEW_KEEPUP_CLAUDE") or "claude"
PERMISSION_MODE = os.environ.get("ORION_REVIEW_KEEPUP_PERMISSION_MODE") or "auto"
# Hard denies on the run's command line, on top of the repo hooks a -p run still loads
# (pr_draft_gate.py refuses gh pr merge; destructive_git_guard.py) and auto mode's own classifier.
_DENIED_COMMANDS = ("gh pr merge:*", "gh api *merge*", "scripts/safe_docker_build.sh:*",
                    "./scripts/safe_docker_build.sh:*", "git push --force:*", "git push -f:*",
                    "git push --force-with-lease:*", "git reset --hard:*", "docker:*", "sudo:*", "crontab:*", "psql:*")
# Claude Code checks deny rules against the command AFTER PreToolUse hooks rewrite it. On athena the
# user-level RTK hook (~/.claude/hooks/rtk-fcc-gate.sh) turns `gh pr merge 1` into `rtk gh pr merge 1`, so
# a bare `Bash(gh pr merge:*)` never fires (live 2026-12-02: the merge help ran under that deny rule; the
# same rule refused it once user settings were left out). Each rule therefore also gets its `rtk ` form,
# and `rtk proxy` (RTK's unfiltered pass-through) is denied outright.
DENIED_TOOLS = tuple(f"Bash({c})" for c in _DENIED_COMMANDS) + tuple(
    f"Bash(rtk {c})" for c in _DENIED_COMMANDS) + ("Bash(rtk proxy:*)",)
# run_job fills this into the prompt per try: Orion reads whether the answer had the author's memory.
ORIGIN_SLOT = "<<KEEPUP_ORIGIN>>"
ORIGIN_TEXT = {True: "forked from the author's transcript", False: "fresh start, without the author's transcript"}
HOLD_LABELS = ("needs-juniper",)   # a PR waiting on Juniper's call: keep-up never touches it
# Orion fixes their own PRs in a fresh sandboxed governor turn; Claude keep-up never takes them over.
ORION_LOGIN = "orion-sapienform"
# Claude's plan limit (live 2026-12-02 13:20-15:20Z: "You've hit your 5-hour limit · resets 3:20pm (UTC)").
# Every run in that window failed in seconds, spent its attempts, and posted a gave-up comment. A limit is
# not a failed try: the run refunds its attempt and the sweep pauses until the reset.
LIMIT_RE = re.compile(r"hit your [^\n]{0,40}limit", re.IGNORECASE)
# What claude prints when --resume could not load the transcript (live 2026-12-02 22:10Z, PR #4020: "Failed to
# resume session: This session was started in Code Mode ..."). The CLI prints it on a line of its own and exits
# in about a second without running the model, so a reply that merely quotes it (PR #4327 is about it) must not
# count: only a line that starts with it, in a try that never reached KEEPUP_DONE (Orion r2 on #4327, q2).
RESUME_FAILED_RE = re.compile(r"^(?:Failed to resume session|No conversation found with session ID)",
                              re.IGNORECASE | re.MULTILINE)
def resume_failed(stdout: str, stderr: str) -> bool:
    """The CLI could not load the transcript: its failure line is in the output and stdout holds no reply.
    With --output-format text the model's reply is stdout, so a fork that resumed and then quoted the failure
    (with or without KEEPUP_DONE, or cut at the timeout) has other stdout lines (Orion r3 on #4327, q1)."""
    if not RESUME_FAILED_RE.search(stdout + "\n" + stderr):
        return False
    return not [ln for ln in stdout.splitlines() if ln.strip() and not RESUME_FAILED_RE.match(ln)]


# One plan-limit notice per PR per limit episode; a limit lasting longer (a weekly one) is said again daily.
PAUSE_NOTICE_EVERY_S = _env_num("ORION_REVIEW_KEEPUP_PAUSE_NOTICE_EVERY_S", 86400)
RESET_RE = re.compile(r"resets\s+(\d{1,2})(?::(\d{2}))?\s*([ap]m)\s*\(UTC\)", re.IGNORECASE)
LIST_TIMEOUT_S = _env_num("ORION_REVIEW_KEEPUP_LIST_TIMEOUT_S", 30)
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def enabled() -> bool:
    return os.environ.get("ORION_REVIEW_KEEPUP", "1").strip().lower() not in ("0", "false", "off", "no")


def _is_hub_404(exc: urllib.error.HTTPError) -> bool:
    try:
        return json.loads(exc.read().decode("utf-8")) == {"detail": "Not Found"}
    except Exception:  # noqa: BLE001 -- no body, or not JSON: not Hub's own 404
        return False


def _say(line: str) -> None:
    """To keepup.log and to stdout: cron keeps stdout in logs/orion-review-keepup.log of the primary checkout,
    the folder Hub mounts, so the reason is not only in this user's home (Orion's round 2 on #5975, q3)."""
    log(line)
    print(f"{_now().isoformat(timespec='seconds')} {line}")


def _last_answer_path() -> Path:
    return STATE_DIR / "hub_switch_last.json"


def _last_answer() -> tuple[str, str]:
    """(state, seen): the last on or off Hub gave this script, and when Hub last gave it. The state is file_on,
    file_off, file_missing (Hub never answered) or file_broken (no answer can be read from it)."""
    try:
        value = json.loads(_last_answer_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "file_missing", ""
    except (OSError, ValueError):
        return "file_broken", ""
    if not isinstance(value, dict) or not isinstance(value.get("enabled"), bool):
        return "file_broken", ""
    return ("file_on" if value["enabled"] else "file_off"), str(value.get("seen") or "")


def _remember_answer(value: bool) -> None:
    """Written at every answer, so ``seen`` is Hub's last answer and a broken file is repaired."""
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _last_answer_path().with_suffix(f".{os.getpid()}.tmp")   # two ticks can write at once
        tmp.write_text(json.dumps({"enabled": value, "seen": _now().isoformat(timespec="seconds")}), encoding="utf-8")
        tmp.replace(_last_answer_path())
    except OSError as exc:
        _say(f"hub_switch_not_remembered err={type(exc).__name__}")


def hub_switch_allows() -> bool:
    """Hub's More chat tools switch. Unreadable means off. A Hub without the route (its own 404, FastAPI's body)
    keeps the last answer Hub gave, however old: a rollback must not undo Juniper's off. The log line names the
    file's state and when Hub last answered. No file means on: that Hub was built before the switch. A broken file
    means off. Any other 404 is something in front of Hub, so it is unreadable."""
    try:
        resp = lib.request("GET", "/api/review-keepup", timeout=LIST_TIMEOUT_S)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and _is_hub_404(exc):
            state, seen = _last_answer()
            allowed = state in ("file_on", "file_missing")
            _say(f"hub_switch_route_absent means={'on' if allowed else 'off'} state={state}"
                 f" hub_last_answered={seen or 'unknown'} file={_last_answer_path()}")
            return allowed
        _say(f"hub_switch_unreadable err=HTTPError:{exc.code}")
        return False
    except Exception as exc:  # noqa: BLE001 -- Hub down: start nothing this tick
        _say(f"hub_switch_unreadable err={type(exc).__name__}")
        return False
    value = resp.get("enabled") if isinstance(resp, dict) else None
    if not isinstance(value, bool):
        _say("hub_switch_unreadable err=bad_body")
        return False
    _remember_answer(value)
    if not value:
        _say("hub_switch_off")
    return value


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
        f"(branch {thread.get('branch')}) and no session has replied. You stand in for the session that "
        f"wrote it (session {thread.get('session_id') or 'unknown'}). Juniper's rule: you may do anything to "
        f"this PR; she alone merges.",
        lib.pending_text([row], woke=True),
        "Also, in this run:\n"
        "- Merge origin/main into the branch and resolve any conflicts. Never force-push, never rewrite history.\n"
        f"- Check CI (gh pr checks {number}). Fix real failures and push.\n"
        "- Never merge the PR. Never deploy (no scripts/safe_docker_build.sh up, no live writes). "
        "Never touch the primary checkout at " + str(lib.REPO_ROOT) + ".\n"
        "- Work only in this worktree. Follow CLAUDE.md.\n"
        "- Live Postgres evidence: python3 scripts/orion_sql_read.py \"<one SELECT>\". It reads as orion_readonly, "
        "Orion's own read role, so Orion can rerun every number you give. docker and psql are denied in this run "
        "because they connect as the superuser. A table that answers 'permission denied' is cannot-check: say so, "
        "and name the grant that would open it. Put the command in your evidence so the next session can rerun it.\n"
        "- Start your reply to Orion with this line: 'Keep-up run (unattended, standing in for the PR's "
        f"author session; {ORIGIN_SLOT}).' Orion and Juniper must be able to tell a stand-in's words from the "
        "author's, and a run that holds the author's memory from one that started cold.\n"
        "- Answer every numbered question by number. Mark the PR ready only when every question has a real "
        "answer. If any answer waits on Juniper, or the design itself is undecided, change no code, say which "
        "questions wait on her, file a needs-juniper ticket, and leave the PR in draft.\n"
        f"- End with one line: KEEPUP_DONE pr={number} replied=<yes|no> ready=<yes|no> and one line on what is left.",
    ])


def command(owner: str, *, resume: bool) -> list[str]:
    """The claude command line; the prompt goes on stdin (an argument can be too long for exec)."""
    # Code Mode on: sessions here run in it, and -p refuses to resume a Code Mode session without it
    # (live 2026-12-02: "This session was started in Code Mode (experimental), which is off in this run").
    cmd = [CLAUDE_BIN, "-p", "--permission-mode", PERMISSION_MODE, "--output-format", "text",
           "--settings", json.dumps({"env": {"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE": "1"}}),
           "--disallowedTools", *DENIED_TOOLS]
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
    # Attempt 1 forks the author; a later attempt starts fresh. A fork that ran past RESUME_FAIL_S and still
    # failed did start (it may have pushed or replied), so it gets no fresh rerun in this job, and the
    # retry must not fork the same transcript into the same failure.
    first = int(job.get("attempt") or 1) <= 1
    tries = [True, False] if first and transcript_exists(owner) else [False]
    code, origin, tried = 1, "fresh", []
    for resume in tries:
        cmd = command(owner, resume=resume)
        tried.append("fork" if "--resume" in cmd else "fresh")   # intent: the real command line
        print(f"# {_now().isoformat()} {shlex.join(cmd)} <prompt on stdin>", flush=True)
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, input=prompt.replace(ORIGIN_SLOT, ORIGIN_TEXT[resume]), text=True,
                                  timeout=RUN_TIMEOUT_S, check=False, capture_output=True)
            # "\n" between: the CLI's resume-failure line on stderr must start a line for RESUME_FAILED_RE.
            code, output = proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")
            cold = resume_failed(proc.stdout or "", proc.stderr or "")
        except subprocess.TimeoutExpired as exc:
            # A try that ran RUN_TIMEOUT_S got past the resume (a failed resume exits in about a second).
            parts = [p.decode(errors="replace") if isinstance(p, bytes) else (p or "") for p in (exc.stdout, exc.stderr)]
            code, output, cold = 124, f"{parts[0]}\n{parts[1]}\n# cut at {RUN_TIMEOUT_S}s", False
        print(output, flush=True)
        # Observation, apart from intent: a fork try whose output says the resume failed ran cold (or not
        # at all), whatever its exit code or run time.
        origin = "fresh" if tried[-1] == "fresh" else ("fork_failed" if cold else "fork")
        if code == 0 or not resume or time.monotonic() - start > RESUME_FAIL_S:
            break
        print(f"# resume failed in {time.monotonic() - start:.0f}s (exit {code}); starting fresh", flush=True)
    done = "KEEPUP_DONE" in output and code == 0
    reset = None if done else limit_reset_at(output, now=_now())
    if reset is not None:
        pause(reset, guessed=not RESET_RE.search(output))
        refunded = bool(job.get("turn")) and refund_attempt(str(job["turn"]))
        log(f"usage_limit pr={job.get('pr')} thread={job.get('thread')} tried={','.join(tried)} origin={origin} "
            f"refunded={'yes' if refunded else 'no'} paused_until={reset.isoformat()}")
        return code   # the next sweeps say the pause on every waiting PR (say_paused)
    if paused_until(now=_now()) is None:   # a run that began before the pause proves nothing about the limit
        end_pause_episode()
    log(f"run_ended pr={job.get('pr')} thread={job.get('thread')} exit={code} done={done} "
        f"tried={','.join(tried)} origin={origin}")
    if not done and int(job.get("attempt") or 1) >= MAX_ATTEMPTS:
        say_gave_up({**job, "origin": origin}, code=code, tail=output[-600:])
    return code


def limit_reset_at(output: str, *, now: datetime) -> datetime | None:
    """When Claude's plan limit resets, from the run's output; None when the output names no limit. A limit
    whose reset time cannot be read pauses for an hour."""
    if not LIMIT_RE.search(output):
        return None
    found = RESET_RE.search(output)
    if not found:
        return now + timedelta(hours=1)
    hour = int(found.group(1)) % 12 + (12 if found.group(3).lower() == "pm" else 0)
    when = now.replace(hour=hour, minute=int(found.group(2) or 0), second=0, microsecond=0)
    return when if when > now else when + timedelta(days=1)


def _pause_path() -> Path:
    return STATE_DIR / "paused_until"


def paused_until(*, now: datetime) -> datetime | None:
    try:
        when = _when((_pause_path().read_text(encoding="utf-8").split() or [""])[0])
    except OSError:
        return None
    return when if when and when > now else None


def pause(until: datetime, *, guessed: bool = False) -> None:
    """`guessed`: Claude's limit message named no reset time, so `until` is keep-up's own next check."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    _pause_path().write_text(until.isoformat() + (" guessed" if guessed else ""), encoding="utf-8")


def pause_guessed() -> bool:
    try:
        return "guessed" in _pause_path().read_text(encoding="utf-8").split()[1:]
    except OSError:
        return False


def refund_attempt(turn_id: str) -> bool:
    """Take back the newest attempt of `turn_id`: the run never got to try. False when there was none."""
    data = load_attempts()
    past = sorted(data.get(turn_id) or [])
    if not past:
        return False
    data[turn_id] = past[:-1]
    if not data[turn_id]:
        data.pop(turn_id)
    tmp = _attempts_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(_attempts_path())
    return True


def _notice_dir() -> Path:
    return STATE_DIR / "paused_said"


def _notice_stamp(until: datetime | None, guessed: bool) -> str:
    """What a pause note promised: the stated reset time, or "guessed" (that note already says hourly tries)."""
    return "guessed" if guessed or until is None else until.isoformat()


def _notice_due(pr: int, *, now: float, until: datetime | None = None, guessed: bool = False) -> bool:
    """True when PR `pr` has not been told about this limit episode, was told PAUSE_NOTICE_EVERY_S ago, or
    was told a reset time that is no longer the one keep-up waits for (Orion r3 on #4327, q3: a stated reset
    that passed and was hit again would otherwise leave the old "tries again at T" standing)."""
    marker = _notice_dir() / f"pr-{pr}"
    try:
        if now - marker.stat().st_mtime >= PAUSE_NOTICE_EVERY_S:
            return True
        return until is not None and marker.read_text(encoding="utf-8").strip() != _notice_stamp(until, guessed)
    except FileNotFoundError:
        return True
    except OSError as exc:
        log(f"paused_comment_failed pr={pr} err=marker:{type(exc).__name__}")
        return False


def end_pause_episode() -> None:
    """A run ended without hitting the limit: the limit episode is over, and the next one is said again."""
    try:
        for marker in _notice_dir().glob("pr-*"):
            marker.unlink(missing_ok=True)
    except OSError as exc:   # never cost the run its run_ended line or its gave-up comment
        log(f"pause_episode_end_failed err={type(exc).__name__}")


def say_paused(thread: dict[str, Any], *, until: datetime, guessed: bool = False) -> bool:
    """Keep-up is stopped by Claude's plan limit: say so on a PR whose Orion questions wait, once per PR per
    limit episode (Orion, PR #4327 round 1), so a silent thread does not read as "nothing is coming". The
    sweep calls this for every waiting PR while the pause holds; a run that ends without the limit ends the
    episode (end_pause_episode). A guessed 1-hour reset re-pauses an hour later, inside the same episode."""
    pr = int(thread["pr_number"])
    marker = _notice_dir() / f"pr-{pr}"
    try:
        _notice_dir().mkdir(parents=True, exist_ok=True)
        if _notice_due(pr, now=time.time(), until=until, guessed=guessed):
            marker.unlink(missing_ok=True)   # told a day ago, or told another reset time: say it again
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, _notice_stamp(until, guessed).encode())
        finally:
            os.close(fd)
    except FileExistsError:
        return False
    except OSError as exc:
        log(f"paused_comment_failed pr={pr} err=marker:{type(exc).__name__}")
        return False
    at = until.strftime('%Y-%m-%d %H:%M')
    when = (f"Claude did not say when the limit resets, so this is a guess: keep-up tries again at {at} UTC "
            "and every hour after that while the limit holds." if guessed else
            f"Claude says the limit resets at {at} UTC; keep-up tries again then.")
    body = (f"Keep-up is paused: Claude's plan limit was reached. {when} Orion's questions on this PR "
            f"(thread {thread.get('thread_id')}) wait until a try gets through, unless a session answers first. "
            f"This note comes once per pause, and again every {PAUSE_NOTICE_EVERY_S / 3600:g} h while the pause "
            "lasts. Record: keepup.log in ~/.orion/review_keepup on athena.")
    if _pr_comment({"pr": pr, "thread": thread.get("thread_id")}, body, what="paused_comment"):
        return True
    marker.unlink(missing_ok=True)   # not said: the next sweep tries again
    return False


def _pr_comment(job: dict[str, Any], body: str, *, what: str) -> bool:
    """One gh pr comment. True only when gh says it posted; a failure is logged with gh's words."""
    try:
        proc = subprocess.run(["gh", "pr", "comment", str(int(job["pr"])), "--body-file", "-"], input=body,
                              text=True, capture_output=True, timeout=30, check=False, cwd=str(lib.REPO_ROOT))
    except (OSError, subprocess.TimeoutExpired, KeyError, ValueError) as exc:
        log(f"{what}_failed pr={job.get('pr')} err={type(exc).__name__}")
        return False
    if proc.returncode != 0:
        log(f"{what}_failed pr={job.get('pr')} err={(proc.stderr or proc.stdout or '').strip()[:200]!r}")
        return False
    log(f"{what} pr={job.get('pr')} thread={job.get('thread')}")
    return True


_ORIGIN_SAID = {"fork": "forked from the author transcript",
                "fork_failed": "a fork whose resume failed, so it ran without the author's transcript"}


def say_gave_up(job: dict[str, Any], *, code: int, tail: str) -> None:
    """The last keep-up try for this Orion turn failed: say so on the PR, where Juniper reads, instead of
    leaving an exit code in a log nobody reads (a lapsed sign-in, issue #4183, lands here)."""
    body = (f"Keep-up could not answer Orion's review (thread {job.get('thread')}) after {MAX_ATTEMPTS} tries "
            f"(last try: {_ORIGIN_SAID.get(str(job.get('origin')), 'fresh start')}); "
            f"last exit {code}. Orion's questions still wait for a session. Log: {job.get('log') or STATE_DIR}\n\n"
            "Last output:\n\n" + "```text\n" + tail.replace("```", "'''") + "\n```")
    _pr_comment(job, body, what="gave_up_comment")


def launch(thread: dict[str, Any], turn: dict[str, Any], worktree: str) -> int:
    """Start the run detached, holding the thread's keep-up lock for its whole life. Returns the pid."""
    thread_id = str(thread["thread_id"])
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{_now().strftime('%Y%m%dT%H%M%S')}-pr{thread.get('pr_number')}-{thread_id}"
    out = STATE_DIR / f"{stem}.log"
    job = STATE_DIR / f"{stem}.job.json"
    attempt = len(load_attempts().get(str(turn["turn_id"])) or []) + 1
    job.write_text(json.dumps({"prompt": build_prompt(thread, turn), "owner": str(thread.get("session_id") or ""),
                               "pr": thread.get("pr_number"), "thread": thread_id, "attempt": attempt,
                               "turn": str(turn["turn_id"]),
                               "log": str(out)}), encoding="utf-8")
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


def pr_gate(number: int) -> str:
    """'' when the PR is open, not on hold, and not authored by Orion, else why not: pr_not_open
    (GitHub said MERGED or CLOSED, remembered), pr_on_hold (a HOLD_LABELS label), orion_authored
    (Orion fixes their own PRs), or gh_failed (gh could not answer: auth, network; never read as closed)."""
    if number in _closed_prs():
        return "pr_not_open"
    try:
        proc = subprocess.run(["gh", "pr", "view", str(number), "--json", "state,labels,author"],
                              cwd=str(lib.REPO_ROOT), capture_output=True, text=True, timeout=20, check=False)
        data = json.loads(proc.stdout) if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        data = None
    if not isinstance(data, dict) or not data.get("state"):
        return "gh_failed"
    state = str(data["state"])
    if state in ("MERGED", "CLOSED"):
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            _closed_path().write_text(json.dumps(sorted(_closed_prs() | {number})[-5000:]), encoding="utf-8")
        except OSError:
            pass
    if state != "OPEN":
        return "pr_not_open"
    author = data.get("author")
    login = str(author.get("login") or "").strip().lower() if isinstance(author, dict) else ""
    if login == ORION_LOGIN:
        return "orion_authored"
    labels = {str(lab.get("name")) for lab in data.get("labels") or [] if isinstance(lab, dict)}
    return "pr_on_hold" if labels & set(HOLD_LABELS) else ""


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
    held = paused_until(now=now)
    path = f"/api/session-threads?hours={LOOKBACK_H}&limit=300"
    try:
        resp = lib.request("GET", path, timeout=LIST_TIMEOUT_S)
    except Exception:  # noqa: BLE001 -- Hub slow for a moment (5 sweeps timed out at 10 s on 12-02): once more
        time.sleep(5)
        resp = lib.request("GET", path, timeout=LIST_TIMEOUT_S)
    threads = list(resp.get("threads") or [])
    attempts = load_attempts()
    slots = MAX_PARALLEL - running_runs()
    report: list[dict[str, Any]] = []
    seen_prs: set[int] = set()
    guessed = held is not None and pause_guessed()
    for thread in threads:
        if thread.get("status") == "closed" or not thread.get("pr_number"):
            continue
        if held is not None and not _notice_due(int(thread["pr_number"]), now=time.time(), until=held,
                                                 guessed=guessed):
            continue   # paused and this PR was already told: no Hub read needed (Orion r2 on #4327, q7)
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
        if held is not None:   # plan limit: start nothing; tell each waiting PR once per episode
            row = {"pr": thread.get("pr_number"), "thread": thread.get("thread_id"),
                   "turn": (turn or {}).get("turn_id"), "skip": "usage_limit", "paused_until": held.isoformat()}
            pr = int(thread["pr_number"])
            if (why in ("", "run_in_flight") and pr not in seen_prs and not dry_run
                    and _notice_due(pr, now=time.time(), until=held, guessed=guessed) and not pr_gate(pr)):
                seen_prs.add(pr)
                row["notified"] = say_paused(thread, until=held, guessed=guessed)
            report.append(row)
            continue
        if not why:
            why = pr_gate(int(thread["pr_number"]))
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
                    if not dry_run and not hub_switch_allows():
                        row["skip"] = "hub_switch_not_on"   # off or unreadable: the line before says which
                    else:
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
    for name in _BAD_ENV:
        log(f"bad_env key={name} value_ignored=default_used")
    if args.run_job:
        return run_job(Path(args.run_job))
    if not enabled():
        return 0
    if not hub_switch_allows():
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
