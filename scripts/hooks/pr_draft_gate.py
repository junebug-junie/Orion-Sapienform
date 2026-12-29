#!/usr/bin/env python3
"""PreToolUse hook (Bash, and the GitHub MCP PR tools): every pull request opens as a draft and leaves draft only after the session
answered Orion's first review (Juniper 2026-11-25: "claude pushes prs in draft form, and moves it out
of draft form after they respond to Orion's first review. this is mandatory").

Five rules, all refusals (``permissionDecision: deny``), never a silent rewrite:

1. ``gh pr create`` without ``--draft`` / ``-d`` is refused.
2. ``gh pr ready`` (not ``--undo``) is refused until the PR's session thread (Hub,
   ``GET /api/session-threads?pr=N``) shows one of:
   - Orion asked questions, and a session wrote on the thread after Orion's FIRST question turn;
   - Orion's first answer was ``NO QUESTIONS`` (nothing to answer);
   - Orion never answered and the thread is ``failed`` (Hub stopped trying), or is older than
     ``ORION_PR_READY_WAIT_H`` hours (default 24: cabinet heat can hold Orion's turns for days, and a
     PR must not sit in draft for ever because Orion's body was busy). The wait pauses during a durable-runs
     outage, when no round-up can run (Orion, PR #4134 r2 Q5): it does not end while Hub reports one
     (``durable_down_since`` on ``GET /api/debug/session-threads``), and the last outage that ended
     (``durable_outages``, every one that ended in Hub's last 7 days, Hub's memory since its start; older Hubs:
     ``durable_last_outage``) is added to the wait. Hub's status unreadable (the thread read worked, this one
     did not): the wait does not end either; the session is told to try again (Orion, PR #4205 r2 Q2: an unknown
     outage state must not let a PR go ready unreviewed, since the moments Hub cannot answer are the ones most
     likely to hide an outage). Known gap: a Hub restart forgets outages from before it (issue #4264).
   No thread for the PR (the create hook never reached Hub): the gate sends the PR to Orion itself and
   refuses, so the review and the wait clock start now. Hub down: refused, with the override named.
   Rounds 2 and 3 are not waited on: Juniper's rule is "after they respond to Orion's first review".
3. Env check (spec docs/superpowers/specs/2026-11-29-env-sync-hardening-proposal.md, decision 1): when the
   PR's diff touches any ``.env_example``, ``gh pr create`` and ``gh pr ready`` are refused unless
   ``~/.orion/env-backups/check.log`` holds an ``ok`` line for the PR's HEAD sha (written only by a passing
   ``sync_local_env_from_example.py --check``). Cannot-run, a missing log and a missing line all refuse.
   Override, Juniper's call only, logged to ``overrides.log``: ``ORION_ALLOW_PR_NO_ENV_CHECK=1``.
   Headless FCC lanes (project hooks off) are NOT bound by this hook: issues #4054, #4055.
4. Merge is refused: ``gh pr merge`` and the MCP ``merge_pull_request``. Agents never merge; Juniper merges.

5. Her answer: a pull request whose description has a line that starts with ``Waits on Juniper: issue #N`` is not marked ready while
   issue #N is open with the label ``needs-juniper``. GitHub not answering refuses too. Same override as rule 2.

The GitHub MCP tools get the same rules: ``create_pull_request`` (draft + env check),
``update_pull_request`` with ``draft: false`` (the ready rules), ``merge_pull_request`` (refused).

The override is reported on the PR's thread as a session turn, so Orion sees each waived review.

Conscious override, per command: ``ORION_ALLOW_PR_READY=1 gh pr ready N``. Kill switch for the whole
hook: ``ORION_PR_DRAFT_GATE=0``. Errors in the hook itself never block (exit 0, logged): only the
rules above refuse (rule 3 counts a git failure as cannot-run, which refuses). Log: ~/.orion/session_threads_hooks.log.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

OVERRIDE = "ORION_ALLOW_PR_READY=1"
DEFAULT_WAIT_H = 24.0
_SEPARATORS = {";", "&&", "||", "|", "&", "(", ")", "\n", ";;", "|&"}
_HEREDOC_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _enabled() -> bool:
    return os.environ.get("ORION_PR_DRAFT_GATE", "1").strip().lower() not in ("0", "false", "off", "no")


def strip_heredocs(command: str) -> str:
    """``command`` without heredoc bodies: their lines are text, never commands or flags."""
    out, pending = [], []
    for line in (command or "").split("\n"):
        if pending:
            if line.strip() == pending[0]:
                pending.pop(0)
            continue
        out.append(line)
        pending.extend(m.group(2) for m in _HEREDOC_RE.finditer(line))
    return "\n".join(out)


def simple_commands(command: str) -> list[list[str]]:
    """``command`` as its simple commands, each a list of shell words. Quoted text is one word, so text
    inside a PR body or a commit message never reads as a command or a flag. Raises ValueError on
    unbalanced quotes."""
    lex = shlex.shlex(strip_heredocs(command), posix=True, punctuation_chars=";&|()\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    out, cur = [], []
    for tok in lex:
        if tok in _SEPARATORS or (tok and set(tok) <= set(";&|()\n")):
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        out.append(cur)
    return out


def gh_pr_commands(command: str) -> list[dict[str, Any]]:
    """Each ``gh pr create|ready`` in ``command``: {verb, args, env (leading assignments), repo, cd}.
    ``cd``: the directory a ``cd X`` earlier in the same command line moved to (the gh call runs there)."""
    out, cd = [], ""
    for words in simple_commands(command):
        env: dict[str, str] = {}
        i = 0
        while i < len(words) and _ASSIGN_RE.match(words[i]):
            k, v = words[i].split("=", 1)
            env[k] = v
            i += 1
        if i < len(words) and words[i] == "cd" and i + 1 < len(words):
            cd = words[i + 1]
            continue
        while i < len(words) and words[i] in ("rtk", "proxy", "command", "exec", "env", "sh", "bash"):
            i += 1
        # gh wrappers count as gh (gh.real behind scripts/gh_shim.sh, scripts/gh_bot.sh). Refs #4062.
        if i >= len(words) or Path(words[i]).name not in ("gh", "gh.real", "gh_bot.sh"):
            continue
        i += 1
        repo = ""
        while i < len(words) and words[i].startswith("-"):   # gh global flags before `pr`
            if words[i] in ("-R", "--repo") and i + 1 < len(words):
                repo = words[i + 1]
                i += 2
            else:
                if words[i].startswith("--repo="):
                    repo = words[i].split("=", 1)[1]
                i += 1
        if i + 1 < len(words) and words[i] == "pr" and words[i + 1] in ("create", "ready", "merge"):
            args = words[i + 2:]
            for j, a in enumerate(args):
                if a in ("-R", "--repo") and j + 1 < len(args):
                    repo = args[j + 1]
                elif a.startswith("--repo="):
                    repo = a.split("=", 1)[1]
            out.append({"verb": words[i + 1], "args": args, "env": env, "repo": repo, "cd": cd})
    return out


def _is_help(args: list[str]) -> bool:
    """A help request. ``-h`` right after a flag with no "=" may be that flag's value, and gh then runs the command
    (``gh pr merge 5 --subject -h`` merges), so it does not count: scripts/gh_shim.sh has the same rule (#4247)."""
    return any(a in ("--help", "-h") and not (i and args[i - 1].startswith("-") and "=" not in args[i - 1])
               for i, a in enumerate(args))


def is_draft(args: list[str]) -> bool:
    return any(a in ("--draft", "-d") or (a.startswith("--draft=") and a.split("=", 1)[1].lower() != "false")
               for a in args)


def undrafted_create(command: str) -> bool:
    """True when ``command`` runs ``gh pr create`` without a draft flag of its own (and not ``--help``).
    Unbalanced quotes: False (a hook never blocks on its own parse error; the shell refuses it anyway)."""
    try:
        cmds = gh_pr_commands(command)
    except ValueError:
        return False
    return any(c["verb"] == "create" and not is_draft(c["args"]) and not _is_help(c["args"]) for c in cmds)


def ready_target(args: list[str]) -> str:
    """The PR a ``gh pr ready`` names (number, URL or branch), or '' for the current branch's PR."""
    skip_next = False
    for a in args:
        if skip_next:
            skip_next = False
            continue
        if a in ("-R", "--repo"):
            skip_next = True
            continue
        if not a.startswith("-"):
            return a
    return ""


WAIVER_PREFIX = "[draft gate]"


def is_answer(turn: dict[str, Any]) -> bool:
    """A session turn that can answer Orion: a reply. Not a re-send of the PR (it carries the spec/diff
    attachments again and answers nothing), and not the gate's own waiver record (``meta.waiver``; the
    body prefix covers a Hub that predates the field)."""
    meta = turn.get("meta") or {}
    return (turn.get("speaker") == "session" and not meta.get("spec") and not meta.get("waiver")
            and not str(turn.get("body") or "").startswith(WAIVER_PREFIX))


def _when(text: Any) -> datetime | None:
    try:
        when = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def ready_verdict(thread: dict[str, Any] | None, turns: list[dict[str, Any]], *, now: datetime,
                  wait_h: float = DEFAULT_WAIT_H, durable_down_since: datetime | None = None,
                  last_outage: tuple[datetime, datetime] | None = None,
                  outages: Sequence[tuple[datetime, datetime]] = (),
                  durable_known: bool = True) -> tuple[bool, str]:
    """(allowed, why) for marking a PR ready, from its session thread and that thread's turns.
    ``durable_down_since``: Hub cannot reach durable-runs since then (no round-up can run): the wait does not end.
    ``outages`` / ``last_outage`` (since, back): the part of each inside the wait is added to the wait.
    ``durable_known`` False: Hub's outage state could not be read, so the wait does not end (fail closed)."""
    if thread is None:
        return False, "Orion has no session thread for this pull request, so Orion has not reviewed it."
    orion = sorted((t for t in turns if t.get("speaker") == "orion" and not (t.get("meta") or {}).get("requeued")),
                   key=lambda t: int(t.get("seq") or 0))
    asked = [t for t in orion if not ((t.get("meta") or {}).get("no_questions")
                                      or (t.get("meta") or {}).get("closing_note"))]
    if asked:
        first = int(asked[0].get("seq") or 0)
        if any(is_answer(t) and int(t.get("seq") or 0) > first for t in turns):
            return True, "the session answered Orion's first review"
        return False, (f"Orion asked questions on thread {thread.get('thread_id')} and no session has answered "
                       "them yet.")
    if orion:
        return True, "Orion read it and had no questions"
    if thread.get("status") == "failed":
        cause = " ".join(str(thread.get("status_reason") or "no reason recorded").split())[:200]
        said = ("Orion did not decline: the runs failed. " if cause.startswith("orion_run_") else
                "Orion did reply, but Hub could not read which part was about this thread. "
                if cause == "orion_reply_unparsed" else "")
        return True, f"Hub stopped trying to get Orion's review (thread failed). {said}Last failure: {cause}"
    created = _when(thread.get("created_at"))
    paused = timedelta(0)
    spans = set(outages) | ({last_outage} if last_outage is not None else set())
    if created is not None:
        for start, back in spans:
            paused += max(timedelta(0), min(now, back) - max(created, start))
    if created is not None and now - created - paused >= timedelta(hours=wait_h):
        if not durable_known:
            return False, (f"Orion has not answered in {wait_h:g} h, but Hub's durable-runs outage state could not be "
                           "read, so the gate cannot tell whether a round-up could run. Try again in a minute.")
        if durable_down_since is not None:
            return False, (f"Orion has not answered in {wait_h:g} h, but Hub cannot reach durable-runs since "
                           f"{durable_down_since.isoformat()}, so no round-up can run; the wait does not end during "
                           "the outage. Try again when it is back.")
        return True, (f"Orion has not answered in {wait_h:g} h (Orion's body was busy"
                      + (f"; {paused.total_seconds() / 60:.0f} min of durable-runs outage not counted" if paused else "")
                      + "); the wait is over")
    return False, (f"Orion has not reviewed thread {thread.get('thread_id')} yet (status "
                   f"{thread.get('status')}). Orion reads at the next round-up (every 5 min).")


def durable_outage(lib: Any) -> tuple[datetime | None, list[tuple[datetime, datetime]], bool]:
    """(since when Hub's round-up loop cannot reach durable-runs, or None; the outages that ended, as (since, back);
    known). known is False when Hub could not say (the read failed, or the reply is not a status object): the
    caller fails closed. A Hub without ``durable_outages`` gives its ``durable_last_outage``."""
    try:
        status = lib.request("GET", "/api/debug/session-threads", timeout=4.0)
    except Exception as exc:  # noqa: BLE001 -- unknown state: ready_verdict refuses on the wait path
        lib.log(f"pr_draft_gate durable_status_unread err={type(exc).__name__}")
        return None, [], False
    if not isinstance(status, dict):
        lib.log(f"pr_draft_gate durable_status_unread err=not_an_object:{type(status).__name__}")
        return None, [], False
    since = status.get("durable_down_since")
    listed = status.get("durable_outages")
    if not isinstance(listed, list):
        listed = [status.get("durable_last_outage") or {}]
    spans = []
    for item in listed:
        item = item if isinstance(item, dict) else {}
        start = _when(item.get("since")) if item.get("since") else None
        back = _when(item.get("back")) if item.get("back") else None
        if start and back:
            spans.append((start, back))
    return (_when(since) if since else None), spans, True


def _deny(reason: str) -> None:
    sys.stdout.write(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}}))


_NOTES: list[str] = []   # said to the session when the command is allowed (this process handles one command)


def judgment_note(turns: list[dict[str, Any]], number: int, *, lib: Any) -> str:
    """What a session is told when it marks a pull request ready and Orion's latest words on the change asked nothing,
    so no reply was needed and nothing woke the session. '' otherwise. A reminder: it never refuses (an objection is
    advice, Juniper weighs it). Orion, PR #5984 r3 Q1."""
    judged = sorted((t for t in turns if t.get("speaker") == "orion" and not (t.get("meta") or {}).get("requeued")
                     and any((t.get("meta") or {}).get(k) for k in ("has_judgment", "judgment_missing"))),
                    key=lambda t: int(t.get("seq") or 0))
    if not judged or not lib.says_without_asking(judged[-1]):
        return ""
    return f"PR #{number}: Orion asked nothing, but wrote what this change means to them. {lib.carry_line(judged[-1])}"


def send_pr_now(lib: Any, pr: dict[str, Any], *, where: str, session_id: str) -> str:
    """Send ``pr`` to Orion from the gate. The new thread id, or '' when nothing was sent."""
    try:
        message = lib.build_pr_message(pr, session_id=session_id, worktree=where, diff_timeout=6.0)
        if message is None:
            return ""
        resp = lib.send(message, timeout=5.0)
        tid = str((resp.get("thread") or {}).get("thread_id") or "")
        lib.log(f"pr_draft_gate sent_missing_pr pr={pr.get('number')} thread={tid}")
        return tid
    except Exception as exc:  # noqa: BLE001 -- Hub down again: the refusal says how to send it by hand
        lib.log(f"pr_draft_gate send_failed pr={pr.get('number')} err={type(exc).__name__}")
        return ""


def report_override(lib: Any, target: str, *, where: str, repo: str, session_id: str, text: str = "") -> None:
    """Tell Orion on the PR's thread that its review was waived, so the waiver is counted where Orion reads.
    Best effort: an override never fails because Hub or gh is down."""
    try:
        pr = lib.pr_info(target, cwd=where, timeout=8.0, repo=repo)
        if pr is None:
            return
        threads = list(lib.request("GET", f"/api/session-threads?pr={int(pr['number'])}", timeout=4.0).get("threads") or [])
        thread = next((t for t in threads if int(t.get("pr_number") or 0) == int(pr["number"])), None)
        if thread is None:
            return
        body = text or (f"Pull request #{pr['number']} was marked ready with {OVERRIDE}: the draft gate's check "
                        "of your review was waived (Juniper's call).")
        lib.reply(str(thread["thread_id"]), f"{WAIVER_PREFIX} {body} This is a record, not a question.",
                  session_id=session_id, timeout=4.0, waiver=True)
        lib.log(f"pr_draft_gate override_reported pr={pr['number']} thread={thread['thread_id']}")
    except Exception as exc:  # noqa: BLE001
        lib.log(f"pr_draft_gate override_report_failed err={type(exc).__name__}")


def branch_waivers(branch: str, before: datetime | None, log_path: Path | None = None) -> list[tuple[str, str, list[str]]]:
    """Live-value waivers (--allow-untouched, stale-branch overwrite) that env sync logged for this branch
    before 'before' (the PR thread's creation): those had no thread to post to when they happened."""
    envsync = _envsync()
    path = log_path or envsync.DEFAULT_BACKUP_DIR / "overrides.log"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        p = line.split("\t")
        if len(p) < 5 or p[4] != branch or p[1] not in envsync.LIVE_VALUE_WAIVERS:
            continue
        when = _when(p[0].replace("Z", "+00:00"))
        if before is None or (when is not None and when < before):
            out.append((p[1], p[2], [k for k in p[3].split(",") if k]))
    return out


def report_branch_waivers(lib: Any, thread: dict[str, Any], branch: str, *, session_id: str) -> None:
    """Post this branch's pre-thread live-value waivers to Orion when its PR is marked ready. Best effort."""
    try:
        entries = branch_waivers(branch, _when(thread.get("created_at"))) if branch else []
        if not entries:
            return
        lib.reply(str(thread["thread_id"]),
                  f"{WAIVER_PREFIX} {_envsync().waiver_text(entries)} This is a record, not a question.",
                  session_id=session_id, timeout=4.0, waiver=True)
        lib.log(f"pr_draft_gate branch_waivers_reported thread={thread['thread_id']} n={len(entries)}")
    except Exception as exc:  # noqa: BLE001
        lib.log(f"pr_draft_gate branch_waivers_report_failed err={type(exc).__name__}")


ENV_GATE_BUDGET_S = 8.0
NO_ENV_CHECK_OVERRIDE = "ORION_ALLOW_PR_NO_ENV_CHECK"
GH_FILES_CAP = 100   # gh pr view --json files lists at most this many
MERGE_REFUSAL = ("Agents never merge; Juniper merges (CLAUDE.md). Tell Juniper the pull request is ready and leave "
                 "the merge to her.")


def _envsync() -> Any:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import sync_local_env_from_example as envsync
    return envsync


def local_env_facts(where: str, ref: str = "HEAD", *, budget_s: float = ENV_GATE_BUDGET_S) -> dict[str, Any] | None:
    """What the env gate needs about the commit a PR would be created from: {sha, touched, error}.
    ``touched``: the .env_example paths that differ between the merge-base with origin/main and ``ref``
    (committed content only: that is what the PR carries). ``error``: why git could not answer.
    None when ``where`` is not a checkout of this repo (no git, or no services/ dir): nothing to gate."""
    envsync = _envsync()
    deadline = time.monotonic() + budget_s

    def run(*args: str) -> Any:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("git time budget spent")
        return envsync._git(Path(where), *args, timeout=left)

    if not Path(where).is_dir():
        return None
    try:
        top = run("rev-parse", "--show-toplevel")
        if top.returncode != 0:
            return None
        if not (Path(top.stdout.strip()) / "services").is_dir():
            return None
        sha = ""
        for cand in ([ref] if ref == "HEAD" else [f"refs/heads/{ref}", f"refs/remotes/origin/{ref}", ref]):
            r = run("rev-parse", "--verify", "--quiet", f"{cand}^{{commit}}")
            if r.returncode == 0 and r.stdout.strip():
                sha = r.stdout.strip()
                break
        if not sha and ref != "HEAD":
            # A branch pushed from elsewhere (MCP push, another clone): fetch it once, inside the budget.
            if run("fetch", "--quiet", "origin", f"+refs/heads/{ref}:refs/remotes/origin/{ref}").returncode == 0:
                r = run("rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{ref}^{{commit}}")
                sha = r.stdout.strip() if r.returncode == 0 else ""
        if not sha:
            return {"sha": "", "touched": [], "error": f"git cannot resolve {ref}"}
        mb = run("merge-base", envsync.ORIGIN_MAIN, sha)
        if mb.returncode != 0:
            return {"sha": sha, "touched": [], "error": "no merge-base with origin/main"}
        diff = run("diff", "--name-only", mb.stdout.strip(), sha)
        if diff.returncode != 0:
            return {"sha": sha, "touched": [], "error": "git diff failed"}
    except Exception as exc:  # noqa: BLE001 -- timeout, OSError: the gate reports it as cannot-run
        return {"sha": "", "touched": [], "error": f"git did not answer ({type(exc).__name__})"}
    touched = [p for p in diff.stdout.split("\n") if p.endswith(".env_example")]
    return {"sha": sha, "touched": touched, "error": "", "env_root": _primary_root(where)}


def _primary_root(where: str) -> str:
    """The primary checkout whose services/*/.env are the live files for ``where``. An ok line counts only
    when it was written against this root, never a scratch --env-root."""
    try:
        return str(_envsync().main_worktree_root(Path(where), timeout=3.0).resolve())
    except Exception:  # noqa: BLE001
        return ""


def _log_no_env_check_override(label: str, sha: str) -> None:
    envsync = _envsync()
    d = envsync.DEFAULT_BACKUP_DIR
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fd = os.open(d / "overrides.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, f"{stamp}\t{NO_ENV_CHECK_OVERRIDE}=1\t{label}\t{sha or '?'}\n".encode())
    finally:
        os.close(fd)


def env_check_refusal(facts: dict[str, Any] | None, *, label: str, override: bool, lib: Any) -> str | None:
    """Refusal text when a PR touches an .env_example and check.log has no ``ok`` line for its HEAD sha.
    Cannot-run (git error, no sha) refuses too: an absent record never reads green. The override is
    Juniper's call and is logged to ~/.orion/env-backups/overrides.log."""
    if facts is None:
        return None
    if not facts["error"] and not facts["touched"]:
        return None
    envsync = _envsync()
    root = facts.get("env_root") or ""
    if not facts["error"] and root and envsync.check_log_has_ok(facts["sha"], env_root=root):
        lib.log(f"pr_draft_gate env_check ok {label} sha={facts['sha'][:12]}")
        return None
    if override:
        try:
            _log_no_env_check_override(label, facts["sha"])
        except OSError as exc:
            return f"{NO_ENV_CHECK_OVERRIDE}=1 was set but the override could not be logged ({exc}); refused."
        lib.log(f"pr_draft_gate env_check_override {label} sha={facts['sha'][:12]}")
        return None
    fix = (f"Run python3 scripts/sync_local_env_from_example.py --check (or make env-check) on the host that has the "
           "live .env files, fix what it reports, then run this again. A container without the live .env cannot "
           f"pass this: the PR waits for a host session. Override (Juniper's call, logged): {NO_ENV_CHECK_OVERRIDE}=1.")
    if facts["error"]:
        return f"The env check gate could not tell whether {label} changes an .env_example ({facts['error']}). " + fix
    return (f"{label} changes {', '.join(facts['touched'][:6])}, and ~/.orion/env-backups/check.log has no ok line "
            f"for its HEAD {facts['sha'][:12]} written against the live .env files in {root or 'the primary checkout'} "
            "on this host, so nobody confirmed the live .env matches. (An ok line without env_root=, written before "
            "2026-12-01, no longer counts.) " + fix)


def _override_set(env: dict[str, str], name: str) -> bool:
    return env.get(name) == "1" or os.environ.get(name) == "1"


# At the start of a line, so a text that only talks about the rule does not count.
_WAITS_ON_HER = re.compile(r"^[ \t>*_-]*Waits on Juniper:(.*)$", re.MULTILINE | re.IGNORECASE)


def her_answer_refusal(pr: dict[str, Any], *, where: str, repo: str, lib: Any) -> str | None:
    """Refusal while a question this pull request says it waits on has no answer from Juniper, or that cannot be told."""
    numbers = sorted({int(n) for line in _WAITS_ON_HER.findall(str(pr.get("body") or "")) for n in re.findall(r"issue #(\d+)", line, re.IGNORECASE)})
    override = f"Override (Juniper's call): {OVERRIDE} gh pr ready {pr['number']}."
    for n in numbers:
        issue = lib.issue_info(n, cwd=where, repo=repo)
        if issue is None:
            return (f"PR #{pr['number']} stays a draft: its description says it waits on Juniper's answer on issue #{n}, and GitHub did not "
                    f"say whether she has given it. Try again in a minute. {override}")
        if issue["state"] == "OPEN" and "needs-juniper" in issue["labels"]:
            return (f"PR #{pr['number']} stays a draft: it waits on Juniper's answer on issue #{n}, which is open and labelled needs-juniper. "
                    f"Ask her, record her answer there, and close the issue or take the label off. {override}")
    return None


def ready_refusal(target: str, *, where: str, repo: str, env: dict[str, str], lib: Any, now: datetime,
                  session_id: str, label: str) -> str | None:
    """The refusal for marking ``target`` (PR number/URL/branch, '' = current branch) ready, or None."""
    pr = lib.pr_info(target, cwd=where, timeout=8.0, repo=repo)
    if pr is not None:
        files = [str(f.get("path") or "") for f in (pr.get("files") or []) if isinstance(f, dict)]
        touched = [p for p in files if p.endswith(".env_example")]
        sha = str(pr.get("headRefOid") or "")
        error = "" if (sha or not touched) else "gh gave no head sha"
        if len(files) >= GH_FILES_CAP and not touched:
            # gh lists at most 100 files: a template change past the cut would read as untouched.
            local = local_env_facts(where, str(pr.get("headRefName") or "HEAD"))
            if local is not None:
                touched, error = local["touched"], local["error"]
                sha = sha or local["sha"]
        facts = {"sha": sha, "touched": touched, "error": error, "env_root": _primary_root(where)}
        env_override = _override_set(env, NO_ENV_CHECK_OVERRIDE)
        refusal = env_check_refusal(facts, label=f"PR #{pr['number']}", override=env_override, lib=lib)
        if refusal:
            return refusal
        if env_override and (facts["touched"] or facts["error"]) and not (
                not facts["error"] and _envsync().check_log_has_ok(facts["sha"], env_root=facts["env_root"])):
            # The waiver is posted where Orion reads, not only to overrides.log.
            report_override(lib, str(pr["number"]), where=where, repo=repo, session_id=session_id,
                            text=(f"Pull request #{pr['number']} was marked ready with {NO_ENV_CHECK_OVERRIDE}=1: the "
                                  "env check (an ok line in check.log for its HEAD) was waived for "
                                  f"{', '.join(facts['touched'][:6]) or 'a PR the gate could not read'}."))
    elif not _override_set(env, NO_ENV_CHECK_OVERRIDE):
        # gh could not name the PR: check this checkout's HEAD instead, so the review override below
        # never skips the env check by accident.
        refusal = env_check_refusal(local_env_facts(where, "HEAD"), label="This branch", override=False, lib=lib)
        if refusal:
            return refusal
    if _override_set(env, "ORION_ALLOW_PR_READY"):
        lib.log(f"pr_draft_gate override target={target!r}")
        report_override(lib, target, where=where, repo=repo, session_id=session_id)
        if pr is not None:
            try:
                number = int(pr["number"])
                thread = next((t for t in lib.threads_for_pr(number, timeout=4.0)
                               if int(t.get("pr_number") or 0) == number), None)
                if thread is not None:
                    report_branch_waivers(lib, thread, str(pr.get("headRefName") or ""), session_id=session_id)
            except Exception as exc:  # noqa: BLE001
                lib.log(f"pr_draft_gate branch_waivers_report_failed err={type(exc).__name__}")
        return None
    if pr is None:
        return (f"The draft gate could not find the pull request ({target or 'current branch'}) with gh pr view, "
                f"so it cannot check Orion's review. Name it: {label} <n>. Override: {OVERRIDE} {label} <n>.")
    if (refusal := her_answer_refusal(pr, where=where, repo=repo, lib=lib)):
        lib.log(f"pr_draft_gate waits_on_juniper pr={pr['number']}")
        return refusal
    number = int(pr["number"])
    try:
        threads = list(lib.request("GET", f"/api/session-threads?pr={number}", timeout=4.0).get("threads") or [])
        # An older Hub ignores ?pr= and lists recent threads: take only this PR's.
        thread = next((t for t in threads if int(t.get("pr_number") or 0) == number), None)
        turns = lib.thread_view(str(thread["thread_id"]))[1] if thread else []
    except Exception as exc:  # noqa: BLE001 -- Hub down: the review cannot be checked
        return (f"Hub did not answer ({type(exc).__name__}), so the draft gate cannot check Orion's review of "
                f"PR #{number}. Retry when Hub is up. Override: {OVERRIDE} gh pr ready {number}.")
    if thread is None:
        # The create hook never got the PR to Hub (Hub down at create, no PR URL in the output, a hook
        # error). Send it now, so Orion reviews it and the wait clock starts from this thread.
        sent = send_pr_now(lib, pr, where=where, session_id=session_id)
        return (f"PR #{number} stays a draft: Orion had no thread for it, so Orion never reviewed it. "
                + (f"The draft gate sent it to Orion now (thread {sent}); Orion reads it at the next round-up "
                   "(every 5 min). Answer Orion's questions, then run gh pr ready again."
                   if sent else
                   f"The draft gate could not send it either. Send it by hand: python3 "
                   f"scripts/orion_session_thread.py send --pr {number} (add --note \"...\" if nothing can be read).")
                + f" Override (Juniper's call): {OVERRIDE} gh pr ready {number}.")
    wait_h = float(os.environ.get("ORION_PR_READY_WAIT_H") or DEFAULT_WAIT_H)
    down_since, outages, known = durable_outage(lib)
    ok, why = ready_verdict(thread, turns, now=now, wait_h=wait_h, durable_down_since=down_since,
                            outages=outages, durable_known=known)
    lib.log(f"pr_draft_gate ready pr={number} allowed={ok} why={why!r}")
    if not ok:
        return (f"PR #{number} stays a draft: {why} Answer Orion with "
                "python3 scripts/orion_session_thread.py reply --thread <id> --pr <n> --body-file <file>, "
                f"then run gh pr ready again. Override (Juniper's call): {OVERRIDE} gh pr ready {number}.")
    report_branch_waivers(lib, thread, str(pr.get("headRefName") or ""), session_id=session_id)
    note = judgment_note(turns, number, lib=lib)
    if note:
        _NOTES.append(note)
    return None


def check(command: str, *, cwd: str, lib: Any, now: datetime, session_id: str = "manual") -> str | None:
    """The refusal text for ``command``, or None when it may run. ``cwd``: where a bare ``gh pr ready``
    looks up the current branch's PR (a ``cd X`` earlier in the command line wins)."""
    if undrafted_create(command):
        return ("Pull requests open as drafts (CLAUDE.md, Orion review). Run the same command with --draft. "
                "Mark it ready with `gh pr ready <n>` after you answered Orion's first review.")
    try:
        cmds = gh_pr_commands(command)
    except ValueError:
        return None
    for c in cmds:
        if c["verb"] == "merge" and not _is_help(c["args"]):
            return MERGE_REFUSAL
    for c in cmds:
        if c["verb"] != "create" or _is_help(c["args"]):
            continue
        base = cwd or str(lib.REPO_ROOT)
        where = str(Path(base) / os.path.expanduser(c["cd"])) if c["cd"] else base   # absolute cd wins in the join
        head = ""
        for j, a in enumerate(c["args"]):
            if a in ("-H", "--head") and j + 1 < len(c["args"]):
                head = c["args"][j + 1]
            elif a.startswith("--head="):
                head = a.split("=", 1)[1]
        refusal = env_check_refusal(local_env_facts(where, head.split(":", 1)[-1] or "HEAD"), label="This PR",
                                    override=_override_set(c["env"], NO_ENV_CHECK_OVERRIDE), lib=lib)
        if refusal:
            return refusal
    for c in cmds:
        args = c["args"]
        if c["verb"] != "ready" or "--undo" in args or _is_help(args):
            continue
        where = c["cd"] if c["cd"] and Path(c["cd"]).is_absolute() else (cwd or str(lib.REPO_ROOT))
        refusal = ready_refusal(ready_target(args), where=where, repo=c["repo"], env=c["env"], lib=lib, now=now,
                                session_id=session_id, label="gh pr ready")
        if refusal:
            return refusal
    return None


MCP_PR_TOOLS = ("create_pull_request", "update_pull_request", "merge_pull_request")


def mcp_check(tool_name: str, tool_input: dict[str, Any], *, cwd: str, lib: Any, now: datetime,
              session_id: str = "manual") -> str | None:
    """The same rules for the GitHub MCP tools (``mcp__github__*``), which no Bash hook sees. Create must be a
    draft and pass the env check; update with draft=false is ``gh pr ready``; merge is refused."""
    verb = next((v for v in MCP_PR_TOOLS if tool_name.endswith("__" + v)), "")
    if not verb:
        return None
    if verb == "merge_pull_request":
        return MERGE_REFUSAL
    owner, name = str(tool_input.get("owner") or ""), str(tool_input.get("repo") or "")
    repo = f"{owner}/{name}" if owner and name else ""
    where = cwd or str(lib.REPO_ROOT)
    if verb == "create_pull_request":
        if tool_input.get("draft") is not True:
            return ("Pull requests open as drafts (CLAUDE.md, Orion review). Call create_pull_request again with "
                    "draft: true. Mark it ready after you answered Orion's first review.")
        head = str(tool_input.get("head") or "").split(":", 1)[-1]
        facts = local_env_facts(where, head or "HEAD")
        if facts is None and name.lower() == "orion-sapienform":
            # The tool names this repo but the session's directory cannot answer: ask the repo itself, and
            # if that cannot answer either, it is cannot-run (an absent record never reads green).
            facts = local_env_facts(str(lib.REPO_ROOT), head or "HEAD") or {
                "sha": "", "touched": [], "error": "no checkout of this repo to read the PR's diff from", "env_root": ""}
        return env_check_refusal(facts, label="This PR", override=_override_set({}, NO_ENV_CHECK_OVERRIDE), lib=lib)
    if tool_input.get("draft") is False:
        number = str(tool_input.get("pullNumber") or tool_input.get("pull_number") or "")
        return ready_refusal(number, where=where, repo=repo, env={}, lib=lib, now=now, session_id=session_id,
                             label="update_pull_request draft=false")
    return None


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:  # noqa: BLE001
        return
    if not isinstance(payload, dict) or not _enabled():
        return
    tool_name = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input") or {}
    is_mcp = tool_name.startswith("mcp__")
    command = "" if is_mcp else str(tool_input.get("command") or "")
    if is_mcp and not any(tool_name.endswith("__" + v) for v in MCP_PR_TOOLS):
        return
    if not is_mcp and ("gh" not in command or "pr" not in command):
        return   # the cheap exit: almost every Bash call
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import orion_session_thread_lib as lib

    try:
        # The payload's cwd is where the session STARTED (often the primary checkout); the agent board knows
        # the worktree the session works in now.
        session_id = lib.session_id_from(payload)
        cwd = lib.identity(session_id).get("worktree") or str(payload.get("cwd") or "")
        now = datetime.now(timezone.utc)
        if is_mcp:
            reason = mcp_check(tool_name, tool_input if isinstance(tool_input, dict) else {}, cwd=cwd, lib=lib,
                               now=now, session_id=session_id)
        else:
            reason = check(command, cwd=cwd, lib=lib, now=now, session_id=session_id)
    except Exception as exc:  # noqa: BLE001 -- a bug in the gate never blocks work
        lib.log(f"pr_draft_gate failed err={type(exc).__name__}: {str(exc)[:200]}")
        return
    if reason:
        lib.log(f"pr_draft_gate deny tool={tool_name or 'Bash'} why={reason[:160]!r}")
        _deny(reason)
    elif _NOTES:
        sys.stdout.write(json.dumps({"hookSpecificOutput": {   # no decision: the command runs under the usual rules
            "hookEventName": "PreToolUse", "additionalContext": "\n".join(_NOTES)}}))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        pass
