#!/usr/bin/env python3
"""A pull request is finished when a merge and a git pull are all that is left (Juniper, 2026-12-25).

The work is in scripts/check_ready_to_pull.py. This file decides when to ask it and whom to tell:

  PreToolUse    gh pr ready (or the GitHub MCP tool with draft=false): refused while the pull request needs something
                outside the pull that is not live yet, or when that could not be checked.
  PostToolUse   after gh pr ready, and after a git push to a ready pull request. Runs with asyncRewake, so it waits in
                the background and wakes the session (exit 2) when:
                  - the push added a need;
                  - the pull request was merged, is not deployed, and the next pull would refuse a service. This is the
                    safety net: a PR marked ready before this hook existed, or two PRs that only break together.
  Stop          a session whose own ready PR has blockers, or that holds the job above, is stopped once for each
                (commit, set of blockers). It reads saved answers only.
  SessionStart  one short note when merged work is blocked and no live session has the job. --claim takes it.

It never applies anything, and it is not part of git pull.

One session holds the job: ~/.orion/ready_to_pull/claim.json, free again when its Claude process is gone or after an hour.
Unattended runs (claude -p, the review keep-up) are never woken, stopped or told; the refusal of gh pr ready holds for
them too. Orion's own turns are left alone completely.

It is registered in the USER settings by scripts/install_deploy_permission_gate.py and runs from the primary checkout, so a
session in an old worktree has it too, and a git pull is enough to update it.

Kill switch: ORION_READY_TO_PULL_HOOK=0. Juniper's own exception for one command, logged:
ORION_ALLOW_PR_BLOCKS_PULL=1 gh pr ready <n>. Test knobs: ORION_READY_POLL_S (60), ORION_READY_WATCH_S (43000).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "hooks")]
CHECKER = SCRIPTS / "check_ready_to_pull.py"
OVERRIDE = "ORION_ALLOW_PR_BLOCKS_PULL"
CHECK_TIMEOUT_S = 280      # over the checker's own 240 s limit, under the 300 s this hook is registered with
CLAIM_S = 3600


def unattended(env=os.environ) -> bool:
    return env.get("CLAUDE_CODE_ENTRYPOINT", "").startswith("sdk") or env.get("ORION_REVIEW_KEEPUP_RUN") == "1"


def _lib():
    import orion_session_thread_lib as lib
    return lib


def _rtp():
    import check_ready_to_pull as rtp
    return rtp


def run_check(*args: str) -> dict:
    """The checker's answer. Whatever goes wrong is "unknown", never "ready"."""
    try:
        r = subprocess.run([sys.executable, str(CHECKER), "--json", *args], capture_output=True, text=True, timeout=CHECK_TIMEOUT_S)
        found = json.loads(r.stdout)
        if found.get("verdict") in ("ready", "blocked", "unknown"):
            return found
        why = "it gave no verdict"
    except subprocess.TimeoutExpired:
        why = "it took too long"
    except (OSError, ValueError, AttributeError) as exc:
        why = f"{type(exc).__name__}: {exc}"
    return {"verdict": "unknown", "blockers": [], "already_on_main": [], "unknown": [f"the check did not run: {why}"], "main": ""}


def ours(where: str) -> bool:
    """Is this folder a checkout of the repo this hook belongs to?"""
    rtp = _rtp()
    common = rtp.git(Path(where), "rev-parse", "--path-format=absolute", "--git-common-dir", timeout=5)
    return bool(common) and common == rtp.git(SCRIPTS, "rev-parse", "--path-format=absolute", "--git-common-dir", timeout=5)


def ready_calls(payload: dict, where: str) -> list[dict]:
    """[{target, repo, where, waived}] for each "mark it ready" in this tool call."""
    import pr_draft_gate as draft
    given = payload.get("tool_input") or {}
    if str(payload.get("tool_name") or "").startswith("mcp__"):
        if not str(payload["tool_name"]).endswith("__update_pull_request") or given.get("draft") is not False:
            return []
        repo = f"{given.get('owner')}/{given.get('repo')}" if given.get("owner") and given.get("repo") else ""
        return [{"target": str(given.get("pullNumber") or given.get("pull_number") or ""), "repo": repo, "where": where, "waived": False}]
    try:
        found = draft.gh_pr_commands(str(given.get("command") or ""))
    except ValueError:
        return []
    return [{"target": draft.ready_target(c["args"]), "repo": c["repo"], "where": str(Path(where) / os.path.expanduser(c["cd"])),
             "waived": OVERRIDE in c["env"] and c["env"][OVERRIDE] == "1"}
            for c in found if c["verb"] == "ready" and "--undo" not in c["args"] and not draft._is_help(c["args"])]


def is_this_repo(call: dict) -> bool:
    return call["repo"].split("/")[-1].lower() == "orion-sapienform" if call["repo"] else ours(call["where"])


# ---- who owns which pull request, and who has the job of clearing main

def _owner_file(pr: int) -> Path:
    return _rtp().state_dir() / f"owner-{int(pr)}.json"


def _json(path: Path) -> dict:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def owned(session: str) -> list[dict]:
    rows = [_json(p) for p in sorted(_rtp().state_dir().glob("owner-*.json"))]
    return [r for r in rows if session and r.get("session_id") == session]


def claude_pid() -> int:
    """The Claude process this hook runs under, or 0."""
    pid = os.getpid()
    while pid > 1:
        try:
            if Path(f"/proc/{pid}/comm").read_text().strip() == "claude":
                return pid
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return 0
    return 0


def holder() -> str:
    """The live session that has the job, or ""."""
    c = _json(_rtp().state_dir() / "claim.json")
    gone = c.get("pid") and not Path(f"/proc/{c['pid']}").exists()
    return "" if gone or float(c.get("until") or 0) < time.time() else str(c.get("session_id") or "")


def claim(session: str) -> bool:
    rtp = _rtp()
    rtp.state_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(rtp.state_dir() / "claim.lock", "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not session or holder() not in ("", session):
            return False
        rtp.save(rtp.state_dir() / "claim.json", {"session_id": session, "pid": claude_pid(), "until": time.time() + CLAIM_S})
        return True


def release(session: str) -> None:
    if holder() == session:
        (_rtp().state_dir() / "claim.json").unlink(missing_ok=True)


# ---- the words

def refusal(v: dict, pr: int) -> str:
    rtp = _rtp()
    end = (f"\nThen run gh pr ready {pr} again. A merge and Juniper's git pull must be all that is left.\n"
           f"Look yourself: python3 scripts/check_ready_to_pull.py --pr {pr}\n"
           f"Override (Juniper's call, logged): {OVERRIDE}=1 gh pr ready {pr}")
    if v["verdict"] == "unknown":
        return (f"PR #{pr} stays a draft: could not check whether Juniper's next git pull would deploy it. "
                + " ".join(v["unknown"]) + end)
    more = "".join(f"\nNot checked: {u}" for u in v["unknown"])
    return (f"PR #{pr} stays a draft: it needs {len(v['blockers'])} thing(s) that git pull will not do, and they are not live yet.\n"
            + rtp.listed(v["blockers"]) + more + "\nApply what you may. For each write to the live database, get Juniper's yes now, "
            "not after the merge." + end)


def push_text(v: dict, pr: int) -> str:
    what = _rtp().listed(v["blockers"]) if v["blockers"] else "It could not be checked: " + " ".join(v["unknown"])
    return (f"Your push to PR #{pr} added something that git pull will not do, and the PR is already marked ready.\n{what}\n"
            f"Put it back to draft now: gh pr ready {pr} --undo. Make the missing things live (Juniper's yes for each live write), "
            f"then run gh pr ready {pr} again.")


def merged_text(v: dict) -> str:
    what = _rtp().listed(v["blockers"]) if v["blockers"] else "It could not be checked: " + " ".join(v["unknown"])
    return (f"Merged work is waiting for Juniper's git pull, and the pull would not deploy all of it (main {v['main'][:12]}).\n{what}\n"
            "You have this job for every merged pull request, not only your own; no other session is on it. Apply what you may. "
            "Bring Juniper the prompts for what needs her yes, now. Then run python3 scripts/check_ready_to_pull.py --fresh on the "
            "newest main, and when it says READY tell her: \"ready to pull at <sha>\". Do not pull yourself.")


# ---- the events

def gate(payload: dict, where: str) -> dict | None:
    calls = [c for c in ready_calls(payload, where) if is_this_repo(c)]
    said = []
    for c in calls:
        pr = _lib().pr_info(c["target"], cwd=c["where"], timeout=10.0, repo=c["repo"])
        if c["waived"] or os.environ.get(OVERRIDE) == "1":
            _lib().log(f"ready_to_pull override target={c['target']!r} session={payload.get('session_id')}")
            continue
        if not pr or not pr.get("headRefOid"):
            why = f"Could not check: GitHub did not say which commit PR {c['target'] or 'of this branch'} is at. Try again."
            return {"permissionDecision": "deny", "permissionDecisionReason": why}
        if pr.get("isCrossRepository"):
            why = f"PR #{pr['number']} comes from a fork. The check runs the branch's own code, so it does not run a stranger's."
            return {"permissionDecision": "deny", "permissionDecisionReason": f"{why} Override (Juniper's call): {OVERRIDE}=1 gh pr ready {pr['number']}"}
        v = run_check("--pr", str(pr["number"]), "--head", str(pr["headRefOid"]))
        _lib().log(f"ready_to_pull gate pr={pr['number']} verdict={v['verdict']} blockers={[b['id'] for b in v['blockers']]}")
        if v["verdict"] != "ready":
            return {"permissionDecision": "deny", "permissionDecisionReason": refusal(v, int(pr["number"]))}
        if v["already_on_main"]:
            said.append(f"PR #{pr['number']} adds no blocker. But the next pull is blocked by work that is already on main:\n"
                        + _rtp().listed(v["already_on_main"]))
    return {"additionalContext": "\n".join(said)} if said else None


def pushes(command: str, where: str) -> list[str]:
    """The folder of each git push in this command."""
    import pr_draft_gate as draft
    out, cwd = [], where
    try:
        for words in draft.simple_commands(command):
            if words[0] == "cd" and len(words) > 1:
                cwd = str(Path(cwd) / os.path.expanduser(words[1]))
            elif "push" in words and any(Path(w).name == "git" for w in words[:words.index("push")]) and "--dry-run" not in words:
                at = words.index("-C") + 1 if "-C" in words else 0
                out.append(str(Path(cwd) / os.path.expanduser(words[at])) if 0 < at < len(words) else cwd)
    except ValueError:
        pass
    return out


def after_tool(payload: dict, where: str, session: str) -> tuple[int, str]:
    rtp, lib = _rtp(), _lib()
    command = str((payload.get("tool_input") or {}).get("command") or "")
    asked = [(c["target"], c["where"], c["repo"], c["waived"], False) for c in ready_calls(payload, where) if is_this_repo(c)]
    asked += [("", folder, "", False, True) for folder in pushes(command, where) if ours(folder)]
    mine: list[int] = []
    for target, folder, repo, waived, is_push in asked:
        pr = lib.pr_info(target, cwd=folder, timeout=10.0, repo=repo)
        if not pr or pr.get("isDraft") or pr.get("isCrossRepository") or pr.get("state", "OPEN") != "OPEN":
            continue
        number = int(pr["number"])
        # GitHub can name the old commit for a moment after a push. The push itself moved this ref. After gh pr ready
        # the ref can be the older one, so then GitHub's answer counts.
        pushed = is_push and rtp.git(SCRIPTS, "rev-parse", "-q", "--verify", f"refs/remotes/origin/{pr.get('headRefName')}^{{commit}}")
        head = pushed or str(pr.get("headRefOid") or "")
        rtp.state_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
        rtp.save(_owner_file(number), {"pr": number, "session_id": session, "head": head, "waived": head if waived else ""})
        mine.append(number)
        last = rtp.read_verdict(str(number))
        if waived or last.get("head") == head and last.get("verdict") == "ready":
            continue
        v = run_check("--pr", str(number), "--head", head)
        lib.log(f"ready_to_pull after pr={number} verdict={v['verdict']} blockers={[b['id'] for b in v['blockers']]}")
        if v["verdict"] != "ready":
            return 2, push_text(v, number)
    return watch(mine, session) if mine else (0, "")


def watch(prs: list[int], session: str) -> tuple[int, str]:
    """Wait for the merge of these pull requests, then ask once whether all merged work would deploy."""
    rtp = _rtp()
    primary = rtp.primary_root(SCRIPTS)
    poll, end = float(os.environ.get("ORION_READY_POLL_S") or 60), time.monotonic() + float(os.environ.get("ORION_READY_WATCH_S") or 43000)
    locks = {}
    for pr in prs:
        lock = open(rtp.state_dir() / f"watch-{pr}.lock", "w", encoding="utf-8")  # noqa: SIM115 -- held for the process's life
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks[pr] = lock
        except OSError:
            lock.close()                # another waiter follows this one
    unknown = 0
    while locks and time.monotonic() < end:
        # One fetch a minute for all waiting sessions together. Reads the commit graph, asks GitHub nothing.
        stamp = rtp.state_dir() / "fetch.stamp"
        if not stamp.exists() or time.time() - stamp.stat().st_mtime >= poll:
            stamp.touch()
            rtp.git(primary, "fetch", "-q", "--no-write-fetch-head", "origin", "main")
        live, _failed = rtp.deployed(primary)
        waiting = False
        for pr in list(locks):
            row = _json(_owner_file(pr))
            head = str(row.get("head") or "")
            if row.get("session_id") != session or (head and rtp.git(primary, "merge-base", "--is-ancestor", head, live) is not None):
                locks.pop(pr).close()   # deployed, or another session took it over
                if row.get("session_id") == session:
                    _owner_file(pr).unlink(missing_ok=True)
            elif head and rtp.git(primary, "merge-base", "--is-ancestor", head, "origin/main") is not None:
                waiting = True
        if waiting and claim(session):
            v = run_check()
            unknown += v["verdict"] == "unknown"
            if v["verdict"] == "ready":
                release(session)
                for pr in list(locks):
                    if rtp.git(primary, "merge-base", "--is-ancestor", str(_json(_owner_file(pr)).get("head")), "origin/main") is not None:
                        locks.pop(pr).close()
                        _owner_file(pr).unlink(missing_ok=True)
                continue
            if v["verdict"] == "blocked" or unknown >= 3:
                _lib().log(f"ready_to_pull woke session={session} verdict={v['verdict']}")
                return 2, merged_text(v)
        time.sleep(poll)
    return 0, ""


def stop(payload: dict, session: str) -> dict | None:
    if payload.get("stop_hook_active") or not session:
        return None
    rtp = _rtp()
    primary = rtp.primary_root(SCRIPTS)
    found: list[tuple[str, str]] = []
    for row in owned(session):
        v = rtp.read_verdict(str(row["pr"]))
        if row.get("waived") != row.get("head") == v.get("head") and v.get("blockers") and rtp.git(
                primary, "merge-base", "--is-ancestor", str(row["head"]), "origin/main", timeout=3) is None:
            found.append((f"pr-{row['pr']}:{row['head']}:" + ",".join(sorted(b["id"] for b in v["blockers"])),
                          f"PR #{row['pr']} is marked ready, but git pull would not deploy it:\n{rtp.listed(v['blockers'])}"))
    if holder() == session:
        v, now = rtp.read_verdict(), rtp.git(primary, "rev-parse", "origin/main", timeout=3) or ""
        done = v.get("main") and rtp.git(primary, "merge-base", "--is-ancestor", v["main"], rtp.deployed(primary)[0], timeout=3) is not None
        if done or v.get("verdict") == "ready" and v.get("main") == now:
            release(session)
        elif v:
            claim(session)                 # still at work: the hour starts again
            what = rtp.listed(v["blockers"]) if v["blockers"] else "- not checked: " + " ".join(v.get("unknown") or ["main moved since the last check"])
            found.append((f"main:{now}:" + ",".join(sorted(b["id"] for b in v["blockers"])),
                          f"you have the job of clearing the next pull, and main {now[:12]} is not ready:\n{what}"))
    told_file = rtp.state_dir() / f"told-{re.sub(r'[^A-Za-z0-9-]', '', session)}.json"
    told = _json(told_file).get("told") or []
    new = [(k, t) for k, t in found if k not in told]
    if not new:
        return None
    rtp.save(told_file, {"told": [*told, *(k for k, _ in new)][-50:]})
    return {"decision": "block", "reason": "Not finished: " + "\nAlso: ".join(t for _, t in new)
            + "\nEither fix it now and run python3 scripts/check_ready_to_pull.py again, or tell Juniper exactly which yes you "
            "are waiting for: name each command. This is said once for this commit and these blockers."}


def session_start() -> str:
    rtp = _rtp()
    primary = rtp.primary_root(SCRIPTS)
    live, main = rtp.deployed(primary)[0], rtp.git(primary, "rev-parse", "origin/main", timeout=3)
    if not main or not live or live == main:
        return ""
    v = rtp.read_verdict()
    if v.get("main") != main or v.get("deployed") != live:
        stamp = rtp.state_dir() / "start-check.stamp"       # many sessions can start at once
        if not stamp.exists() or time.time() - stamp.stat().st_mtime > 600:
            stamp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            stamp.touch()
            subprocess.Popen([sys.executable, str(CHECKER)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        return "Merged work waits for Juniper's git pull and was not checked yet. python3 scripts/check_ready_to_pull.py says whether it would all deploy."
    if v.get("verdict") == "ready":
        return ""
    what = rtp.listed(v["blockers"]) if v["blockers"] else "It could not be checked: " + " ".join(v["unknown"])
    who = holder()
    end = (f"Session {who} is on it." if who else "No live session is on it. If Juniper wants it done here, take it: "
           f"python3 {Path(__file__).resolve()} --claim")
    return f"Juniper's next git pull would not deploy everything (main {main[:12]}):\n{what}\n{end}"


def main() -> int:
    if os.environ.get("ORION_READY_TO_PULL_HOOK", "1").strip().lower() in ("0", "false", "off", "no") or os.environ.get("ORION_FCC_SUBPROCESS"):
        return 0
    if "--claim" in sys.argv:
        session = os.environ.get("CLAUDE_CODE_SESSION_ID", "")
        if claim(session):
            print("The job is yours. Start with: python3 scripts/check_ready_to_pull.py --fresh")
            return 0
        print(f"Not taken: {'session ' + holder() + ' has it' if holder() else 'no CLAUDE_CODE_SESSION_ID here'}")
        return 1
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        return 0
    if not isinstance(payload, dict):
        return 0
    event, given = payload.get("hook_event_name"), payload.get("tool_input") or {}
    if event in ("PreToolUse", "PostToolUse"):
        # The cheap way out: almost every call.
        command = str(given.get("command") or "")
        ready = "gh" in command and "ready" in command or given.get("draft") is False
        if not (ready or event == "PostToolUse" and "push" in command):
            return 0
    elif event not in ("Stop", "SessionStart"):
        return 0
    if event != "PreToolUse" and unattended():
        return 0
    try:
        session = str(payload.get("session_id") or os.environ.get("CLAUDE_CODE_SESSION_ID") or "")
        where = str(payload.get("cwd") or os.getcwd())
        if event in ("Stop", "SessionStart"):
            if not ours(where):
                return 0
            if event == "Stop":
                out = stop(payload, session)
            else:
                said = session_start()
                out = {"hookSpecificOutput": {"hookEventName": event, "additionalContext": said}} if said else None
        else:
            if ours(where):       # the session may have moved to a worktree since it started; the agent board knows
                moved = _lib().identity(session).get("worktree")
                where = moved if moved and ours(moved) else where
            if event == "PostToolUse":
                code, said = after_tool(payload, where, session)
                sys.stderr.write(said)
                return code
            found = gate(payload, where)
            out = {"hookSpecificOutput": {"hookEventName": event, **found}} if found else None
    except Exception as exc:  # noqa: BLE001
        said = f"the ready-to-pull hook failed: {type(exc).__name__}: {' '.join(str(exc).split())[:200]}"
        if event == "PreToolUse":     # not checked is not ready
            out = {"hookSpecificOutput": {"hookEventName": event, "permissionDecision": "deny", "permissionDecisionReason":
                   f"Could not check whether the next git pull would deploy this pull request: {said}. "
                   f"Override (Juniper's call): {OVERRIDE}=1 gh pr ready <n>"}}
        elif event == "PostToolUse":
            return 0
        else:
            out = {"systemMessage": said}
    if out:
        print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
