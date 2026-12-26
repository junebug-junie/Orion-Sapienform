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

Each refusal, question, waiver and wake is one line in logs/orion-ready-to-pull.log of the primary checkout, which Orion can
read. Kill switch, in the session's own environment: ORION_READY_TO_PULL_HOOK=0. Juniper's own exception for one command:
ORION_ALLOW_PR_BLOCKS_PULL=1 gh pr ready <n>. The variable approves nothing. It puts the blockers to her as a yes/no question. Test knobs: ORION_READY_POLL_S (60), ORION_READY_WATCH_S (43000).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "hooks")]
CHECKER = SCRIPTS / "check_ready_to_pull.py"
OVERRIDE = "ORION_ALLOW_PR_BLOCKS_PULL"
HOOK_S = 285          # the whole refusal, under the 300 s this hook is registered with: past that the command would run
SPARE_S = 25          # what the checker may need after its own limit, to clean up
CLAIM_S = 3600
GRAPHQL = "markPullRequestReadyForReview"


def unattended(env=os.environ) -> bool:
    return env.get("CLAUDE_CODE_ENTRYPOINT", "").startswith("sdk") or env.get("ORION_REVIEW_KEEPUP_RUN") == "1"


def _lib():
    import orion_session_thread_lib as lib
    return lib


def _rtp():
    import check_ready_to_pull as rtp
    return rtp


def run_check(*args: str, seconds: float = HOOK_S - SPARE_S) -> dict:
    """The checker's answer. Whatever goes wrong is "unknown", never "ready"."""
    try:
        if seconds < SPARE_S + 5:
            raise subprocess.TimeoutExpired("check", seconds)
        r = subprocess.run([sys.executable, str(CHECKER), "--json", "--limit", str(seconds - SPARE_S), *args], capture_output=True,
                           text=True, timeout=seconds)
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
    if common is None and any((p / ".git").exists() for p in (Path(where), *Path(where).parents)):
        raise RuntimeError(f"git did not answer in {where}")       # not the same as "another repo"
    return bool(common) and common == rtp.git(SCRIPTS, "rev-parse", "--path-format=absolute", "--git-common-dir", timeout=5)


def commands(text: str, where: str, depth: int = 0, given: dict[str, str] | None = None) -> list[tuple[dict, list[str], str]]:
    """(leading assignments, words, folder) of each gh, git or cd-moved command in this text. It looks through wrappers
    (timeout, env), shell words (do, then) and bash -c. A folder it cannot work out is the session's own: better one check
    too many than none."""
    import pr_draft_gate as draft
    from deploy_permission_gate import KEYWORDS, SHELLS, WRAPPERS, Unclosed, parse
    out: list[tuple[dict, list[str], str]] = []
    known = dict(given or {})                                # what was assigned before, for $(...) and bash -c
    cwd = where
    try:
        stmts = [(s.words, s.subs, s.bodies) for s in parse(text)]
    except Unclosed:         # an apostrophe in a heredoc inside "$(...)" confuses it: then without what is inside quotes
        stmts = [(words, [], []) for words in draft.simple_commands(text)]

    def fill(word: str) -> str:
        return re.sub(r"\$\{?(\w+)\}?", lambda m: known.get(m[1], os.environ.get(m[1], m[0])), word)
    for words, subs, bodies in stmts:
        for sub in subs if depth < 3 else []:           # $(...) and backticks, inside double quotes too
            out += commands(sub, cwd, depth + 1, known)
        env: dict[str, str] = {}
        wrapped = False
        while words:
            name = Path(words[0]).name
            if draft._ASSIGN_RE.match(words[0]):
                key, value = words[0].split("=", 1)
                env[key] = fill(value)
            elif name in WRAPPERS:
                wrapped = True
            elif name not in KEYWORDS and (not wrapped or name in SHELLS or name in ("gh", "gh.real", "gh_bot.sh", "git")):
                break
            words = words[1:]
        if not words:
            known |= env
        elif words[0] == "cd":
            to = Path(cwd) / os.path.expanduser(fill(words[1])) if len(words) > 1 else Path.home()
            cwd = str(to) if to.is_dir() else cwd
        elif words[0] == "eval" and depth < 3:
            out += [({**env, **e}, w, folder) for e, w, folder in commands(" ".join(words[1:]), cwd, depth + 1, known)]
        elif Path(words[0]).name in SHELLS and depth < 3:
            at = next((i for i, w in enumerate(words) if re.fullmatch(r"-\w*c", w)), len(words))
            for inner in words[at + 1:at + 2] or bodies:                    # bash -c "...", or bash <<EOF
                out += [({**env, **e}, w, folder) for e, w, folder in commands(inner, cwd, depth + 1, known)]
        else:
            out.append((env, [fill(w) for w in words], cwd))
    return out


def ready_calls(payload: dict, where: str) -> list[dict]:
    """[{target, repo, where, waived, undo}] for each "mark it ready" (or back to draft) in this tool call."""
    import pr_draft_gate as draft
    given = payload.get("tool_input") or {}
    if str(payload.get("tool_name") or "").endswith("__update_pull_request"):
        if not isinstance(given.get("draft"), bool):
            return []
        repo = f"{given.get('owner')}/{given.get('repo')}" if given.get("owner") and given.get("repo") else ""
        return [{"target": str(given.get("pullNumber") or given.get("pull_number") or ""), "repo": repo, "where": where,
                 "waived": False, "undo": given["draft"]}]
    from deploy_permission_gate import command_text       # the other tools that run shell text, too
    return [{"target": draft.ready_target(c["args"]), "repo": c["repo"], "where": folder, "waived": env.get(OVERRIDE) == "1",
             "undo": "--undo" in c["args"]}
            for env, words, folder in commands(command_text(payload), where)
            for c in draft.gh_pr_commands(shlex.join(words)) if c["verb"] == "ready" and not draft._is_help(c["args"])]


def is_this_repo(call: dict) -> bool:
    return call["repo"].split("/")[-1].lower() == "orion-sapienform" if call["repo"] else ours(call["where"])


# ---- who owns which pull request, and who has the job of clearing main

def _owner_file(pr: int) -> Path:
    return _rtp().state_dir() / f"owner-{int(pr)}.json"


def _asked_file(pr: int) -> Path:
    return _rtp().state_dir() / f"asked-{int(pr)}.json"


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


def claim(session: str, pid: int = 0, **more) -> bool:
    rtp = _rtp()
    rtp.state_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(rtp.state_dir() / "claim.lock", "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not session or holder() not in ("", session):
            return False
        old = _json(rtp.state_dir() / "claim.json")
        rtp.save(rtp.state_dir() / "claim.json", {**(old if old.get("session_id") == session else {}), "session_id": session,
                                                  "pid": pid or claude_pid(), "until": time.time() + CLAIM_S, **more})
        return True


def release(session: str) -> None:
    if holder() == session:
        (_rtp().state_dir() / "claim.json").unlink(missing_ok=True)


# ---- the words

def refusal(v: dict, pr: int) -> str:
    rtp = _rtp()
    end = (f"\nThen run gh pr ready {pr} again. A merge and Juniper's git pull must be all that is left.\n"
           f"Look yourself: python3 scripts/check_ready_to_pull.py --pr {pr}\n"
           f"If it cannot wait, Juniper can decide: {OVERRIDE}=1 gh pr ready {pr} asks her, with this list.")
    if v["verdict"] == "unknown":
        return (f"COULD NOT CHECK PR #{pr}, so it stays a draft. The check itself is stuck; this does not say that the pull request "
                "is wrong. Cause: " + " ".join(v["unknown"]) + end)
    more = "".join(f"\nNot checked: {u}" for u in v["unknown"])
    count = len({b["what"] for b in v["blockers"]})
    return (f"BLOCKED: PR #{pr} stays a draft. It needs {count} thing(s) that git pull will not do and that are not live yet.\n"
            + rtp.listed(v["blockers"]) + more + "\nApply what you may. For each write to the live database, get Juniper's yes now, "
            "not after the merge." + end)


def push_text(v: dict, pr: int) -> str:
    if not v["blockers"]:
        return (f"COULD NOT CHECK PR #{pr} after your last command, and it is marked ready. This does not say that it is wrong. Cause: "
                + " ".join(v["unknown"]) + f"\nRun python3 scripts/check_ready_to_pull.py --pr {pr} until it can tell.")
    what = _rtp().listed(v["blockers"])
    return (f"Your push to PR #{pr} added something that git pull will not do, and the PR is already marked ready.\n{what}\n"
            f"Put it back to draft now: gh pr ready {pr} --undo. Make the missing things live (Juniper's yes for each live write), "
            f"then run gh pr ready {pr} again.")


def merged_text(v: dict) -> str:
    reads_only = all(b["service"] == "Orion's read access" for b in v["blockers"])
    would = ("something that belongs to it is not live yet" if reads_only else "the pull would not deploy all of it") if v["blockers"] else "whether the pull would deploy all of it COULD NOT BE CHECKED"
    what = _rtp().listed(v["blockers"]) if v["blockers"] else "Cause: " + " ".join(v["unknown"])
    if behind := _rtp().finish_text(v):
        return ("The last deploy did not start all of the merged work.\n" + (what + "\n" if v["blockers"] or v["unknown"] else "") + behind + "\n"
                "You have this job; no other session is on it. Apply what you may, and bring Juniper the prompts for the rest, now.")
    return (f"Merged work is waiting for Juniper's git pull, and {would} (main {v['main'][:12]}).\n{what}\n"
            "You have this job for every merged pull request, not only your own; no other session is on it. Apply what you may. "
            "Bring Juniper the prompts for what needs her yes, now. Then run python3 scripts/check_ready_to_pull.py --fresh on the "
            "newest main, and when it says READY tell her: \"ready to pull at <sha>\". Do not pull yourself.")


# ---- the events

UNWRITTEN: list[str] = []       # what the log for Orion did not get. main() adds it to whatever is said.


def note(event: str, v: dict, session: str, **fields) -> None:
    rtp = _rtp()
    trouble = rtp.record(rtp.primary_root(SCRIPTS), event, **fields, main=str(v.get("main") or "")[:12], verdict=v["verdict"],
               blockers=[b["id"] for b in v["blockers"]], cause=" ".join(v["unknown"])[:300], session=session)
    if trouble and trouble not in UNWRITTEN:
        UNWRITTEN.append(trouble)


def gate(payload: dict, where: str) -> dict | None:
    end = time.monotonic() + HOOK_S - 5
    session = str(payload.get("session_id") or "")
    said, asks = [], []
    from deploy_permission_gate import command_text
    if GRAPHQL in (text := command_text(payload)) and ours(where) and any(
            {"gh", "api"} <= {Path(w).name for w in words} for _e, words, _f in commands(text, where)):
        return {"permissionDecision": "deny", "permissionDecisionReason": "Not run. Use gh pr ready <n>: this way round it is not checked."}
    for c in ready_calls(payload, where):
        if c["undo"] or not is_this_repo(c):
            continue
        pr = _lib().pr_info(c["target"], cwd=c["where"], timeout=10.0, repo=c["repo"])
        number, head = int((pr or {}).get("number") or 0), str((pr or {}).get("headRefOid") or "")
        stuck = {"verdict": "unknown", "blockers": [], "already_on_main": [], "main": ""}
        if not number or not head:
            v = {**stuck, "unknown": [f"GitHub did not say which commit PR {c['target'] or 'of this branch'} is at. Try again."]}
            note("refused", v, session, pr=c["target"], head="")
            return {"permissionDecision": "deny", "permissionDecisionReason": "COULD NOT CHECK. " + v["unknown"][0]}
        if pr.get("isCrossRepository"):
            v = {**stuck, "unknown": ["it comes from a fork, and a stranger's files are not read next to the live settings."]}
        else:       # always a new look: an answer from before cannot know what changed in the database since
            v = run_check("--fresh", "--pr", str(number), "--head", head, seconds=end - time.monotonic())
        if v["verdict"] == "ready":
            if v["already_on_main"]:
                said.append(f"PR #{number} adds no blocker. But the next pull is blocked by work that is already on main:\n"
                            + _rtp().listed(v["already_on_main"]))
            said += [f"PR #{number}: {n}" for n in v.get("notes") or [] if n.startswith(("after the merge", "after the pull", "the pull will not apply", "this pull request changes the deploy's own"))]
            continue
        # Only Juniper waives, at a prompt, with the blockers in front of her. The variable alone proves nothing.
        if c["waived"] and not unattended() and payload.get("permission_mode") != "bypassPermissions":
            note("asked", v, session, pr=number, head=head)
            _rtp().save(_asked_file(number), {"session_id": session, "head": head, "call": payload.get("tool_use_id")})
            what = ("your next git pull would not deploy all of it:\n" + _rtp().listed(v["blockers"]) if v["blockers"]
                    else "it could not be checked: " + " ".join(v["unknown"]))
            asks.append(f"Claude wants to mark PR #{number} ready ({head[:12]}), although {what}")
            continue
        note("refused", v, session, pr=number, head=head)
        nobody = "\nNobody can answer a question in this session, so it was not put to Juniper." if c["waived"] else ""
        return {"permissionDecision": "deny", "permissionDecisionReason": refusal(v, number) + nobody}
    if asks:
        return {"permissionDecision": "ask", "permissionDecisionReason": "\n".join(asks) + "\nYes marks it ready anyway. No changes nothing."}
    return {"additionalContext": "\n".join(said)} if said else None


def pushes(command: str, where: str) -> list[str]:
    """The folder of each git push in this command."""
    out = []
    for _env, words, folder in commands(command, where):
        if Path(words[0]).name == "git" and "push" in words and not {"--dry-run", "-n", "--help", "-h"} & set(words):
            at = words.index("-C") + 1 if "-C" in words[:words.index("push")] else 0
            out.append(str(Path(folder) / os.path.expanduser(words[at])) if at else folder)
    return out


def after_tool(payload: dict, where: str, session: str) -> tuple[int, str]:
    rtp, lib = _rtp(), _lib()
    from deploy_permission_gate import command_text
    command = command_text(payload)
    calls = [c for c in ready_calls(payload, where) if is_this_repo(c)]
    for c in calls:
        if c["undo"] and (pr := lib.pr_info(c["target"], cwd=c["where"], timeout=10.0, repo=c["repo"])):
            _owner_file(pr["number"]).unlink(missing_ok=True)         # a draft again: Stop has nothing to say about it
    asked = [(c["target"], c["where"], c["repo"], c["waived"], False) for c in calls if not c["undo"]]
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
        if last.get("head") == head and last.get("verdict") == "ready":
            continue
        # It ran after the question about this very call, so she said yes. Without a question (the hook was stopped, say)
        # the variable is nobody's yes, and the pull request is treated like any other.
        put = _json(_asked_file(number))
        if waived and (put.get("session_id"), put.get("head"), put.get("call")) != (session, head, payload.get("tool_use_id")):
            note("ran_without_question", {"verdict": "unknown", "blockers": [], "unknown": ["Juniper was not asked"]}, session, pr=number, head=head)
            rtp.save(_owner_file(number), {"pr": number, "session_id": session, "head": head, "waived": ""})
            waived = False
        if waived:
            note("waived", last if last.get("head") == head else {"verdict": "unknown", "blockers": [], "unknown": ["not checked"]},
                 session, pr=number, head=head)
            continue
        v = run_check("--pr", str(number), "--head", head)
        if v["verdict"] != "ready":
            note("woken_by_push", v, session, pr=number, head=head)
            return 2, push_text(v, number)
    return watch(mine, session) if mine else (0, "")


def watch(prs: list[int], session: str) -> tuple[int, str]:
    """Wait for the merge of these pull requests, then ask once whether all merged work would deploy."""
    rtp, lib = _rtp(), _lib()
    primary = rtp.primary_root(SCRIPTS)
    poll, end = float(os.environ.get("ORION_READY_POLL_S") or 60), time.monotonic() + float(os.environ.get("ORION_READY_WATCH_S") or 43000)
    me = claude_pid()
    locks: dict[int, object] = {}
    want, try_until = set(prs), time.monotonic() + 2.5 * poll
    unknown, turn, seen, merged = 0, 0, None, []

    def ended(why: str) -> tuple[int, str]:
        note("wait_ended", {"verdict": "unknown", "blockers": [], "unknown": [why + (
            f"; merged by then, but another session had the job, this one was told already, or the check could not tell: {merged}" if merged else ", and no merge was seen")]},
             session, prs=sorted(want))
        return 0, ""
    while want and time.monotonic() < end:
        if me and not Path(f"/proc/{me}").exists():
            return ended("the session has ended")            # it can take no job
        # One waiter follows a pull request. One that another session had until now lets go within a turn.
        for pr in sorted(want - set(locks)):
            lock = open(rtp.state_dir() / f"watch-{pr}.lock", "w", encoding="utf-8")  # noqa: SIM115 -- held for the process's life
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locks[pr] = lock
            except OSError:
                lock.close()
                if time.monotonic() > try_until:
                    want.discard(pr)

        def drop(pr: int) -> None:
            want.discard(pr)
            locks.pop(pr).close()
        # One fetch a minute for all waiting sessions together. Asks GitHub nothing, except every half hour whether a
        # pull request was closed.
        stamp = rtp.state_dir() / "fetch.stamp"
        if not stamp.exists() or time.time() - stamp.stat().st_mtime >= poll:
            stamp.touch()
            rtp.git(primary, "fetch", "-q", "--no-write-fetch-head", "origin", "main")
        turn += 1
        if turn % int(os.environ.get("ORION_READY_CLOSED_TURNS") or 30) == 0:
            for pr in list(locks):
                if (lib.pr_info(str(pr), cwd=primary, timeout=10.0) or {}).get("state") == "CLOSED":
                    _owner_file(pr).unlink(missing_ok=True)
                    drop(pr)
                    note("wait_ended", {"verdict": "unknown", "blockers": [], "unknown": ["closed, not merged"]}, session, prs=[pr])
                    if rows := run_check("--fresh").get("left_over"):
                        return 2, f"PR #{pr} was closed, not merged.\n{rtp.left_text(rows)}"
        main_now, (live, behind) = rtp.git(primary, "rev-parse", "origin/main"), rtp.deployed(primary)
        rows = {pr: _json(_owner_file(pr)) for pr in locks}
        if seen != (main_now, live, behind, rows):  # otherwise nothing can have changed
            seen, merged = (main_now, live, behind, rows), []
            for pr, row in rows.items():
                head = str(row.get("head") or "")
                if row.get("session_id") != session or not head:
                    drop(pr)                # another session took it over, or it is a draft again
                elif not behind and rtp.git(primary, "merge-base", "--is-ancestor", head, live) is not None:
                    drop(pr)                # deployed
                    _owner_file(pr).unlink(missing_ok=True)
                elif rtp.git(primary, "merge-base", "--is-ancestor", head, "origin/main") is not None:
                    merged.append(pr)
        # One session is woken once for one state of main, however many of its pull requests are in it.
        if merged and _json(rtp.state_dir() / "claim.json").get("woke") != [session, main_now] and claim(session, me):
            v = run_check()
            busy = rtp.deploying()          # Juniper pulled just now: what it leaves behind is known when it is over
            unknown += v["verdict"] == "unknown" and not busy
            if v["verdict"] == "ready" and not v.get("left_behind"):
                release(session)
                for pr in merged:
                    drop(pr)
                    _owner_file(pr).unlink(missing_ok=True)
                merged, seen = [], None
                continue
            if not busy and (v["verdict"] == "blocked" or v.get("left_behind") or unknown >= 3):
                claim(session, me, woke=[session, v.get("main") or main_now])
                note("woken_by_merge", v, session, prs=merged)
                return 2, merged_text(v)
        time.sleep(poll)
    return ended("the waiting time is over") if want else (0, "")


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
        live, behind = rtp.deployed(primary)
        done = not behind and v.get("main") and rtp.git(primary, "merge-base", "--is-ancestor", v["main"], live, timeout=3) is not None
        fresh = v.get("key") == rtp.key_of(primary)
        if done or fresh and v["verdict"] == "ready" and not v.get("left_behind"):
            release(session)
        elif v and not rtp.deploying():
            claim(session)                 # still at work: the hour starts again
            what = rtp.listed(v["blockers"]) if v["blockers"] else "- not checked: " + " ".join(v.get("unknown") or ["main or the deploy moved since the last check"])
            finish = rtp.finish_text(v) if fresh else ""       # an old answer can name services that run by now
            what = "\n".join(filter(None, [what if v["blockers"] or v.get("unknown") or not finish else "", finish]))
            found.append((f"main:{now}:" + ",".join(sorted(b["id"] for b in v["blockers"])) + ("|" + finish if finish else ""),
                          f"you have the job of clearing the next pull, and main {now[:12]} is not {'all deployed' if finish else 'ready'}:\n{what}"))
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
    (live, behind), main = rtp.deployed(primary), rtp.git(primary, "rev-parse", "origin/main", timeout=3)
    v = rtp.read_verdict()
    left = rtp.left_text(v["left_over"]) if v.get("left_over") else ""
    if owed := v.get("owed"):               # one line: there can be many
        since = time.strftime("%Y-%m-%d", time.gmtime(min(b["since"] for b in owed)))
        left += ("\n" if left else "") + (f"{len(owed)} read grant(s) for Orion were merged before the last deploy and were still not live at the last check "
                                          f"(seen since {since}). python3 scripts/check_ready_to_pull.py --fresh lists them, each with its command.")
    if not main or not live or live == main and not behind or rtp.deploying():
        return left
    pulled = rtp.git(primary, "rev-parse", "HEAD", timeout=3) == main
    waits = "The last deploy did not start everything" if pulled else "Merged work waits for Juniper's git pull"
    if v.get("key") != rtp.key_of(primary):
        stamp = rtp.state_dir() / "start-check.stamp"       # many sessions can start at once
        if not stamp.exists() or time.time() - stamp.stat().st_mtime > 600:
            stamp.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            stamp.touch()
            subprocess.Popen([sys.executable, str(CHECKER)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        return f"{waits}, and that was not checked yet. python3 scripts/check_ready_to_pull.py says what is missing."
    finish = rtp.finish_text(v)
    if v.get("verdict") == "ready":
        return "\n".join(filter(None, [finish, left]))
    if not v["blockers"]:
        return (f"{waits}, and it COULD NOT BE CHECKED whether it would all deploy. Cause: {' '.join(v['unknown'])}"
                + "".join(f"\n{t}" for t in (finish, left) if t))
    what = rtp.listed(v["blockers"]) + (f"\n{finish}" if finish else "")
    who = holder()
    end = (f"Session {who} is on it." if who else "No live session is on it. If Juniper wants it done here, take it: "
           f"python3 {Path(__file__).resolve()} --claim")
    return (f"The last deploy did not start everything (main {main[:12]})" if finish else f"Juniper's next git pull would not deploy everything (main {main[:12]})") + f":\n{what}\n{end}" + (f"\n{left}" if left else "")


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
        command = re.sub(r"[\"'\\\s]+", " ", json.dumps(given, ensure_ascii=False).replace("\\n", " "))
        ready = re.search(r"\bpr ready\b", command) or GRAPHQL in command or isinstance(given.get("draft"), bool)
        if not (ready or event == "PostToolUse" and re.search(r"\bpush\b", command)):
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
                sys.stderr.write("\n".join([said, *UNWRITTEN]))
                return code
            found = gate(payload, where)
            out = {"hookSpecificOutput": {"hookEventName": event, **found}} if found else None
    except Exception as exc:  # noqa: BLE001
        said = f"the ready-to-pull hook failed: {type(exc).__name__}: {' '.join(str(exc).split())[:200]}"
        if event == "PreToolUse":     # not checked is not ready
            out = {"hookSpecificOutput": {"hookEventName": event, "permissionDecision": "deny", "permissionDecisionReason":
                   f"COULD NOT CHECK whether the next git pull would deploy this pull request, so it stays a draft. The check itself is "
                   f"stuck; this does not say that the pull request is wrong. Cause: {said}"}}
            with contextlib.suppress(Exception):
                note("refused", {"verdict": "unknown", "blockers": [], "unknown": [said]}, session, pr="", head="")
        elif event == "PostToolUse":
            return 0
        else:
            out = {"systemMessage": said}
    if out and UNWRITTEN and "permissionDecisionReason" in (told := out.get("hookSpecificOutput") or {}):
        told["permissionDecisionReason"] += "\n" + "\n".join(UNWRITTEN)
    if out:
        print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
