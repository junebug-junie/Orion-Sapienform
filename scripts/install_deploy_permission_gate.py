#!/usr/bin/env python3
"""Install two hooks for every Claude Code session of this user: "no deploy without Juniper's yes"
(hooks/deploy_permission_gate.py), and "a pull request is ready only when git pull can deploy it" (hooks/ready_to_pull.py).

  python3 scripts/install_deploy_permission_gate.py            # install or refresh
  python3 scripts/install_deploy_permission_gate.py --check    # exit 1 when the permission hook is missing or out of date
  python3 scripts/install_deploy_permission_gate.py --check-all   # the same for both hooks
  python3 scripts/install_deploy_permission_gate.py --registered  # exit 1 when missing; an old copy passes, it still asks
  python3 scripts/install_deploy_permission_gate.py --remove   # take it out

It goes in the USER settings (~/.claude/settings.json), not the repo's .claude/settings.json: a session
in an old worktree reads that worktree's old settings file, so a repo hook would miss it. The hook is
copied to ~/.claude/hooks so no branch switch can remove it. ready_to_pull.py is not copied: it uses other scripts, so it runs
from the primary checkout, and a pull updates it. Settings are backed up first.
Each deploy run on main refreshes it (PERMISSION_HOOK in scripts/rebuild_services_from_git_diff.sh).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "hooks" / "deploy_permission_gate.py"
NAME = SOURCE.name
# The context-mode MCP tools run shell commands without the Bash tool. Other characters than letters and | make
# this a regular expression that matches anywhere, so it is anchored.
MATCHER = "^(Bash|Monitor|mcp__.*ctx_(batch|batch_execute|execute|execute_file))$"
# Before: decide. After: write down that a command Juniper was asked about ran, which is her yes.
EVENTS = ("PreToolUse", "PostToolUse", "PostToolUseFailure")
READY = "hooks/ready_to_pull.py"
READY_MATCHER = "^(Bash|Monitor|mcp__.*(ctx_(batch|batch_execute|execute|execute_file)|[Gg]it[Hh]ub.*__update_pull_request))$"


def ready_path() -> Path:
    """The primary checkout's file, also when this runs from a worktree."""
    try:
        git_dir = subprocess.run(["git", "-C", str(SOURCE.parent), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                 capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        root = Path(git_dir).parent
    except (OSError, subprocess.SubprocessError):
        root = SOURCE.parents[2]
    return root / "scripts" / READY


def ready_entries() -> dict[str, dict]:
    """event -> its group."""
    path = ready_path()
    run = {"type": "command", "command": f'[ ! -f "{path}" ] || python3 "{path}"'}
    # When the file is gone (an old branch in the primary checkout), "not checked" is still not "ready".
    gate = {**run, "command": f'if [ -f "{path}" ]; then python3 "{path}"; elif grep -Eq \'pr +ready|"draft": *false\'; then '
                              f'echo "COULD NOT CHECK: {path} is missing, so no pull request can be marked ready. Tell Juniper." >&2; exit 2; fi'}
    return {
        "PreToolUse": {"matcher": READY_MATCHER, "hooks": [{**gate, "timeout": 300}]},
        # Waits in the background for the merge and wakes the session with exit 2.
        "PostToolUse": {"matcher": READY_MATCHER, "hooks": [{**run, "asyncRewake": True, "timeout": 43200}]},
        "Stop": {"matcher": "", "hooks": [{**run, "timeout": 15}]},
        "SessionStart": {"matcher": "startup|resume", "hooks": [{**run, "timeout": 15}]},
    }


def main(argv: list[str]) -> int:
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    hook, settings = home / "hooks" / NAME, home / "settings.json"
    # A missing file must not block every command (python3 exits 2 on a missing script, and 2 means block).
    entry = {"matcher": MATCHER, "hooks": [{
        "type": "command", "command": f'[ ! -f "{hook}" ] || python3 "{hook}"', "timeout": 90}]}
    settings = settings.resolve()          # a symlinked settings file stays a symlink
    data = json.loads(settings.read_text(encoding="utf-8")) if settings.exists() else {}
    ready = ready_entries()
    before = {e: data.get("hooks", {}).get(e, []) for e in dict.fromkeys((*EVENTS, *ready))}

    def groups_of(name: str, event: str) -> list[dict]:
        return [g for g in before[event] if any(name in h.get("command", "") for h in g.get("hooks", []))]
    ours = {e: groups_of(NAME, e) for e in before}
    both = {e: ours[e] + [g for g in groups_of(READY, e) if g not in ours[e]] for e in before}

    if "--registered" in argv:
        return 0 if ours["PreToolUse"] and hook.exists() else 1
    if {"--check", "--check-all", "--session-start"} & set(argv):
        ok = all(ours[e] == [entry] for e in EVENTS) and hook.exists() and hook.read_bytes() == SOURCE.read_bytes()
        # --check stays about the permission hook alone: her yes to a read grant depends on it, and on nothing else here.
        if "--check" not in argv:
            ok = ok and all(groups_of(READY, e) == [ready[e]] for e in ready) and ready_path().is_file()
        if "--session-start" in argv:
            # Only the primary checkout holds the version that should be installed (.git is a folder there).
            if not ok and (SOURCE.parents[2] / ".git").is_dir():
                print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext":
                    "The hook that asks Juniper before any deploy, or the one that checks a pull request before it is ready, "
                    "is missing or out of date on this host. Tell Juniper; "
                    "the fix is: python3 scripts/install_deploy_permission_gate.py"}}))
            return 0
        print(("deploy permission hook: " if "--check" in argv else "deploy permission and ready-to-pull hooks: ") + ("installed and current" if ok else "MISSING or out of date; run this script"))
        return 0 if ok else 1

    remove = "--remove" in argv
    wanted = {}
    for event, groups in before.items():
        kept = []
        for g in groups:                   # take out only our own entry, not another hook in the same group
            rest = [h for h in g.get("hooks", []) if not any(n in h.get("command", "") for n in (NAME, READY))]
            if rest or g not in both[event]:
                kept.append({**g, "hooks": rest} if g in both[event] else g)
        new = [*([entry] if event in EVENTS else []), *([ready[event]] if event in ready else [])]
        wanted[event] = kept if remove else [*new, *kept]
    if wanted != before:
        if settings.exists():
            shutil.copy2(settings, f"{settings}.bak-{time.strftime('%Y%m%dT%H%M%S')}")
        hooks = data.setdefault("hooks", {})
        for event, groups in wanted.items():
            if groups or event in hooks:
                hooks[event] = groups
            if not groups and not before[event] == [] and both[event]:
                hooks.pop(event)           # we added this event, so leave no empty list behind
        tmp = settings.with_suffix(".json.tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if settings.exists():
            shutil.copymode(settings, tmp)
        else:
            tmp.chmod(0o600)
        os.replace(tmp, settings)
    if remove:
        hook.unlink(missing_ok=True)
        print("deploy permission hook removed")
        return 0
    hook.parent.mkdir(parents=True, exist_ok=True)
    tmp = hook.with_suffix(".py.tmp")
    shutil.copyfile(SOURCE, tmp)
    os.replace(tmp, hook)
    print(f"deploy permission hook installed: {hook}, registered in {settings}")
    if not ready_path().is_file() and (SOURCE.parents[2] / ".git").is_dir():      # from a worktree: the pull brings it
        print(f"the ready-to-pull hook is registered, but its file is missing: {ready_path()}. No pull request can be marked ready until it is back")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
