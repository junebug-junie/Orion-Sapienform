#!/usr/bin/env python3
"""Install the "no deploy without Juniper's yes" hook for every Claude Code session of this user.

  python3 scripts/install_deploy_permission_gate.py            # install or refresh
  python3 scripts/install_deploy_permission_gate.py --check    # exit 1 when missing or out of date
  python3 scripts/install_deploy_permission_gate.py --registered  # exit 1 when missing; an old copy passes, it still asks
  python3 scripts/install_deploy_permission_gate.py --remove   # take it out

It goes in the USER settings (~/.claude/settings.json), not the repo's .claude/settings.json: a session
in an old worktree reads that worktree's old settings file, so a repo hook would miss it. The hook is
copied to ~/.claude/hooks so no branch switch can remove it. Settings are backed up first.
Each deploy run on main refreshes it (PERMISSION_HOOK in scripts/rebuild_services_from_git_diff.sh).
"""
from __future__ import annotations

import json
import os
import shutil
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


def main(argv: list[str]) -> int:
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    hook, settings = home / "hooks" / NAME, home / "settings.json"
    # A missing file must not block every command (python3 exits 2 on a missing script, and 2 means block).
    entry = {"matcher": MATCHER, "hooks": [{
        "type": "command", "command": f'[ ! -f "{hook}" ] || python3 "{hook}"', "timeout": 90}]}
    settings = settings.resolve()          # a symlinked settings file stays a symlink
    data = json.loads(settings.read_text(encoding="utf-8")) if settings.exists() else {}
    before = {e: data.get("hooks", {}).get(e, []) for e in EVENTS}
    ours = {e: [g for g in groups if any(NAME in h.get("command", "") for h in g.get("hooks", []))]
            for e, groups in before.items()}

    if "--registered" in argv:
        return 0 if ours["PreToolUse"] and hook.exists() else 1
    if "--check" in argv or "--session-start" in argv:
        ok = all(ours[e] == [entry] for e in EVENTS) and hook.exists() and hook.read_bytes() == SOURCE.read_bytes()
        if "--session-start" in argv:
            # Only the primary checkout holds the version that should be installed (.git is a folder there).
            if not ok and (SOURCE.parents[2] / ".git").is_dir():
                print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext":
                    "The hook that asks Juniper before any deploy is missing or out of date on this host. Tell Juniper; "
                    "the fix is: python3 scripts/install_deploy_permission_gate.py"}}))
            return 0
        print("deploy permission hook: " + ("installed and current" if ok else "MISSING or out of date; run this script"))
        return 0 if ok else 1

    remove = "--remove" in argv
    wanted = {}
    for event, groups in before.items():
        kept = []
        for g in groups:                   # take out only our own entry, not another hook in the same group
            rest = [h for h in g.get("hooks", []) if NAME not in h.get("command", "")]
            if rest or g not in ours[event]:
                kept.append({**g, "hooks": rest} if g in ours[event] else g)
        wanted[event] = kept if remove else [entry, *kept]
    if wanted != before:
        if settings.exists():
            shutil.copy2(settings, f"{settings}.bak-{time.strftime('%Y%m%dT%H%M%S')}")
        hooks = data.setdefault("hooks", {})
        for event, groups in wanted.items():
            if groups or event in hooks:
                hooks[event] = groups
            if not groups and not before[event] == [] and ours[event]:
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
