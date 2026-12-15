#!/usr/bin/env python3
"""Install the "no deploy without Juniper's yes" hook for every Claude Code session of this user.

  python3 scripts/install_deploy_permission_gate.py            # install or refresh
  python3 scripts/install_deploy_permission_gate.py --check    # exit 1 when missing or out of date
  python3 scripts/install_deploy_permission_gate.py --remove   # take it out

It goes in the USER settings (~/.claude/settings.json), not the repo's .claude/settings.json: a session
in an old worktree reads that worktree's old settings file, so a repo hook would miss it. The hook is
copied to ~/.claude/hooks so no branch switch can remove it. Settings are backed up first.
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
MATCHER = "Bash|Monitor"


def main(argv: list[str]) -> int:
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    hook, settings = home / "hooks" / NAME, home / "settings.json"
    # A missing file must not block every command (python3 exits 2 on a missing script, and 2 means block).
    entry = {"matcher": MATCHER, "hooks": [{
        "type": "command", "command": f'[ ! -f "{hook}" ] || python3 "{hook}"', "timeout": 60}]}
    data = json.loads(settings.read_text(encoding="utf-8")) if settings.exists() else {}
    groups = data.get("hooks", {}).get("PreToolUse", [])
    ours = [g for g in groups if any(NAME in h.get("command", "") for h in g.get("hooks", []))]

    if "--check" in argv:
        ok = ours == [entry] and hook.exists() and hook.read_bytes() == SOURCE.read_bytes()
        print("deploy permission hook: " + ("installed and current" if ok else "MISSING or out of date; run this script"))
        return 0 if ok else 1

    remove = "--remove" in argv
    kept = [g for g in groups if g not in ours]
    wanted = kept if remove else [entry, *kept]
    if wanted != groups:
        if settings.exists():
            shutil.copy2(settings, f"{settings}.bak-{time.strftime('%Y%m%dT%H%M%S')}")
        data.setdefault("hooks", {})["PreToolUse"] = wanted
        tmp = settings.with_suffix(".json.tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
