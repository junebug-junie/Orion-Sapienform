#!/usr/bin/env python3
"""SessionStart hook: surfaces a one-line worktree-hygiene summary (total /
merged counts) as additionalContext at the start of every session, so that
visibility doesn't depend on anyone remembering to run `graphify prs
--worktrees` or `worktree_status.py` by hand.

Imports worktree_lib directly rather than subprocessing to
worktree_status.py -- this used to shell out to a second python3 process
purely to get a one-line string, adding a full duplicate interpreter
startup (measured ~50ms) on every firing, including every subagent spawn.

Fails silently (no output) on any error -- never blocks session start.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from worktree_lib import WorktreeLibError, mergeable_worktrees  # noqa: E402


PRE_PUSH_MARKER = "# orion-git-safety-guard (pre-push) BEGIN"


def pre_push_note(root: Path | None = None) -> str:
    """A warning when this checkout's git hooks lack the env-sync pre-push block (it is an extra layer for
    the env gate; git hooks are not versioned, so nothing else tells a session it is missing)."""
    root = root or Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(["git", "rev-parse", "--git-path", "hooks"], capture_output=True, text=True,
                             timeout=3, cwd=root)
        hooks = Path(out.stdout.strip())
        if out.returncode != 0 or not out.stdout.strip():
            return ""
        if not hooks.is_absolute():
            hooks = root / hooks
        text = (hooks / "pre-push").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        text = ""
    except (OSError, subprocess.SubprocessError):
        return ""
    if PRE_PUSH_MARKER in text:
        return ""
    return "pre-push env check not installed: run scripts/install_git_safety_hooks.sh ."


def main() -> None:
    try:
        worktrees, merged_set = mergeable_worktrees()
    except WorktreeLibError:
        return

    merged_count = sum(1 for w in worktrees if w.branch in merged_set)
    summary = (
        f"worktrees: {len(worktrees)} total, {merged_count} merged into origin/main "
        f"(candidates for: python3 scripts/prune_merged_worktrees.py)."
    )

    note = pre_push_note()
    if note:
        summary += " " + note

    payload = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": summary,
        }
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
