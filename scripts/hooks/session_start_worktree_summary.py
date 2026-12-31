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
import os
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
    if PRE_PUSH_MARKER in text and "public_text_gate.py" not in text:
        return "pre-push check for private words (issue #6053) not installed: run scripts/install_git_safety_hooks.sh ."
    if PRE_PUSH_MARKER in text:
        # The primary checkout's own source: a branch that changes the hook does not make the installed one old.
        try:
            source = (hooks.parent.parent / "scripts" / "git_hooks" / "pre-push").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        if source.split("\n", 1)[-1].strip() not in text:
            return "the installed pre-push hook is not the primary checkout's version: run scripts/install_git_safety_hooks.sh . there"
        return ""
    return "pre-push env check not installed: run scripts/install_git_safety_hooks.sh ."


def env_overrides_note(log_path: Path | None = None, *, now: float | None = None, hours: float = 24.0,
                       what: str = "env-sync waivers") -> str:
    """Env-sync guards waived in the last ``hours`` (stale-branch overwrite, untouched --force-keys, no env
    check on a PR), from ~/.orion/env-backups/overrides.log, so a waiver is seen, not only logged."""
    import time
    from datetime import datetime, timezone

    path = log_path or Path.home() / ".orion" / "env-backups" / "overrides.log"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    except OSError as exc:   # a permission miss must not read as "no waivers"
        return f"{what}: {path.name} not readable ({type(exc).__name__}), so recent ones cannot be shown."
    cutoff = (now or time.time()) - hours * 3600
    recent = []
    for line in lines:
        parts = line.split("\t")
        try:
            when = datetime.strptime(parts[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
        except (ValueError, IndexError):
            continue
        if when >= cutoff:
            recent.append(" ".join(p for p in parts[1:4] if p))
    if not recent:
        return ""
    return f"{what} in the last {hours:g} h ({len(recent)}): " + "; ".join(recent[-5:]) + "."


def public_text_note(log_path: Path | None = None, *, now: float | None = None) -> str:
    """Posts and pushes that went out without the private-words check (scripts/hooks/public_text_gate.py)."""
    return env_overrides_note(log_path or Path.home() / ".orion" / "public_text_gate.log", now=now,
                              what="GitHub posts or pushes not checked for private words")


def check_log_note(log_path: Path | None = None) -> str:
    """A warning when check.log holds ok lines only from before env_root= was recorded: those no longer
    count for the PR gate, and the refusal's nearest escape is the blanket env-check waiver."""
    path = log_path or Path.home() / ".orion" / "env-backups" / "check.log"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    except OSError as exc:
        return f"env-sync check.log not readable ({type(exc).__name__}): the PR env gate will refuse."
    oks = [ln for ln in lines if len(ln.split()) >= 4 and ln.split()[3] == "ok"]
    old = [ln for ln in oks if " env_root=" not in ln]
    if not old or len(old) < len(oks):
        return ""
    return (f"check.log has {len(old)} ok lines from before env_root= was recorded; they no longer count. "
            "Run make env-check on your branch before an env PR (not ORION_ALLOW_PR_NO_ENV_CHECK).")


def brief_gate_off_note() -> str:
    """Say so when the client hook that requires the pull request brief is switched off."""
    if os.environ.get("ORION_PULL_REQUEST_BRIEF_GATE", "1").strip().lower() in ("0", "false", "off", "no"):
        return ("ORION_PULL_REQUEST_BRIEF_GATE is off, so the client hook will not refuse a pull request "
                "that skips the brief. The GitHub check still reads the stored description.")
    return ""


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

    for note in (pre_push_note(), env_overrides_note(), public_text_note(), check_log_note(), brief_gate_off_note()):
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
