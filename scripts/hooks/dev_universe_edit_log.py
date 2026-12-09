#!/usr/bin/env python3
"""Claude Code PostToolUse hook (Edit, Write, MultiEdit, NotebookEdit): log the edit.

Appends one `edit` event to ~/.orion/dev-universe/log.jsonl: session, absolute path,
repo-relative path and worktree. The control plane's same-file flag reads these.
It never fails the tool: any error, no output, exit 0.
ORION_DEV_UNIVERSE_STATE overrides the folder (tests).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STDIN_LIMIT = 1 << 22
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}


def record(payload: dict, env) -> dict | None:
    if payload.get("tool_name") not in EDIT_TOOLS:
        return None
    sid = payload.get("session_id")
    inp = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    path = inp.get("file_path") or inp.get("notebook_path")
    if not isinstance(sid, str) or not sid or not isinstance(path, str) or not path:
        return None
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from orion.dev_universe.control.log import EventLog
    from orion.dev_universe.snapshot import _resolve, worktree_of

    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else None
    full = os.path.normpath(_resolve(path, cwd))
    wt = worktree_of(full)
    state = env.get("ORION_DEV_UNIVERSE_STATE") or None
    return EventLog(state).append("edit", actor="hook", authority_class="observe", session_id=sid[:80],
                                  path=full, repo_path=wt[1] if wt else None, worktree=wt[2] if wt else None,
                                  workstream=wt[0] if wt else None, tool=payload.get("tool_name"))


def main(stdin=None, env=None) -> int:
    try:
        raw = (stdin or sys.stdin).read(STDIN_LIMIT)
        payload = json.loads(raw) if raw and raw.strip() else {}
        if isinstance(payload, dict):
            record(payload, os.environ if env is None else env)
    except Exception:  # never fail the tool
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
