#!/usr/bin/env python3
"""Replay past Claude sessions through the deploy permission hook: what it flags, and what it missed.

  python3 scripts/replay_deploy_permission_gate.py [--days 5] [--show]

Reads this host's private transcripts (~/.claude/projects) and the agent board. Runs nothing it reads, and
never calls docker: a container counts as a service when its name starts with "orion-". Prints counts; --show
adds each flagged command and each miss.

Misses are measured against a record the hook does not produce: safe_docker_build.sh writes a board line for
every "up", with the session id. A deploy is caught when that session has a flagged command up to 3 h earlier
(a git pull deploys many services over a long run). Not measured: raw docker commands and commands sent to
other hosts, because neither writes a board line here.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

HOOK = Path(__file__).resolve().parent / "hooks" / "deploy_permission_gate.py"
WINDOW_S = 3 * 3600


def load_hook():
    spec = importlib.util.spec_from_file_location("deploy_permission_gate", HOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.service_containers = lambda names: [n for n in names if n.startswith("orion-")]
    return module


def when(stamp: str | None) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp() if stamp else 0.0


def commands_in(block: dict, hook) -> list[str]:
    """What a tool call runs, or the shell strings written inside a REPL script."""
    given = block.get("input") or {}
    name = str(block.get("name") or "")
    if name in {"Bash", "Monitor"} or re.search(r"ctx_(?:batch|execute)", name):
        return [hook.command_text({"tool_name": name, "tool_input": given})]
    if block.get("name") == "REPL":
        code = str(given.get("code") or "")
        return [a or b or c for a, b, c in re.findall(
            r"\$`((?:[^`\\]|\\.)*)`|\(\s*'((?:[^'\\\n]|\\.)*)'|\(\s*\"((?:[^\"\\\n]|\\.)*)\"", code)]
    return []


def transcripts(root: Path, since: float, hook):
    """(session id, time, cwd, command) for every shell command in the window, subagents included."""
    for path in root.glob("-mnt-scripts-Orion*/**/*.jsonl"):
        if path.stat().st_mtime < since:
            continue
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"tool_use"' not in line:
                    continue
                try:
                    row = json.loads(line)
                    at = when(row.get("timestamp"))
                    content = row["message"]["content"]
                except (ValueError, KeyError, TypeError):
                    continue
                if at < since or not isinstance(content, list):
                    continue
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        for command in commands_in(block, hook):
                            yield row.get("sessionId"), at, row.get("cwd") or "/", command


def board_deploys(board: Path, since: float):
    """(session id, time, summary) for every "up" the deploy wrapper announced."""
    with board.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "docker compose" not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            body = row.get("payload") or {}
            summary = str(body.get("thread_summary") or body.get("summary") or "")
            if when(row.get("at")) >= since and re.match(r"docker compose (?:\S+ )*?up\b", summary):
                yield body.get("session_id"), when(row["at"]), summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=5)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--projects", type=Path, default=Path.home() / ".claude" / "projects")
    ap.add_argument("--board", type=Path, default=Path.home() / ".orion" / "agent-board.jsonl")
    args = ap.parse_args(argv)
    since, hook = time.time() - args.days * 86400, load_hook()

    seen, flagged, sessions, slowest = 0, [], set(), 0.0
    verdicts: dict[tuple[str, str], list[str]] = {}
    for session, at, cwd, command in transcripts(args.projects, since, hook):
        seen += 1
        sessions.add(session)
        if (command, cwd) not in verdicts:
            start = time.monotonic()
            verdicts[command, cwd] = [f.what for f in hook.scan(command, hook.Ctx(cwd))]
            slowest = max(slowest, time.monotonic() - start)
        if verdicts[command, cwd]:
            flagged.append((session, at, command, verdicts[command, cwd]))

    caught, missed, unknown = [], [], []
    for session, at, summary in board_deploys(args.board, since):
        if session not in sessions:
            unknown.append((session, at, summary))      # no transcript here: a person, or another account
        elif any(s == session and at - WINDOW_S <= t <= at + 60 for s, t, _, _ in flagged):
            caught.append((session, at, summary))
        else:
            missed.append((session, at, summary))

    print(f"commands read: {seen} ({len(verdicts)} different) in {len(sessions)} sessions, last {args.days:g} days")
    print(f"flagged: {len(flagged)} ({len({c for _, _, c, _ in flagged})} different); slowest read of one command: {slowest:.2f} s")
    print(f"deploys the wrapper announced: caught {len(caught)}, missed {len(missed)}, "
          f"no transcript to check {len(unknown)}")
    if args.show:
        for session, at, command, whats in flagged:
            print(f"  FLAGGED {datetime.fromtimestamp(at):%m-%d %H:%M} {str(session)[:8]} {whats[0][:90]} || {' '.join(command.split())[:160]}")
        for label, rows in (("MISSED", missed), ("NO TRANSCRIPT", unknown)):
            for session, at, summary in rows:
                print(f"  {label} {datetime.fromtimestamp(at):%m-%d %H:%M} {str(session)[:8]} {summary[:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
