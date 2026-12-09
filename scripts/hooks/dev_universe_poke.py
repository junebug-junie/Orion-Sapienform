#!/usr/bin/env python3
"""Claude Code SessionStart / SessionEnd hook: tell the Claude universe map that a
session started or ended, so it shows up within seconds instead of at the next
snapshot TTL.

It only touches ~/.orion/dev-universe/poke (mtime). The map server
(orion/dev_universe/serve.py, FreshnessWatch) checks that file every few seconds and rebuilds
when it moved. No network call, no output, always exit 0: a hook must never slow or
block a session. ORION_DEV_UNIVERSE_STATE overrides the folder (tests).

A session the control plane started (a handoff successor or the Prime seat) has
ORION_DEV_UNIVERSE_SPAWN=<spawn id> in its environment. At its SessionStart (startup) this
hook appends session_bound {spawn_id, session_id} to the coordination log, once per spawn.
That closes the handoff edge from the predecessor to this session.
"""

from __future__ import annotations

import json
import os
import re
import select
import sys
import time
from pathlib import Path

STDIN_BUDGET_SECONDS = 0.2
REPO = Path(__file__).resolve().parents[2]
SPAWN_RE = re.compile(r"^sp-[0-9a-f]{6,32}$")


def poke(state_dir: Path) -> bool:
    try:
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(state_dir, 0o700)  # the folder holds the tokens and the log
        path = state_dir / "poke"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
        os.close(fd)
        os.utime(path, None)
        return True
    except OSError:
        return False


def drain_stdin(stream=None, budget: float = STDIN_BUDGET_SECONDS) -> bytes:
    """Read the hook payload for at most budget seconds and return what arrived. A caller
    that leaves stdin open must not hold the hook until Claude Code's 5 s timeout."""
    stream = stream or sys.stdin
    chunks: list[bytes] = []
    try:
        fd = stream.fileno()
    except (OSError, ValueError, AttributeError):
        return b""
    if os.isatty(fd):
        return b""
    deadline = time.monotonic() + budget
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                break
            chunk = os.read(fd, 65536)
            if not chunk:
                break  # EOF
            chunks.append(chunk)
    except (OSError, ValueError):
        pass
    return b"".join(chunks)


def bind_spawn(raw: bytes, env, state_dir: Path) -> dict | None:
    """Log session_bound when this is the SessionStart of a session the control plane spawned."""
    spawn = env.get("ORION_DEV_UNIVERSE_SPAWN") or ""
    if not SPAWN_RE.match(spawn):
        return None
    payload = json.loads(raw or b"{}")
    if not isinstance(payload, dict) or payload.get("hook_event_name") != "SessionStart":
        return None
    if payload.get("source") not in (None, "startup"):
        return None  # a resume or /clear of the bound session must not bind again
    sid = payload.get("session_id")
    if not isinstance(sid, str) or not sid:
        return None
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from orion.dev_universe.control.log import EventLog

    log = EventLog(state_dir)
    for e in log.all(contains=spawn):
        if e.get("kind") == "session_bound" and e.get("spawn_id") == spawn:
            return None
    return log.append("session_bound", actor="hook", authority_class="observe", session_id=sid[:80],
                      spawn_id=spawn)


def main() -> int:
    raw = drain_stdin()
    state = Path(os.environ.get("ORION_DEV_UNIVERSE_STATE") or str(Path.home() / ".orion" / "dev-universe"))
    try:
        bind_spawn(raw, os.environ, state)
    except Exception:  # never slow or break a session start
        pass
    poke(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
