#!/usr/bin/env python3
"""Claude Code SessionStart / SessionEnd hook: tell the Claude universe map that a
session started or ended, so it shows up within seconds instead of at the next
snapshot TTL.

It only touches ~/.orion/dev-universe/poke (mtime). The map server
(orion/dev_universe/serve.py, FreshnessWatch) checks that file every few seconds and rebuilds
when it moved. No network call, no output, always exit 0: a hook must never slow or
block a session. ORION_DEV_UNIVERSE_STATE overrides the folder (tests).
"""

from __future__ import annotations

import os
import select
import sys
import time
from pathlib import Path

STDIN_BUDGET_SECONDS = 0.2


def poke(state_dir: Path) -> bool:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        path = state_dir / "poke"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
        os.close(fd)
        os.utime(path, None)
        return True
    except OSError:
        return False


def drain_stdin(stream=None, budget: float = STDIN_BUDGET_SECONDS) -> None:
    """Read the hook payload (not needed) for at most budget seconds. A caller that leaves
    stdin open must not hold the hook until Claude Code's 5 s timeout."""
    stream = stream or sys.stdin
    try:
        fd = stream.fileno()
    except (OSError, ValueError, AttributeError):
        return
    if os.isatty(fd):
        return
    deadline = time.monotonic() + budget
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                return
            if not os.read(fd, 65536):
                return  # EOF
    except (OSError, ValueError):
        return


def main() -> int:
    drain_stdin()
    state = os.environ.get("ORION_DEV_UNIVERSE_STATE") or str(Path.home() / ".orion" / "dev-universe")
    poke(Path(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
