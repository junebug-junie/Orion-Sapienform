#!/usr/bin/env python3
"""Claude Code SessionStart / SessionEnd hook: tell the Claude universe map that a
session started or ended, so it shows up within seconds instead of at the next
snapshot TTL.

It only touches ~/.orion/dev-universe/poke (mtime). The map server
(orion/dev_universe/serve.py, FreshnessWatch) checks that file every 2 s and rebuilds
when it moved. No network call, no output, always exit 0: a hook must never slow or
block a session. ORION_DEV_UNIVERSE_STATE overrides the folder (tests).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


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


def main() -> int:
    try:
        sys.stdin.read()  # the hook payload; not needed
    except (OSError, ValueError):
        pass
    state = os.environ.get("ORION_DEV_UNIVERSE_STATE") or str(Path.home() / ".orion" / "dev-universe")
    poke(Path(state))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
