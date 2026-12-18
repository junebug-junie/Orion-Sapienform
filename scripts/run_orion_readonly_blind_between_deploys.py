#!/usr/bin/env python3
"""Run the live blind gate between deploys and append the BLIND_GATE line.

The gate otherwise runs only inside a post-pull deploy (issue #4921).
scripts/check_rebuild_log.py already reports two identical BLIND_GATE lines at
session start. A run still going is skipped (flock). This is not --full.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = os.environ.get("ORION_PRIMARY_CHECKOUT", "/mnt/scripts/Orion-Sapienform")
LOCK = Path(os.environ.get("ORION_BLIND_GATE_LOCK", Path.home() / ".orion" / "blind-gate.lock"))
LOG = Path(os.environ.get("ORION_REBUILD_LOG", Path.home() / ".orion" / "post_pull_rebuild.log"))


def format_log_line(ts: str, pid: int, head: str, rest: str) -> str:
    return f"{ts} pid={pid} head={head} BLIND_GATE {rest}\n"


def main() -> int:
    import fcntl

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "a", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    helper = Path(REPO) / "scripts" / "check_orion_readonly_blind_live.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(helper), "--line"],
            cwd=REPO, capture_output=True, text=True, timeout=1500, check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        rest = f"failed reason=helper_crashed {type(exc).__name__}"
    else:
        rest = next((line.strip() for line in reversed(proc.stdout.splitlines()) if line.strip()), "")
        if not rest:
            rest = "failed reason=helper_printed_nothing"
    head = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip() or "unknown"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(format_log_line(ts, os.getpid(), head, rest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
