#!/usr/bin/env python3
"""Run the live blind gate between deploys and append the BLIND_GATE line.

The gate otherwise runs only inside a post-pull deploy (issue #4921).
scripts/check_rebuild_log.py already reports two identical BLIND_GATE lines at
session start. A run still going is skipped (flock). This is not --full.

The sweep is capped at SWEEP_TIMEOUT_S. A rested run is about three minutes.
The deploy holds the same lock and waits up to two hours, then runs anyway.
The cap means this runner cannot hold that lock long enough to reach that wait.
The lock is still held for the sweep, so two sweeps do not overlap.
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
# Below the deploy helper's 1500s, and well below its 7200s lock wait.
SWEEP_TIMEOUT_S = 600


def lock_paths() -> list[Path]:
    """The deploy lock first, then this run's own lock.

    scripts/rebuild_services_from_git_diff.sh holds the deploy lock for the whole
    rebuild, including check_blind_gate. Taking it first means a cron sweep does
    not run beside that sweep. Taking this run's lock while waiting on the deploy
    lock would deadlock, so the deploy lock is never second.
    """
    deploy = Path(os.environ.get("ORION_REBUILD_LOCK", LOG.parent / "post_pull_rebuild.lock"))
    return [deploy, LOCK]


def format_log_line(ts: str, pid: int, head: str, rest: str) -> str:
    return f"{ts} pid={pid} head={head} BLIND_GATE {rest}\n"


def main() -> int:
    import fcntl

    held = []
    for path in lock_paths():
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a", encoding="utf-8")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            for old in held:
                old.close()
            return 0
        held.append(handle)
    helper = Path(REPO) / "scripts" / "check_orion_readonly_blind_live.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(helper), "--line"],
            cwd=REPO, capture_output=True, text=True, timeout=SWEEP_TIMEOUT_S, check=False,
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
    line = format_log_line(ts, os.getpid(), head, rest)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line)
    # Also to stdout: the cron appends it to logs/orion-readonly-blind-gate.log in the checkout,
    # the copy Orion's container can read (Orion's review of PR #5586, question 4; issue #4720).
    sys.stdout.write(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
