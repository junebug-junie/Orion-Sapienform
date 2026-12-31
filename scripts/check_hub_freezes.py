#!/usr/bin/env python3
"""Does Hub freeze? The check issue #5131 asks for, run against the live Hub. Read-only.

    python3 scripts/check_hub_freezes.py                 # 10 minutes
    python3 scripts/check_hub_freezes.py --minutes 2 --log-hours 6

Asks for one static file once a second. A static file reads no database, so a slow answer means that
the whole of Hub waited. Then counts Hub's garbage-collection lines in the system journal.
Exit 0: no answer slower than 1 s. Exit 1: at least one. Exit 2: Hub or its log could not be read.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

SLOW_SEC = 1.0
PAUSE = re.compile(r"hub_gc_pause sec=([\d.]+)")


def summarize(waits: list[float], failed: int, log: str | None) -> tuple[int, list[str]]:
    slow = [w for w in waits if w > SLOW_SEC]
    head = [f"answers={len(waits)} failed={failed} slower_than_1s={len(slow)} slowest={max(waits, default=0):.2f}s"]
    if not waits:
        return 2, head + ["COULD NOT MEASURE: no answer from Hub"]
    code, verdict = (1, "FREEZES") if slow or failed else (0, "OK")
    if log is None or "hub_gc_" not in log:
        return code or 2, head + [f"pages: {verdict}", "COULD NOT MEASURE: no hub_gc_ line could be read from the journal"]
    pauses = [float(m) for m in PAUSE.findall(log)]
    long = [p for p in pauses if p >= 1.0]
    out = [f"hub_gc_pause of 1 s or more={len(long)} longest={max(long, default=0):.1f}s",
           f"hub_gc_set_aside={log.count('hub_gc_set_aside')} hub_gc_let_go={log.count('hub_gc_let_go')} "
           f"hub_gc_watch installed={log.count('hub_gc_watch installed')}"]
    return code, head + out + [verdict]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--log-hours", type=float, default=6)
    ap.add_argument("--url", default="http://127.0.0.1:8080/static/js/orion-energy.js")
    args = ap.parse_args()
    waits, failed, end = [], 0, time.monotonic() + args.minutes * 60
    while time.monotonic() < end:
        t = time.monotonic()
        try:
            with urllib.request.urlopen(args.url, timeout=300) as r:
                r.read()
            waits.append(time.monotonic() - t)
        except OSError as exc:
            failed += 1
            print(f"failed: {exc}")
        if waits and waits[-1] > SLOW_SEC and time.monotonic() - t > SLOW_SEC:
            print(f"{datetime.now(timezone.utc):%H:%M:%S}Z waited {waits[-1]:.1f}s", flush=True)
        time.sleep(max(0.0, 1 - (time.monotonic() - t)))
    got = subprocess.run(["journalctl", "CONTAINER_NAME=orion-athena-hub", f"--since=-{int(args.log_hours * 3600)}s",
                          "-g", "hub_gc_", "-o", "cat", "--no-pager"], capture_output=True, text=True)
    log = got.stdout if got.returncode == 0 else None
    code, lines = summarize(waits, failed, log)
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
