#!/usr/bin/env python3
"""Does Hub freeze? The check issue #5131 asks for, run against the live Hub. Read-only.

    python3 scripts/check_hub_freezes.py                 # 10 minutes
    python3 scripts/check_hub_freezes.py --minutes 2 --log-hours 6

Nothing schedules this. A person or a session runs it by hand, 20 minutes or more after a Hub deploy.
Run it on athena itself, as a user who may read the system journal (the group `adm`). It cannot run in a
container: there is no `journalctl`, and Hub's port is not there. The journal is cut by size and held 18
hours on 2026-12-31, so read the nightly let-go between 11:35 UTC and about 05:00 UTC the next day.

Asks for one static file once a second. A static file reads no database, so a slow answer means that
the whole of Hub waited. Then reads Hub's garbage-collection lines in the system journal.
The nightly let-go (11:30 UTC) is one planned pause: a slow answer that a `hub_gc_let_go` line
explains is counted as planned and does not fail.

Exit 1: an answer slower than 1 s with no such line, a request that failed, a let-go that did not run
for over 25 hours, more than 16,000 MB after one, or memory that rose three nights running.
Exit 2: Hub or its log could not be read, the running Hub does not have the let-go, or no let-go and
no start of Hub is left in the log. Exit 0: none of these.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

SLOW_SEC = 1.0
MAX_MB = 16_000
RISING_NIGHTS = 3
LET_GO_LATE_SEC = 25 * 3600
READ_LOG_HOURS = 26  # as far back as the last nightly let-go; the journal may hold less
PAUSE = re.compile(r"hub_gc_pause sec=([\d.]+)")
LET_GO = re.compile(r"hub_gc_let_go sec=([\d.]+) .*frozen=(\d+) freed=(\d+) .*rss_mb=(-?\d+) rising_nights=(\d+)")
LET_GO_OR_START = re.compile(r"let_go_or_start=(\S+)")
SET_ASIDE = re.compile(r"set_aside_sec=([\d.]+)")

Line = tuple[float, str]  # when it was logged (seconds since 1970), the text


def parse(journal: str) -> list[Line]:
    out = []
    for line in journal.splitlines():
        stamp, _, text = line.partition(" ")
        try:
            out.append((float(stamp), text))
        except ValueError:  # "-- No entries --"
            continue
    return out


def _memory(lines: list[Line], now: float) -> tuple[int, list[str]]:
    seen = []  # every time at which a let-go, or the start of Hub, is known to have happened
    last = None
    started = False
    for at, text in lines:
        if "hub_gc_watch installed" in text:
            seen.append(at)
            started = True
            last = None  # a new process: the nights before it say nothing about its memory
        elif found := LET_GO.search(text):
            seen.append(at)
            last = found
        elif found := LET_GO_OR_START.search(text):
            seen.append(datetime.strptime(found[1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())
    if not seen:
        return 2, [f"COULD NOT MEASURE: no let-go, set-aside or start of the watch in what is left of Hub's log"]
    code, out = 0, []
    if now - max(seen) > LET_GO_LATE_SEC:
        code = 1
        out.append(f"LET-GO DID NOT RUN: the last one, or the start of Hub, was {(now - max(seen)) / 3600:.0f} hours ago")
    if last is None and started:
        return code, out + ["no nightly let-go since Hub started"]
    if last is None:
        return code or 2, out + ["COULD NOT MEASURE memory: no let-go line is left in the log, or none ran since Hub started"]
    sec, frozen, freed, rss, rising = last.groups()
    out.append(f"last let-go: sec={sec} frozen={frozen} freed={freed} rss_mb={rss} rising_nights={rising}")
    if int(rss) > MAX_MB or int(rising) >= RISING_NIGHTS:
        code = 1
        out.append(f"MEMORY: over {MAX_MB} MB after the let-go, or higher {RISING_NIGHTS} nights running")
    return code, out


def summarize(answers: list[tuple[float, float]], failed: int, lines: list[Line], now: float,
              log_hours: float = 6) -> tuple[int, list[str]]:
    """answers: (when it was asked, how long it waited). now: the end of the check."""
    let_gos = [(at - float(m[1]), at, float(m[1])) for at, text in lines if (m := LET_GO.search(text))]

    def planned(asked: float, waited: float) -> bool:
        # The let-go must cover it: what is left over must not be a freeze by itself. A freeze straight
        # before or after the let-go stays a freeze.
        covered = max((min(asked + waited, end) - max(asked, start) for start, end, _ in let_gos), default=0)
        return covered > 0 and waited - covered <= SLOW_SEC

    slow = [(at, w) for at, w in answers if w > SLOW_SEC]
    unplanned = [w for at, w in slow if not planned(at, w)]
    out = [f"answers={len(answers)} failed={failed} slower_than_1s={len(unplanned)} "
           f"planned={len(slow) - len(unplanned)} slowest={max((w for _, w in answers), default=0):.2f}s"]
    if not answers:
        return 2, out + ["COULD NOT MEASURE: no answer from Hub"]
    freezes = bool(unplanned or failed)
    # The pause of a let-go is logged up to a few seconds after the let-go's own line.
    pauses = [p for at, text in lines if at >= now - log_hours * 3600 and (m := PAUSE.search(text))
              and (p := float(m[1])) >= 1.0
              and not any(end - 1 <= at <= end + 5 and p <= sec + 0.1 for _, end, sec in let_gos)]
    out.append(f"last {log_hours:g} h: hub_gc_pause of 1 s or more={len(pauses)} longest={max(pauses, default=0):.1f}s "
               f"hub_gc_set_aside={sum('hub_gc_set_aside' in t for at, t in lines if at >= now - log_hours * 3600)}")
    aside = [float(m[1]) for _, text in lines if (m := SET_ASIDE.search(text))]
    if aside:
        out.append(f"setting aside itself took at most {max(aside):.3f}s")
    code, memory = _memory(lines, now)
    return (1 if freezes else code), out + memory + ["FREEZES" if freezes else "pages: OK"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--log-hours", type=float, default=6)
    ap.add_argument("--url", default="http://127.0.0.1:8080/static/js/orion-energy.js")
    args = ap.parse_args()
    if not shutil.which("journalctl"):
        print("COULD NOT MEASURE: no journalctl here. Run this on athena itself, not in a container.")
        return 2
    answers, failed, end = [], 0, time.monotonic() + args.minutes * 60
    while time.monotonic() < end:
        asked, t = time.time(), time.monotonic()
        try:
            with urllib.request.urlopen(args.url, timeout=300) as r:
                r.read()
            waited = time.monotonic() - t
            answers.append((asked, waited))
            if waited > SLOW_SEC:
                print(f"{datetime.now(timezone.utc):%H:%M:%S}Z waited {waited:.1f}s", flush=True)
        except OSError as exc:
            failed += 1
            print(f"failed: {exc}")
        time.sleep(max(0.0, 1 - (time.monotonic() - t)))
    time.sleep(3)  # a let-go that has just ended logs its lines within a second or two
    got = subprocess.run(["journalctl", "CONTAINER_NAME=orion-athena-hub",
                          f"--since=-{int(max(args.log_hours, READ_LOG_HOURS) * 3600)}s",
                          "-g", "hub_gc_", "-o", "short-unix", "--no-pager"], capture_output=True, text=True)
    lines = parse(got.stdout) if got.returncode == 0 else []
    code, out = summarize(answers, failed, lines, time.time(), args.log_hours)
    print("\n".join(out))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
