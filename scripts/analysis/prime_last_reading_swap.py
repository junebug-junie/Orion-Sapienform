#!/usr/bin/env python3
"""What would Prime's frame lose if the standing picture took the place of YOUR LAST READING? (PR #5924, Orion's second review.) Read-only.

    .venv/bin/python scripts/analysis/prime_last_reading_swap.py --hours 24     # on athena

Takes Prime's real frames out of the bus recording (orion-bus-mirror keeps about a day) and asks of each concern id that YOUR LAST READING
names: does another section of the same frame name it too? One that does not would be gone with the last reading. It prints counts, never text.

BEFORE THE SWITCH ONLY. Once the comparison runs (UNDERSTANDING_REACHES_PRIME_ENABLED), a thought with a last reading is one the picture was
held back from, so this count, read twice, would tell the group of the thought between. It refuses as soon as a thought was offered a picture,
and when that cannot be read.

No model is called. This says what leaves the frame, not whether Prime would then pick something else. That needs a replay through the model
on chat's card, which leaves rows of its own; it was not run.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import prime_picture_holdback  # noqa: E402
from orion.understanding.picture import LAST_READING_HEADER  # noqa: E402

RECORDING = "/mnt/postgres/bus-mirror/data/bus_mirror.sqlite"
CHANNEL = "orion:exec:request:LLMGatewayService"
CONCERN_ID = re.compile(r"\b[0-9a-f]{16}\b")
# A section starts with its name in capitals. Prime's own words may hold an empty line, so an empty line does not end the reading.
_READING = re.compile(rf"^{re.escape(LAST_READING_HEADER)}:\n(.*?)(?=\n+[A-Z][A-Z ',?]{{8,}}[^\n]*:|\Z)", re.M | re.S)


def only_in_the_reading(frame: str) -> Optional[tuple[set[str], set[str]]]:
    """(ids the last reading names, those that no other section names), or None when the frame has no last reading."""
    found = _READING.search(frame)
    if found is None:
        return None
    named = set(CONCERN_ID.findall(found.group(1)))
    return named, named - set(CONCERN_ID.findall(frame[:found.start()] + frame[found.end():]))


def text(frames: Iterable[str]) -> str:
    got = [g for g in map(only_in_the_reading, frames) if g is not None]
    if not got:
        return "No frame of Prime's with a last reading was found."
    named, only = sum(len(n) for n, _ in got), sum(len(o) for _, o in got)
    return (f"frames with a last reading: {len(got)}; it names a concern in {sum(bool(n) for n, _ in got)}. Names in all: {named}; "
            f"named nowhere else in the same frame: {only}, in {sum(bool(o) for _, o in got)} frames.")


def frames(path: str, since: datetime, budget_sec: float) -> Iterator[str]:
    """Prime's frames, newest first. A page at a time, so no read holds the recording back; the channel is read before the message."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    # Two reads: both in one would go through the whole table.
    first, last = (conn.execute(f"SELECT {f}(rowid) FROM bus_events").fetchone()[0] or 0 for f in ("min", "max"))
    began, seen = time.monotonic(), set()
    for top in range(last, first - 1, -2000):
        rows = conn.execute("SELECT timestamp, CASE WHEN channel = ? THEN envelope_json END FROM bus_events WHERE rowid > ? AND rowid <= ? "
                            "ORDER BY rowid DESC", (CHANNEL, top - 2000, top)).fetchall()
        for at, body in rows:
            if body and datetime.fromisoformat(at) >= since and LAST_READING_HEADER in body:
                frame = str(((json.loads(body).get("payload") or {}).get("messages") or [{}])[-1].get("content") or "")
                if _READING.search(frame) and "WHAT CHANGED SINCE YOUR LAST THOUGHT" in frame and frame not in seen:  # a second try sends the same one
                    seen.add(frame)
                    yield frame
        if rows and datetime.fromisoformat(rows[-1][0]) < since:
            return
        if time.monotonic() - began > budget_sec:
            print(f"stopped after {budget_sec:.0f} s, at {rows[-1][0] if rows else top}: older frames are not in the count", file=sys.stderr)
            return


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recording", default=RECORDING)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--budget-sec", type=float, default=1200.0)
    args = ap.parse_args(argv)
    if any(d["offered"] or d["unknown"] for d in prime_picture_holdback.read_offered(int(args.hours // 24) + 2)):
        raise SystemExit("REFUSED: a thought was offered the picture, or that is not known. This count would tell which group it was in.")
    print(text(frames(args.recording, datetime.now(timezone.utc) - timedelta(hours=args.hours), args.budget_sec)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
