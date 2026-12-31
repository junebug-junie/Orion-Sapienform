#!/usr/bin/env python3
"""Did the retention deletes finish in time? Counts the sql-writer's own log lines, per table.

The log is in the system journal, so it outlives a container rebuild. The journal keeps only about
15 hours (measured 2026-12-31), so save a day in two halves and give both files:

    journalctl CONTAINER_NAME=orion-athena-sql-writer --since "12 hours ago" -o short-iso-precise --utc --no-pager | grep _retention_ > half1.log
    python3 services/orion-sql-writer/scripts/retention_report.py half1.log half2.log

Read-only: it opens the files it is given and nothing else. Exit 0 = PASS, 1 = REOPEN, 2 = TOO_SHORT.
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from datetime import datetime

# Chosen by judgement on 2026-12-31, before the new delete ran live. Do not move them afterwards.
MIN_RUNS = 1000  # about one day of cycles
MAX_FAILED = {"grammar_events": 0.02, "grammar_edges": 0.01, "grammar_atoms": 0.01, "substrate_organ_emissions": 0.01}
MAX_FAILED_DURING_LABEL_CHECK = 0.10  # grammar_events only
MAX_BATCH_P95_SEC = 5.0  # grammar_events only: half its 10 s statement timeout

_RUN = re.compile(r"grammar_truth - (\w+?)_retention_(failed|complete) ")
_BATCH = re.compile(r"grammar_truth - (\w+?)_retention_batch .*batch_sec=([\d.]+)")


def during_label_check(at: datetime) -> bool:
    """The label check starts at :17 of even UTC hours and takes about 6 minutes."""
    return at.hour % 2 == 0 and 17 <= at.minute <= 23


def p95(values: list[float]) -> float | None:
    return sorted(values)[min(len(values) - 1, int(0.95 * len(values)))] if values else None


def summarize(lines) -> dict:
    runs: dict = defaultdict(lambda: {"failed": 0, "complete": 0, "batch_sec": []})
    label = {"failed": 0, "complete": 0}
    for line in set(lines):  # overlapping files must not count a run twice
        if run := _RUN.search(line):
            table, outcome = run.groups()
            runs[table][outcome] += 1
            if table == "grammar_events" and during_label_check(datetime.fromisoformat(line.split()[0])):
                label[outcome] += 1
        elif batch := _BATCH.search(line):
            runs[batch[1]]["batch_sec"].append(float(batch[2]))
    return {"runs": dict(runs), "label_check": label}


def _share(counts: dict) -> float:
    total = counts["failed"] + counts["complete"]
    return counts["failed"] / total if total else 0.0


def verdict(summary: dict) -> tuple[str, list[str]]:
    runs, label = summary["runs"], summary["label_check"]
    short = [t for t in MAX_FAILED if t not in runs or runs[t]["failed"] + runs[t]["complete"] < MIN_RUNS]
    over = [f"{t} failed {_share(runs[t]):.1%}, limit {cap:.0%}" for t, cap in MAX_FAILED.items() if t in runs and _share(runs[t]) > cap]
    if _share(label) > MAX_FAILED_DURING_LABEL_CHECK:
        over.append(f"grammar_events failed {_share(label):.1%} during the label check, limit {MAX_FAILED_DURING_LABEL_CHECK:.0%}")
    slow = p95(runs.get("grammar_events", {}).get("batch_sec", []))
    if slow is None:
        short.append("grammar_events batch_sec")
    elif slow > MAX_BATCH_P95_SEC:
        over.append(f"grammar_events batch p95 {slow:.2f} s, limit {MAX_BATCH_P95_SEC:.0f} s")
    if short or label["failed"] + label["complete"] == 0:
        return "TOO_SHORT", over + [f"not enough lines: {', '.join(short) or 'label check'}"]
    return ("REOPEN" if over else "PASS"), over


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    lines: list[str] = []
    for path in paths:
        with open(path, errors="replace") as fh:
            lines.extend(fh)
    summary = summarize(lines)
    for table, r in sorted(summary["runs"].items()):
        slow = p95(r["batch_sec"])
        print(f"{table:34} failed {r['failed']:5} complete {r['complete']:5} ({_share(r):6.1%}) batch p95 {'-' if slow is None else f'{slow:.2f} s'}")
    label = summary["label_check"]
    print(f"grammar_events during the label check: failed {label['failed']} complete {label['complete']} ({_share(label):.1%})")
    word, why = verdict(summary)
    print("\n".join([word, *why]))
    return {"PASS": 0, "REOPEN": 1}.get(word, 2)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
