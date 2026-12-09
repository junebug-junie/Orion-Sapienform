"""Replay a stored turn's tool steps through the source_fetches tracker (issue #4506).

Read-only. Feeds the motor steps Hub saved in ``cockpit_turn_sighting`` (stage
``motor_hop``, ``raw.step``) through ``ReadingReceiptTracker`` with internal
reads on, and prints what this code would record: rows per kind, Bash
tool_uses, and tool_uses that hold more than one invocation. Compare with what
the live governor stored in ``harness_turn_trace.run_artifact->'source_fetches'``.

Usage (one line; psql emits one JSON step per line):

    docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "SELECT raw->'step' FROM cockpit_turn_sighting WHERE correlation_id='<corr>' AND stage='motor_hop' ORDER BY seq" | python -m orion.harness.evals.internal_source_fetches_replay
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any, Iterable

from orion.harness.reading_receipts import ReadingReceiptTracker


def replay(steps: Iterable[dict[str, Any]]) -> dict[str, Any]:
    tracker = ReadingReceiptTracker(None, record_internal_reads=True)
    for step in steps:
        if isinstance(step, dict):
            tracker.observe(step)
    rows = [r for r in tracker.source_fetches() if r.kind in ("dig", "self_model")]
    per_tool_use = Counter(r.tool_use_id for r in rows)
    return {
        "rows_by_kind": dict(sorted(Counter(r.kind for r in rows).items())),
        "tool_uses": len(per_tool_use),
        "multi_invocation_tool_uses": sum(1 for n in per_tool_use.values() if n > 1),
        "rows": [
            {"kind": r.kind, "tool_use_id": r.tool_use_id,
             "invocation_index": r.invocation_index, "url": r.url[:160]}
            for r in rows
        ],
    }


def _lines(stream) -> Iterable[dict[str, Any]]:
    for line in stream:
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except ValueError:
            continue


def main() -> int:
    print(json.dumps(replay(_lines(sys.stdin)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
