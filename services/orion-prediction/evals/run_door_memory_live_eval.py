"""Does remembering each door make Orion's live move chances better? Reads bets, stores nothing.

Every bet keeps the counts it was priced with, so each one can be priced again without its door's own
history. Same rule as the live verdict (app/action_bets.py): one pair per session, squared error, at
least 20 sessions, p < 0.05. Only doors that already had history are scored; elsewhere the two agree.

  psql ... -Atc "SELECT row_to_json(t) FROM (SELECT bet_id, session_id, placed_at, place, counts, result
    FROM prediction_action_bet WHERE domain = 'retro:zelda' AND skill = 'traverse' AND place IS NOT NULL
    AND result IN ('success', 'failure')) t" | PYTHONPATH=../..:. python evals/run_door_memory_live_eval.py
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

SERVICE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVICE), str(SERVICE.parents[1])]

from app.action_bets import _paired_verdict, model_p_from_counts  # noqa: E402


def without_door(row: dict) -> float:
    return model_p_from_counts([c for c in row["counts"] if c["level"] != "place"])


def door_history(row: dict) -> float:
    return sum(c["successes"] + c["failures"] for c in row["counts"] if c["level"] == "place")


def judge(rows: list[dict]) -> dict:
    """Overworld and dungeon doors apart: ``zelda:0:...`` against every other door name."""
    out = {}
    for where, inside in (("overworld", False), ("dungeons", True)):
        mine = [r for r in rows if r["place"].startswith("zelda:0:") != inside]
        known = [r for r in mine if door_history(r) > 0]
        v = _paired_verdict(known, lambda r: model_p_from_counts(r["counts"]), without_door, "with_door", "without_door")
        err = lambda p: round(sum((p(r) - (r["result"] == "success")) ** 2 for r in known) / len(known), 4) if known else None
        out[where] = {"bets": len(mine), "failed": sum(r["result"] == "failure" for r in mine),
                      "error_with_door": err(lambda r: model_p_from_counts(r["counts"])), "error_without_door": err(without_door), **v}
    return out


if __name__ == "__main__":
    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    for r in rows:
        r["placed_at"] = datetime.fromisoformat(r["placed_at"])
    print(json.dumps(judge(rows), indent=1))
