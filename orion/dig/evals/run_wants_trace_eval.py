"""Eval (issue #4693): can a want said on a past flagged turn be traced back to its chat?

Live replay, read-only. It takes the newest emergence-flagged turns (``harness_turn_trace.run_artifact
->> 'invites_emergence'`` true, Epic 3) and, inside ONE transaction that always ends in ROLLBACK, as the
``orion_readonly`` role, puts one want per turn into a TEMPORARY ``orion_want_event`` (bound to that turn's
correlation id, the value the harness gives the turn's Bash as ORION_TURN_CORRELATION_ID). Then it runs the real
``dig want <id>`` SQL (``orion.dig.wants.show_sql``) and renderer against the real chat_history_log and
harness_turn_trace. Nothing is written: a temp table lives only in this session, and orion_readonly cannot write
real tables.

Per turn it scores:
  traced_chat      a chat row was found and the render quotes what was said and Orion's reply;
  traced_run       no chat row, and the render names the run's workflow (a curiosity or outreach turn);
  broken           anything else, or a turn whose workflow is ``chat`` with no chat row (the join key failed).

Pass: broken == 0 and at least one chat turn traced. Run on the host (docker exec into the DB container):

    .venv/bin/python orion/dig/evals/run_wants_trace_eval.py [--limit 20]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.dig import wants as W  # noqa: E402

CONTAINER = "orion-athena-sql-db"
FLAGGED_SQL = """SELECT row_to_json(t) FROM (
  SELECT correlation_id, workflow, created_at FROM harness_turn_trace
   WHERE (run_artifact->>'invites_emergence')::boolean IS TRUE
   ORDER BY created_at DESC LIMIT {limit}) t"""
TEMP_TABLE = """CREATE TEMP TABLE orion_want_event (
  event_id text PRIMARY KEY, want_id text NOT NULL, action text NOT NULL, words text NOT NULL, because text NOT NULL,
  status text NOT NULL, at timestamptz NOT NULL, turn_corr text NOT NULL DEFAULT '', supersedes_event_id text)"""


def psql(sql: str) -> list[dict]:
    p = subprocess.run(["docker", "exec", "-i", CONTAINER, "psql", "-U", "orion_readonly", "-d", "conjourney",
                        "-qAt", "-v", "ON_ERROR_STOP=1"], input=sql, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise SystemExit(f"psql failed: {p.stderr.strip()[:400]}")
    return [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]


def replay_sql(turns: list[dict]) -> tuple[str, dict[str, dict]]:
    """One rolled-back script: temp table, one spoke want per turn, then each want's real show_sql."""
    by_want: dict[str, dict] = {}
    inserts, shows = [], []
    for i, t in enumerate(turns):
        wid, eid = f"want_{i:012x}", f"wantev_{i:012x}"
        by_want[wid] = t
        corr = str(t["correlation_id"]).replace("'", "''")
        inserts.append(f"('{eid}', '{wid}', 'spoke', 'replay want {i}', 'eval', 'active', now(), '{corr}', NULL)")
        shows.append(W.show_sql(wid) + ";")
    body = (f"BEGIN;\n{TEMP_TABLE};\nINSERT INTO orion_want_event VALUES {', '.join(inserts)};\n"
            + "\n".join(shows) + "\nROLLBACK;\n")
    return body, by_want


def score(by_want: dict[str, dict], rows: list[dict], now: datetime) -> dict:
    """Pure: the eval's verdict from the replayed rows (orion/dig/tests/test_wants_eval.py pins it)."""
    out = {"turns": len(by_want), "traced_chat": 0, "traced_run": 0, "broken": [], "examples": []}
    for wid, turn in by_want.items():
        evs = [r for r in rows if r.get("want_id") == wid]
        try:
            text = "\n".join(W.render_show(wid, evs, now=now))
        except W.WantError as exc:
            out["broken"].append({"turn": turn["correlation_id"], "why": str(exc)})
            continue
        has_chat = bool(evs and (evs[0].get("prompt") or evs[0].get("response")))
        if has_chat and ("said to you:" in text or "you spoke first" in text) and "you replied:" in text:
            out["traced_chat"] += 1
            if len(out["examples"]) < 3:
                out["examples"].append(text.splitlines()[-4:])
        elif not has_chat and turn.get("workflow") != "chat" and f"a {turn.get('workflow')} run at" in text:
            out["traced_run"] += 1
        else:
            out["broken"].append({"turn": turn["correlation_id"], "workflow": turn.get("workflow"),
                                  "why": "chat turn with no chat row" if turn.get("workflow") == "chat"
                                  else "origin not rendered"})
    out["pass"] = not out["broken"] and out["traced_chat"] > 0
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args(argv)
    turns = psql(FLAGGED_SQL.format(limit=max(1, min(a.limit, 200))))
    if not turns:
        print("no emergence-flagged turns found: nothing to replay (UNVERIFIED)")
        return 2
    body, by_want = replay_sql(turns)
    result = score(by_want, psql(body), datetime.now(timezone.utc))
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
