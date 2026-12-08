#!/usr/bin/env python3
"""Read-only: who wrote the continuity thread on recent Hub turns (Epic 4 self-echo).

For each Hub chat turn in harness_turn_trace it prints Orion's share of the PCR continuity
thread: Orion chars / (Orion + Juniper chars). When recall stamped the turn (after the Epic 4
deploy) it reads the stamp from the jsonb path run_artifact.recall_debug.continuity_authorship
(the harness-governor copy; recall_debug.pcr.continuity_authorship as a fallback), never by text
match on draft_text / final_text, which holds Orion's own prose.
For older turns it rebuilds the split from the stored digest text, and takes each line's
author from the chat_history_log row the line came from (prompt / response / client_meta),
never from the label in front of the text. Authorship rule:
services/orion-recall/app/continuity_authorship.py.

Usage:
  python3 scripts/measure_continuity_self_echo.py --since 2026-12-01T03:40 [--until ...] [--json]

Read-only. Every query goes through scripts/orion_sql_read.py: Orion's own read role
(orion_readonly), one SELECT, inside a READ ONLY transaction. Keep-up runs and Orion can run it
(or rerun the same SQL) with the same eyes. Run it after the recall / cortex-exec /
harness-governor deploy to confirm the stamp, and whenever the share needs a fresh read.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SQL_READ = [sys.executable, str(Path(__file__).resolve().parent / "orion_sql_read.py")]
FENCE = re.compile(r"```.*?```", re.DOTALL)  # closed fences only, as in continuity_authorship
PAIR = re.compile(r'^ExactUserText: "(.*?)"\s*OrionResponse: "(.*)$', re.DOTALL)
USER_ONLY = re.compile(r'^(?:Older_user_turn|ExactUserText): "(.*?)"?$', re.DOTALL)
# Continuity sources whose lines carry author tags (worker._sql_chat). Every other source's
# line is counted as unknown.
TAGGED_SOURCES = {"sql_chat"}
LABELLED = re.compile(r"^(Orion(?: \([^)]*\))?|[^:]{1,48} \(in the room, not Orion\)): (.*)$", re.DOTALL)


def _q(sql: str) -> Any:
    out = subprocess.run([*SQL_READ, sql], check=True, capture_output=True, text=True).stdout.strip()
    return json.loads(out) if out else None


def _norm(s: str) -> str:
    return " ".join(str(s or "").split()).lower()


def _resp_author(row: dict | None) -> str:
    if row is None:
        return "unknown"
    meta = row.get("m") or {}
    # Same rule as the live path (continuity_authorship.row_line_author): a peer only when
    # external_responder is an object that names a participant (Orion r2 q6).
    resp = meta.get("external_responder") if isinstance(meta, dict) else None
    if isinstance(resp, dict) and (resp.get("participant_kind") or resp.get("participant_id")):
        return "peer"
    if isinstance(meta, dict) and str(meta.get("unsolicited")).lower() == "true":
        return "orion_unprompted"
    return "orion_reply"


def _rebuild(digest: str, rows: list[dict]) -> dict:
    c = {"user": 0, "quoted": 0, "orion_reply": 0, "orion_unprompted": 0, "peer": 0, "unknown": 0, "leaked_pairs": 0,
         "unknown_source_lines": 0}
    by_prompt = [(r, _norm(r.get("p"))) for r in rows if r.get("p")]
    by_resp = [(r, _norm(r.get("r"))) for r in rows if r.get("r")]

    def find(text: str, index: list) -> dict | None:
        key = _norm(text)[:60]
        return next((r for r, n in index if key and n.startswith(key)), None)

    def add_user(text: str) -> None:
        q = sum(len(m.group(0)) for m in FENCE.finditer(text))
        c["quoted"] += q
        c["user"] += len(text) - q

    block = None
    for line in (digest or "").split("\n"):
        if line.startswith("[Lived memories"):
            block = "lived"
            continue
        if line.startswith("[Recent thread"):
            block = "thread"
            continue
        if block != "thread" or not line.startswith("- ["):
            continue
        body = line.split("] ", 1)[1] if "] " in line else ""
        source = line[3:].split(":", 1)[0].split("]", 1)[0]
        if source not in TAGGED_SOURCES:
            # A line from a source the authorship rule does not tag (falkor_chat until 2026-12-08)
            # counts as unknown, never as Juniper or Orion, so a second source cannot hide.
            c["unknown"] += len(body)
            c["unknown_source_lines"] += 1
            continue
        m = PAIR.match(body)
        if m:
            c["leaked_pairs"] += 1
            add_user(m.group(1))
            row = find(m.group(1), by_prompt) if m.group(1) else find(m.group(2), by_resp)
            author = ("peer" if row and (row.get("m") or {}).get("external_responder") else "orion_reply") if m.group(1) else _resp_author(row)
            c[author] += len(m.group(2).rstrip('"'))
            continue
        m = USER_ONLY.match(body)
        if m:
            add_user(m.group(1))
            continue
        m = LABELLED.match(body)
        if m:
            c[_resp_author(find(m.group(2), by_resp))] += len(m.group(2))
            continue
        c["unknown"] += len(body)
    orion = c["orion_reply"] + c["orion_unprompted"]
    # Same rule as continuity_authorship.measure: undefined with no Juniper words (Orion r3 q3).
    c["orion_share"] = round(orion / (orion + c["user"]), 4) if c["user"] else None
    c["outreach_only"] = bool(orion) and not c["user"]
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", required=True, help="UTC timestamp, e.g. 2026-12-01T03:40")
    ap.add_argument("--until", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    for value in (args.since, args.until):
        if value is not None:
            datetime.fromisoformat(value)  # refuses anything that is not a timestamp
    until = f"and created_at <= '{args.until}'" if args.until else ""
    traces = _q(
        "select json_agg(json_build_object('c',correlation_id,'t',created_at,"
        "'cd',run_artifact->'recall_debug'->>'continuity_digest',"
        "'stamp',coalesce(run_artifact->'recall_debug'->'continuity_authorship',"
        "run_artifact->'recall_debug'->'pcr'->'continuity_authorship')) order by created_at) "
        f"from harness_turn_trace where workflow='chat' and created_at >= '{args.since}' {until}"
    ) or []
    rows = _q(
        "select json_agg(json_build_object('p',prompt,'r',response,'m',client_meta)) from chat_history_log "
        f"where created_at >= timestamp '{args.since}' - interval '1 day'"
    ) or []
    per_turn = []
    for t in traces:
        stamp = t.get("stamp")
        if isinstance(stamp, dict):
            per_turn.append({"corr": t["c"], "at": t["t"], "from": "stamp", **stamp})
        else:
            per_turn.append({"corr": t["c"], "at": t["t"], "from": "rebuilt", **_rebuild(t.get("cd") or "", rows)})
    keys = ("user", "quoted", "orion_reply", "orion_unprompted", "peer", "unknown")
    tot = {k: sum(int(p.get(k, p.get(f"{k}_chars", 0)) or 0) for p in per_turn) for k in keys}
    orion = tot["orion_reply"] + tot["orion_unprompted"]
    shares = [p["orion_share"] for p in per_turn if p.get("orion_share") is not None]
    with_block = sum(1 for p, t in zip(per_turn, traces) if p["from"] == "stamp" or (t.get("cd") or "").strip())
    stamped = [p for p in per_turn if p["from"] == "stamp"]
    summary = {
        "turns": len(per_turn),
        # Read these three first: a 0 below means nothing to judge, never a pass (Orion r3 q1).
        "turns_with_continuity_block": with_block,
        "turns_without_continuity_block": len(per_turn) - with_block,
        "stamped_turns": len(stamped),
        "turns_with_thread": len(shares),
        "turns_no_thread": len(per_turn) - len(shares),
        # Juniper had no words in the thread: share is undefined, not a failure (Orion r3 q3).
        "turns_outreach_only": sum(1 for p in per_turn if p.get("outreach_only")),
        # Acceptance: Orion's chars against the allowance the bound computed, not share vs
        # max_share; the per-line openings can legitimately put share above max_share (r3 q2).
        "stamped_turns_over_allowance": sum(1 for p in stamped if p.get("over_allowance")),
        "stamped_turns_share_over_max": sum(
            1 for p in stamped
            if p.get("orion_share") is not None and p.get("max_share") is not None and p["orion_share"] > p["max_share"]
        ),
        "stamped_allowance_from": {
            k: sum(1 for p in stamped if p.get("bound_fired") and p.get("allowance_from") == k)
            for k in ("share", "floor", "openings")
        },
        "turns_share_zero": sum(1 for s in shares if s == 0),
        "turns_share_over_half": sum(1 for s in shares if s > 0.5),
        "orion_share_chars": round(orion / (orion + tot["user"]), 4) if orion + tot["user"] else None,
        "share_if_replies_removed": round(tot["orion_unprompted"] / (tot["orion_unprompted"] + tot["user"]), 4)
        if tot["orion_unprompted"] + tot["user"] else None,
        "turns_with_leaked_pairs": sum(1 for p in per_turn if p.get("leaked_pairs")),
        # Lines no author rule covers: rebuilt turns count lines from untagged sources, stamped
        # turns count the stamp's unknown_lines. Any non-zero value needs a look.
        "turns_with_unknown_lines": sum(
            1 for p in per_turn
            if p.get("unknown_source_lines") or p.get("unknown_lines") or p.get("unknown_chars")
            or (p["from"] == "rebuilt" and p.get("unknown"))
        ),
        "turns_bound_fired": sum(1 for p in per_turn if p.get("bound_fired")),
        **{f"{k}_chars": v for k, v in tot.items()},
    }
    if args.json:
        print(json.dumps({"summary": summary, "turns": per_turn}, default=str, indent=2))
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
