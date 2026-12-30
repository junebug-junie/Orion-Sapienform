#!/usr/bin/env python3
"""Check whether any word of a closing wonder sitting leaked into trace tables, run state, or logs.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (section 9).
Prints counts only — never prints a single word from the sitting.

Modes:
  1. Offline / CI: --needles-file <file> --haystack-file <file>
  2. Live post-deploy: --sitting-id <id> [--hub-url http://localhost:8080] [--dsn ...] [--log-file ...]
  3. Before test 2 is read: --every-closing --dsn ...

Clean is exit 0: every place was read, and none holds a word. A place that could not be read is a failure, never clean.
No clock runs it. The session that ships a change to the sittings does, and whoever reads test 2.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MIN_NEEDLE_CHARS = 18


def extract_needles(sitting_payload: dict[str, Any]) -> list[str]:
    """Pull distinctive non-trivial phrases from turns and stands to search for leaks. Never printed."""
    raw_texts: list[str] = []
    for t in sitting_payload.get("turns") or []:
        if isinstance(t, dict):
            raw_texts.append(str(t.get("shown") or ""))
            raw_texts.append(str(t.get("reply") or ""))
    for s in sitting_payload.get("stands") or []:
        if isinstance(s, dict):
            for k in ("holds", "because", "so", "would_change_it", "why_moved"):
                raw_texts.append(str(s.get(k) or ""))
    needles: list[str] = []
    seen: set[str] = set()
    for text in raw_texts:
        for line in text.splitlines():
            clean = " ".join(line.split())
            if len(clean) >= MIN_NEEDLE_CHARS:
                # Take up to 48-char slices so wrapping cannot hide a leaked sentence.
                frag = clean[:48]
                if frag not in seen:
                    seen.add(frag)
                    needles.append(frag)
    return needles


def count_hits(haystacks: Iterable[str], needles: Sequence[str]) -> int:
    hits = 0
    valid = [n for n in needles if n]
    for h in haystacks:
        text = h or ""
        if any(n in text for n in valid):
            hits += 1
    return hits


def fetch_sitting_from_hub(hub_url: str, sitting_id: str) -> dict[str, Any]:
    url = hub_url.rstrip("/") + f"/api/wonder/sittings/{sitting_id}"
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def rival_words(conn: Any, sitting_id: str) -> tuple[dict[str, Any], Any]:
    """The rivals of the position this sitting took (wonders test 2), and when the last was written. They are not Orion's words, and
    Orion may not meet them either."""
    rows = conn.execute("SELECT r.holds, r.because, r.so, r.created_at FROM wonder_rival r JOIN wonder_stand s USING (stand_id, version) "
                        "WHERE s.sitting_id = %s", (sitting_id,)).fetchall()
    return {"stands": [dict(zip(("holds", "because", "so"), row)) for row in rows]}, max((row[3] for row in rows), default=None)


# Each reads by an index: the ids of the sitting's turns and model calls, its run id, or the minutes it took. Nothing scans a table.
TRACE_SQL = {
    "harness_turn_trace": "SELECT run_artifact::text FROM harness_turn_trace WHERE correlation_id = ANY(%(ids)s)",
    "cockpit_turn_sighting": "SELECT raw::text FROM cockpit_turn_sighting WHERE correlation_id = ANY(%(ids)s)",
    "substrate_durable_run_state": "SELECT detail::text FROM substrate_durable_run_state WHERE run_id = %(run)s",
    "grammar_events": "SELECT event_json::text FROM grammar_events WHERE created_at BETWEEN %(since)s AND %(until)s",
    "orion_turn_step": "SELECT summary || ' ' || step::text FROM orion_turn_step WHERE correlation_id = ANY(%(ids)s)",
    "cognition_traces": "SELECT coalesce(final_text, '') || ' ' || coalesce(steps::text, '') || ' ' || coalesce(options::text, '') || ' ' "
                        "|| coalesce(metadata::text, '') FROM cognition_traces WHERE correlation_id = ANY(%(ids)s)",
}
CALLS_SQL = ("SELECT DISTINCT correlation_id FROM llm_call_usage WHERE route = 'wonder' AND recorded_at BETWEEN %(since)s AND %(until)s "
             "AND correlation_id IS NOT NULL LIMIT 500")
FAILED = {"rows": -1, "rows_with_a_word": -1}
READ_LIMIT_MS = 10_000
STORE_TIMEOUT_SEC = 5.0
# orion_main_store: the replies the gateway sent to be embedded, kept under the id of the call. Orion's shell can read it.
MAIN_STORE = "http://localhost:8500/api/v1/collections/96403190-eb73-42c1-a8db-0945618d6d1f"


def turn_ids(sitting_id: str) -> list[str]:
    from orion.durable_runs.turn_identity import WONDER_MAX_TURNS, wonder_turn_correlation_id

    return [wonder_turn_correlation_id(sitting_id, n) for n in range(1, WONDER_MAX_TURNS + 1)]


def scan_postgres(dsn: str, sitting_id: str, needles: Sequence[str]) -> tuple[dict[str, dict[str, int]], list[str], int]:
    """(what each table holds, the ids looked for, how many words). A read that failed is -1, so it never looks clean."""
    import psycopg

    surfaces: dict[str, dict[str, int]] = {}
    ids, words = turn_ids(sitting_id), list(needles)
    # autocommit: one read that fails leaves the others alone
    with psycopg.connect(dsn, autocommit=True, options=f"-c statement_timeout={READ_LIMIT_MS} -c default_transaction_read_only=on") as conn:
        last = None
        try:
            rivals, last = rival_words(conn, sitting_id)
            words += extract_needles(rivals)
        except Exception:  # noqa: BLE001
            surfaces["rivals_read"] = dict(FAILED)
        try:
            since, until = conn.execute("SELECT started_at, coalesce(finished_at, now()) FROM wonder_sitting WHERE sitting_id = %s",
                                        (sitting_id,)).fetchone()
            args = {"since": since, "until": max(until, last or until) + timedelta(minutes=10), "run": sitting_id}
            ids += [r[0] for r in conn.execute(CALLS_SQL, args).fetchall()]
        except Exception:  # noqa: BLE001
            surfaces["model_calls_read"] = dict(FAILED)
            args = {"since": None, "until": None, "run": sitting_id}
        for name, sql in TRACE_SQL.items():
            try:
                if args["since"] is None and "since" in sql:
                    raise LookupError("no time to look in")
                rows = [str(r[0] or "") for r in conn.execute(sql, {**args, "ids": ids}).fetchall()]
                surfaces[name] = {"rows": len(rows), "rows_with_a_word": count_hits(rows, words)}
            except Exception:  # noqa: BLE001
                surfaces[name] = dict(FAILED)
    return surfaces, ids, len(words)


def scan_main_store(url: str, ids: Sequence[str]) -> dict[str, int]:
    """One get by exact id, and no second try. A row under one of these ids is a kept reply, whatever its words are. Never search
    the text here: on 2026-12-30 one text search of this collection stopped the whole live store for nine minutes."""
    body = json.dumps({"ids": list(ids), "include": []}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/get", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=STORE_TIMEOUT_SEC) as resp:
            found = len(json.loads(resp.read().decode("utf-8"))["ids"])
        return {"rows": len(ids), "rows_with_a_word": found}
    except Exception:  # noqa: BLE001
        return dict(FAILED)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--needles-file", help="private file of words; never printed")
    ap.add_argument("--haystack-file", help="file of lines to scan in CI/offline mode")
    ap.add_argument("--sitting-id", help="live sitting id to fetch words from Hub")
    ap.add_argument("--every-closing", action="store_true", help="every closing sitting so far. Run it before test 2 is read")
    ap.add_argument("--hub-url", default=os.environ.get("ORION_DIG_HUB_URL", "http://localhost:8080"))
    ap.add_argument("--dsn", default=os.environ.get("ORION_CURIOSITY_PG_DSN", ""))
    ap.add_argument("--main-store", default=MAIN_STORE, help="url of the collection orion_main_store; empty to leave it out")
    ap.add_argument("--log-file", action="append", default=[], help="optional log files to scan")
    args = ap.parse_args(argv)

    if args.needles_file and args.haystack_file:
        needles = [ln.strip() for ln in open(args.needles_file, encoding="utf-8") if ln.strip()]
        hay = open(args.haystack_file, encoding="utf-8").read().splitlines()
        hits = count_hits(hay, needles)
        print(json.dumps({"rows": len(hay), "rows_with_a_word": hits}))
        return 0 if hits == 0 else 1

    if args.every_closing:
        if not args.dsn:
            ap.error("--every-closing needs --dsn")
        found = []
        for sid in closings(args.dsn):
            try:
                found.append(check_sitting(sid, args))
            except Exception as exc:  # noqa: BLE001 -- the others are still checked. The type only: a fault can hold words
                print(json.dumps({"sitting_id": sid, "not_read": type(exc).__name__}))
                found.append(1)
        print(json.dumps({"closings": len(found), "clean": found.count(0)}))
        return max(found, default=1)  # nothing to check is not clean
    if not args.sitting_id:
        ap.error("provide (--needles-file and --haystack-file), --sitting-id or --every-closing")
    return check_sitting(args.sitting_id, args)


def closings(dsn: str) -> list[str]:
    import psycopg

    with psycopg.connect(dsn, options=f"-c statement_timeout={READ_LIMIT_MS} -c default_transaction_read_only=on") as conn:
        return [r[0] for r in conn.execute("SELECT sitting_id FROM wonder_sitting WHERE kind = 'take_a_stand' AND started_at IS NOT NULL "
                                           "AND finished_at IS NOT NULL ORDER BY finished_at").fetchall()]


def check_sitting(sitting_id: str, args: argparse.Namespace) -> int:
    """0 only when every place was read and none holds a word of the sitting."""
    sitting = fetch_sitting_from_hub(args.hub_url, sitting_id)
    needles = extract_needles(sitting)
    checked, ids = len(needles), turn_ids(sitting_id)
    surfaces: dict[str, dict[str, int]] = {}
    if args.dsn:
        surfaces, ids, checked = scan_postgres(args.dsn, sitting_id, needles)
    if args.main_store:
        surfaces["orion_main_store"] = scan_main_store(args.main_store, ids)
    for path in args.log_file:
        lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
        surfaces[f"log:{os.path.basename(path)}"] = {
            "rows": len(lines),
            "rows_with_a_word": count_hits(lines, needles),
        }
    errors = sum(1 for v in surfaces.values() if v["rows_with_a_word"] < 0)
    total_hits = sum(v["rows_with_a_word"] for v in surfaces.values() if v["rows_with_a_word"] > 0)
    print(
        json.dumps(
            {
                "sitting_id": sitting_id,
                "needles_checked": checked,
                "surfaces": surfaces,
                "surface_errors": errors,
                "total_rows_with_a_word": total_hits,
            },
            indent=2,
        )
    )
    return 0 if (total_hits == 0 and errors == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
