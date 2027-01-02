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
# scope is the kind of claim: id-scoped rows belong to this sitting; window-scoped rows only share its minutes.
TRACE_SQL = {
    "harness_turn_trace": "SELECT run_artifact::text FROM harness_turn_trace WHERE correlation_id = ANY(%(ids)s)",
    "cockpit_turn_sighting": "SELECT raw::text, coalesce(summary::text, '') FROM cockpit_turn_sighting WHERE correlation_id = ANY(%(ids)s)",
    "substrate_durable_run_state": "SELECT detail::text FROM substrate_durable_run_state WHERE run_id = %(run)s",
    "grammar_events": "SELECT event_json::text FROM grammar_events WHERE created_at BETWEEN %(since)s AND %(until)s",
    "orion_turn_step": "SELECT summary || ' ' || step::text FROM orion_turn_step WHERE correlation_id = ANY(%(ids)s)",
    "cognition_traces": "SELECT coalesce(final_text, '') || ' ' || coalesce(steps::text, '') || ' ' || coalesce(options::text, '') || ' ' "
                        "|| coalesce(metadata::text, '') FROM cognition_traces WHERE correlation_id = ANY(%(ids)s)",
}
SURFACE_SCOPE = {
    "harness_turn_trace": "id",
    "cockpit_turn_sighting": "id",
    "substrate_durable_run_state": "run",
    "grammar_events": "window",
    "orion_turn_step": "id",
    "cognition_traces": "id",
    "orion_main_store": "id",
}
# Words that left on purpose. Counted beside the leak total, never inside it.
INTENDED_WANT_SQL = (
    "SELECT coalesce(words, '') || ' ' || coalesce(because, '') FROM orion_want_event "
    "WHERE turn_corr = ANY(%(ids)s) OR want_id = ("
    "SELECT made_want_id FROM wonder_sitting WHERE sitting_id = %(run)s AND made_want_id IS NOT NULL)"
)
CONCERN_MARK = "curiosity_wonder"
CALLS_SQL = ("SELECT DISTINCT correlation_id FROM llm_call_usage WHERE route = 'wonder' AND recorded_at BETWEEN %(since)s AND %(until)s "
             "AND correlation_id IS NOT NULL LIMIT 500")


def split_cockpit_rows(fetched: Sequence[Any]) -> tuple[list[str], list[str]]:
    """Leak rows, then intended concern-hop rows. A concern hop carries sitting words on purpose."""
    leak_rows: list[str] = []
    intended_rows: list[str] = []
    for raw, summary in fetched:
        text = f"{raw or ''} {summary or ''}"
        (intended_rows if CONCERN_MARK in text else leak_rows).append(text)
    return leak_rows, intended_rows

FAILED = {"rows": -1, "rows_with_a_word": -1}
READ_LIMIT_MS = 10_000
STORE_TIMEOUT_SEC = 5.0
# orion_main_store: the replies the gateway sent to be embedded, kept under the id of the call. Orion's shell can read it.
MAIN_STORE = "http://localhost:8500/api/v1/collections/96403190-eb73-42c1-a8db-0945618d6d1f"


def default_dsn() -> str:
    """Host shipping DSN. Hub's login cannot read llm_call_usage, grammar_events, or cognition_traces.

    Root .env POSTGRES_URI names a docker hostname the host cannot resolve, so this uses the same
    localhost:55432 postgres login as the other host checks.
    """
    explicit = os.environ.get("ORION_WONDER_TRACE_DSN") or ""
    if explicit:
        return explicit
    host = os.environ.get("ORION_PG_HOST", "localhost")
    port = os.environ.get("ORION_PG_PORT", "55432")
    user = os.environ.get("ORION_PG_USER", "postgres")
    password = os.environ.get("ORION_PG_PASSWORD", os.environ.get("PGPASSWORD", "postgres"))
    db = os.environ.get("ORION_PG_DB", "conjourney")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def turn_ids_from_run(sitting_id: str, run_correlation_id: str, leases: Sequence[tuple[str, int]],
                      fences: Sequence[int] = (0,)) -> list[str]:
    """Harness turn ids of one sitting. Hub hashes the durable run's turn id, not the sitting id."""
    from orion.durable_runs.turn_identity import (
        WONDER_MAX_TURNS, durable_turn_correlation_id, wonder_turn_correlation_id,
    )

    ids: list[str] = []
    seen: set[str] = set()
    for lease_id, generation in leases:
        for fence in fences:
            turn_corr = durable_turn_correlation_id(
                sitting_id, run_correlation_id, str(lease_id), int(generation), int(fence),
            )
            for item in (turn_corr, *(wonder_turn_correlation_id(turn_corr, n) for n in range(1, WONDER_MAX_TURNS + 1))):
                if item not in seen:
                    seen.add(item)
                    ids.append(item)
    return ids


def turn_ids(sitting_id: str) -> list[str]:
    """Kept for callers that have no database. Live checks use lookup_turn_ids."""
    from orion.durable_runs.turn_identity import WONDER_MAX_TURNS, wonder_turn_correlation_id

    return [wonder_turn_correlation_id(sitting_id, n) for n in range(1, WONDER_MAX_TURNS + 1)]


def lookup_turn_ids(conn: Any, sitting_id: str) -> list[str]:
    """Ids the sitting's turns actually carried: GPU hold identity, then wonder turn hashes."""
    from orion.gpu_pool.client import durable_run_holder

    holder = durable_run_holder(sitting_id)
    # Hub dispatched the wonder run with correlation_id = sitting id. Durable-runs stores a UUID on the
    # state row, because a sitting id is not a UUID. Live turns hash the sitting id, not that UUID.
    run_corrs = [sitting_id]
    run_rows = conn.execute(
        "SELECT DISTINCT correlation_id FROM substrate_durable_run_state WHERE run_id = %s AND correlation_id IS NOT NULL",
        (sitting_id,),
    ).fetchall()
    for row in run_rows:
        item = str(row[0]) if row and row[0] else ""
        if item and item not in run_corrs:
            run_corrs.append(item)
    leases = [(str(r[0]), int(r[1] or 0)) for r in conn.execute(
        "SELECT lease_id, generation FROM gpu_pool_leases WHERE holder = %s", (holder,),
    ).fetchall()]
    fences = [0]
    try:
        extra = conn.execute(
            "SELECT DISTINCT coalesce((detail->>'turn_fence')::int, 0) FROM substrate_durable_run_state "
            "WHERE run_id = %s AND detail->>'turn_fence' IS NOT NULL",
            (sitting_id,),
        ).fetchall()
        fences = sorted({0, *(int(r[0]) for r in extra if r and r[0] is not None)})
    except Exception:  # noqa: BLE001 -- a missing fence key is not a failed check
        fences = [0]
    ids: list[str] = []
    seen: set[str] = set()
    for run_corr in run_corrs:
        for item in turn_ids_from_run(sitting_id, run_corr, leases, fences):
            if item not in seen:
                seen.add(item)
                ids.append(item)
    try:
        for row in conn.execute(
            "SELECT DISTINCT correlation_id FROM llm_call_usage WHERE holder = %s AND correlation_id IS NOT NULL",
            (holder,),
        ).fetchall():
            item = str(row[0])
            if item not in seen:
                seen.add(item)
                ids.append(item)
    except Exception:  # noqa: BLE001 -- lease-derived ids still stand; a failed later read is reported per surface
        pass
    return ids


def scan_postgres(dsn: str, sitting_id: str, needles: Sequence[str]) -> tuple[dict[str, dict[str, int]], list[str], int]:
    """(what each table holds, the ids looked for, how many words). A read that failed is -1, so it never looks clean."""
    import psycopg

    surfaces: dict[str, dict[str, int]] = {}
    ids, words = [], list(needles)
    # autocommit: one read that fails leaves the others alone
    with psycopg.connect(dsn, autocommit=True, options=f"-c statement_timeout={READ_LIMIT_MS} -c default_transaction_read_only=on") as conn:
        last = None
        try:
            rivals, last = rival_words(conn, sitting_id)
            words += extract_needles(rivals)
        except Exception:  # noqa: BLE001
            surfaces["rivals_read"] = dict(FAILED)
        try:
            ids = lookup_turn_ids(conn, sitting_id)
            if not ids:
                raise LookupError("no turn ids for this sitting")
        except Exception:  # noqa: BLE001
            surfaces["turn_ids_read"] = dict(FAILED)
            ids = []
        try:
            since, until = conn.execute("SELECT started_at, coalesce(finished_at, now()) FROM wonder_sitting WHERE sitting_id = %s",
                                        (sitting_id,)).fetchone()
            args = {"since": since, "until": max(until, last or until) + timedelta(minutes=10), "run": sitting_id}
            ids += [r[0] for r in conn.execute(CALLS_SQL, args).fetchall() if r[0] not in ids]
        except Exception:  # noqa: BLE001
            surfaces["model_calls_read"] = dict(FAILED)
            args = {"since": None, "until": None, "run": sitting_id}
        for name, sql in TRACE_SQL.items():
            try:
                if args["since"] is None and "since" in sql:
                    raise LookupError("no time to look in")
                fetched = conn.execute(sql, {**args, "ids": ids}).fetchall()
                if name == "cockpit_turn_sighting":
                    leak_rows, intended_rows = split_cockpit_rows(fetched)
                    surfaces[name] = {
                        "rows": len(leak_rows),
                        "rows_with_a_word": count_hits(leak_rows, words),
                        "scope": SURFACE_SCOPE[name],
                        "intended_concern_rows": len(intended_rows),
                    }
                else:
                    rows = [str(r[0] or "") for r in fetched]
                    surfaces[name] = {
                        "rows": len(rows),
                        "rows_with_a_word": count_hits(rows, words),
                        "scope": SURFACE_SCOPE[name],
                    }
            except Exception:  # noqa: BLE001
                surfaces[name] = dict(FAILED)
        try:
            want_rows = [str(r[0] or "") for r in conn.execute(INTENDED_WANT_SQL, {**args, "ids": ids}).fetchall()]
            surfaces["intended_want_road"] = {
                "rows": len(want_rows),
                "rows_with_a_word": count_hits(want_rows, words),
                "scope": "intended",
            }
        except Exception:  # noqa: BLE001
            surfaces["intended_want_road"] = dict(FAILED)
    return surfaces, ids, len(words)


def scan_main_store(url: str, ids: Sequence[str]) -> dict[str, int]:
    """One get by exact id, and no second try. A row under one of these ids is a kept reply, whatever its words are. Never search
    the text here: on 2026-12-30 one text search of this collection stopped the whole live store for nine minutes."""
    body = json.dumps({"ids": list(ids), "include": []}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/get", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=STORE_TIMEOUT_SEC) as resp:
            found = len(json.loads(resp.read().decode("utf-8"))["ids"])
        return {"rows": len(ids), "rows_with_a_word": found, "scope": SURFACE_SCOPE["orion_main_store"]}
    except Exception:  # noqa: BLE001
        return dict(FAILED)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--needles-file", help="private file of words; never printed")
    ap.add_argument("--haystack-file", help="file of lines to scan in CI/offline mode")
    ap.add_argument("--sitting-id", help="live sitting id to fetch words from Hub")
    ap.add_argument("--every-closing", action="store_true", help="every closing sitting so far. Run it before test 2 is read")
    ap.add_argument("--hub-url", default=os.environ.get("ORION_DIG_HUB_URL", "http://localhost:8080"))
    ap.add_argument("--dsn", default=None, help="Postgres DSN that can read the trace tables. Default: host postgres, not Hub's login. Pass empty to skip.")
    ap.add_argument("--main-store", default=MAIN_STORE, help="url of the collection orion_main_store; empty to leave it out")
    ap.add_argument("--log-file", action="append", default=[], help="optional log files to scan")
    args = ap.parse_args(argv)

    if args.needles_file and args.haystack_file:
        needles = [ln.strip() for ln in open(args.needles_file, encoding="utf-8") if ln.strip()]
        hay = open(args.haystack_file, encoding="utf-8").read().splitlines()
        hits = count_hits(hay, needles)
        print(json.dumps({"rows": len(hay), "rows_with_a_word": hits}))
        return 0 if hits == 0 else 1

    if args.dsn is None:
        args.dsn = default_dsn()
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
    checked, ids = len(needles), []
    surfaces: dict[str, dict[str, int]] = {}
    if args.dsn:
        surfaces, ids, checked = scan_postgres(args.dsn, sitting_id, needles)
    elif args.main_store:
        surfaces["turn_ids_read"] = dict(FAILED)
    if args.main_store:
        surfaces["orion_main_store"] = scan_main_store(args.main_store, ids)
    for path in args.log_file:
        lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
        surfaces[f"log:{os.path.basename(path)}"] = {
            "rows": len(lines),
            "rows_with_a_word": count_hits(lines, needles),
            "scope": "log",
        }
    leak_names = [n for n in surfaces if n != "intended_want_road"]
    errors = sum(1 for n in leak_names if surfaces[n]["rows_with_a_word"] < 0)
    if surfaces.get("intended_want_road", {}).get("rows_with_a_word", 0) < 0:
        errors += 1
    total_hits = sum(
        surfaces[n]["rows_with_a_word"] for n in leak_names if surfaces[n]["rows_with_a_word"] > 0
    )
    empty_reads = sum(1 for n in leak_names if surfaces[n].get("rows") == 0)
    concern_rows = surfaces.get("cockpit_turn_sighting", {}).get("intended_concern_rows")
    if concern_rows not in (None, 0, 2):
        errors += 1
    print(
        json.dumps(
            {
                "sitting_id": sitting_id,
                "needles_checked": checked,
                "turn_ids_used": len(ids),
                "id_sources": "GPU hold hashed with the sitting id as the run correlation; stored durable-run UUID also tried; llm_call_usage holder ids",
                "surfaces": surfaces,
                "surface_errors": errors,
                "empty_reads": empty_reads,
                "total_rows_with_a_word": total_hits,
                "claim": "leak surfaces only; intended want and concern roads are labeled, not counted as leaks",
            },
            indent=2,
        )
    )
    return 0 if (total_hits == 0 and errors == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
