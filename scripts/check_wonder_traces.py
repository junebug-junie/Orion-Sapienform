#!/usr/bin/env python3
"""Check whether any word of a closing wonder sitting leaked into trace tables, run state, or logs.

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (section 9).
Prints counts only — never prints a single word from the sitting.

Modes:
  1. Offline / CI: --needles-file <file> --haystack-file <file>
  2. Live post-deploy: --sitting-id <id> [--hub-url http://localhost:8080] [--dsn ...] [--log-file ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from typing import Any, Iterable, Sequence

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


def rival_words(dsn: str, sitting_id: str) -> dict[str, Any]:
    """The rivals of the position this sitting took (wonders test 2). They are not Orion's words, and Orion may not meet them either."""
    import psycopg

    with psycopg.connect(dsn) as conn:
        rows = conn.execute("SELECT r.holds, r.because, r.so FROM wonder_rival r JOIN wonder_stand s USING (stand_id, version) "
                            "WHERE s.sitting_id = %s", (sitting_id,)).fetchall()
    return {"stands": [dict(zip(("holds", "because", "so"), row)) for row in rows]}


def scan_postgres(dsn: str, needles: Sequence[str]) -> dict[str, dict[str, int]]:
    import psycopg

    surfaces: dict[str, dict[str, int]] = {}
    queries = {
        "harness_turn_trace": "SELECT run_artifact::text FROM harness_turn_trace WHERE created_at > now() - interval '7 days'",
        "cockpit_turn_sighting": "SELECT raw::text FROM cockpit_turn_sighting WHERE ts > now() - interval '7 days'",
        "substrate_durable_run_state": "SELECT detail::text FROM substrate_durable_run_state WHERE generated_at > now() - interval '7 days'",
        "grammar_events": "SELECT payload_json::text FROM grammar_events WHERE created_at > now() - interval '7 days'",
        "orion_turn_step": "SELECT step_json::text FROM orion_turn_step WHERE created_at > now() - interval '7 days'",
        "cognition_traces": "SELECT final_text || ' ' || coalesce(steps::text, '') FROM cognition_traces WHERE created_at > now() - interval '7 days'",
    }
    with psycopg.connect(dsn) as conn:
        for name, sql in queries.items():
            try:
                rows = [str(r[0] or "") for r in conn.execute(sql).fetchall()]
                surfaces[name] = {"rows": len(rows), "rows_with_a_word": count_hits(rows, needles)}
            except Exception:  # noqa: BLE001
                surfaces[name] = {"rows": -1, "rows_with_a_word": -1}
    return surfaces


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--needles-file", help="private file of words; never printed")
    ap.add_argument("--haystack-file", help="file of lines to scan in CI/offline mode")
    ap.add_argument("--sitting-id", help="live sitting id to fetch words from Hub")
    ap.add_argument("--hub-url", default=os.environ.get("ORION_DIG_HUB_URL", "http://localhost:8080"))
    ap.add_argument("--dsn", default=os.environ.get("ORION_CURIOSITY_PG_DSN", ""))
    ap.add_argument("--log-file", action="append", default=[], help="optional log files to scan")
    args = ap.parse_args(argv)

    if args.needles_file and args.haystack_file:
        needles = [ln.strip() for ln in open(args.needles_file, encoding="utf-8") if ln.strip()]
        hay = open(args.haystack_file, encoding="utf-8").read().splitlines()
        hits = count_hits(hay, needles)
        print(json.dumps({"rows": len(hay), "rows_with_a_word": hits}))
        return 0 if hits == 0 else 1

    if not args.sitting_id:
        ap.error("provide either (--needles-file and --haystack-file) or --sitting-id")

    sitting = fetch_sitting_from_hub(args.hub_url, args.sitting_id)
    needles = extract_needles(sitting)
    surfaces: dict[str, dict[str, int]] = {}
    if args.dsn:
        try:
            needles += extract_needles(rival_words(args.dsn, args.sitting_id))
        except Exception:  # noqa: BLE001 -- counted as an error below, so a login that can not read them never reads as clean
            surfaces["rivals_read"] = {"rows": -1, "rows_with_a_word": -1}
        surfaces.update(scan_postgres(args.dsn, needles))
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
                "sitting_id": args.sitting_id,
                "needles_checked": len(needles),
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
