#!/usr/bin/env python3
"""Replay the core-page flattening guard (issue #3553) over every stored version of each page.

Read-only. For each page and each version vN (N >= 2) it asks: what would the guard have said if it
had run when vN was folded? Prints counts, version numbers and flag names only, never page text, so
the output can go in a PR or issue on the public repo.

Usage:
    POSTGRES_URI=postgresql://... python3 scripts/core_page_guard_replay.py [--pages juniper,origin,lately] [--json]

Approximations (the live fold is exact, the replay is not):
- "Servable at fold time" uses each record's current status and the time it changed (removed_at,
  invalid_at/updated_at). A record whose status flipped twice reads only the last flip.
- The pin check needs the fold's own sources, which are not stored. The replay counts a quote as
  still held when any record cited by the previous or new version holds it and was servable then. A
  page with a rolling source window (page:lately) can read "would reject" where the live fold, whose
  record left the window, would read "released".
- Vetoes: none exist yet (the Hub page view writes them, #3588).
- `--live-sources`: for the newest version only, run the page's own source SQL now and use those
  sources, as the live fold does. Exact only when the newest version was folded today and nothing it
  reads changed since.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.memory.pages.fold import PageSource, juniper_words  # noqa: E402
from orion.memory.pages.guard_sql import (  # noqa: E402
    PROMPT_QUOTES_SQL, episode_ids, prompt_quotes_from_rows, with_prompt_quotes,
)
from orion.memory.pages.guard import guard_report, page_refs, pin_check  # noqa: E402
from orion.memory.pages.guard_sql import (  # noqa: E402
    HISTORY_SQL, RECORD_SQL, REVIEWED_SQL, history_params, ids_by_kind, records_from_rows, versions_from_rows,
)


def load(conn, concept_id: str):
    from psycopg.rows import dict_row

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(HISTORY_SQL, history_params(concept_id))
        versions = versions_from_rows(cur.fetchall())
        refs = [r for v in versions for r in page_refs(v.content)]
        rows = []
        for kind, ids in ids_by_kind(refs, queryable=True).items():
            cur.execute(RECORD_SQL[kind], {"ids": ids})
            rows.extend(cur.fetchall())
    reviewed = None
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(REVIEWED_SQL, history_params(concept_id))
            row = cur.fetchone()
            reviewed = int(row["version"]) if row else None
    except Exception:  # noqa: BLE001 -- review table not migrated yet
        conn.rollback()
    return versions, records_from_rows(refs, rows), reviewed


def load_prompt_quotes(conn, refs) -> dict:
    """Verified chat_prompt evidence quotes of the episode memories among ``refs`` (Juniper's own words)."""
    from psycopg.rows import dict_row

    ids = episode_ids(refs)
    if not ids:
        return {}
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(PROMPT_QUOTES_SQL, {"ids": ids})
        return prompt_quotes_from_rows(cur.fetchall())


def live_sources(conn, concept_id: str):
    """The page's own sources, as its fold would read them now."""
    from psycopg.rows import dict_row

    from orion.memory.pages.registry import FOLD_SPECS

    spec = next(s for s in FOLD_SPECS.values() if s.concept_id == concept_id)
    rows = {}
    with conn.cursor(row_factory=dict_row) as cur:
        for name, sql in spec.source_sql.items():
            cur.execute(sql)
            rows[name] = cur.fetchall()
    return spec.sources(rows)


def record_sources(refs, records, at, quotes=None):
    """Cited records servable at ``at``, as pin sources. Juniper's words: by kind, and for an episode
    memory its verified chat_prompt evidence quotes (``quotes``: ref -> quotes)."""
    quotes = quotes or {}
    out = []
    for r in dict.fromkeys(refs):
        rec = records.get(r)
        if rec is None or not rec.servable_at(at):
            continue
        kind = r.split(":", 1)[0]
        out.append(PageSource(ref=r, kind=kind, text=rec.text, label="",
                              juniper_words=juniper_words(kind, rec.text, quotes.get(r, ()))))
    return out


def replay_page(concept_id: str, versions, records, reviewed, newest_sources=None, rolling_window=False,
                quotes=None):
    out = []
    for i, new in enumerate(versions):
        history = versions[:i]
        prev = history[-1] if history else None
        pins = None
        source_refs = None
        live = newest_sources is not None and i == len(versions) - 1
        if prev is not None:
            if live:
                held = list(newest_sources)
                source_refs = {s.ref for s in newest_sources}
            else:
                held = record_sources(page_refs(prev.content) + page_refs(new.content), records, new.created_at, quotes)
            pins = pin_check(prev.content, new.content, held)
        report = guard_report(concept_id, new, history, reviewed_version=reviewed, records=records, pins=pins,
                              source_refs=source_refs, rolling_window=rolling_window)
        p, a = report.previous, report.fixed_anchor
        out.append({
            "version": new.version, "date": new.created_at.date().isoformat(), "chars": new.chars,
            "cites": len(page_refs(new.content)), "flags": report.flags, "shrink_run": report.shrink_run,
            "prev_similarity": round(p.similarity, 3) if p else None,
            "prev_cites_dropped": len(p.cites_dropped) if p else 0,
            "prev_cites_lost": len(p.cites_dropped_uncorrected) if p else 0,
            "prev_cites_recited": len(p.cites_recited) if p else 0,
            "prev_cites_left_sources": len(p.cites_left_sources) if p else 0,
            "live_sources": live,
            "anchor_version": a.version if a else None, "anchor_kind": report.fixed_anchor_kind,
            "anchor_change_pct": a.change_pct if a else None,
            "anchor_cites_lost": len(a.cites_dropped_uncorrected) if a else 0,
            "anchor_claims_missing": len(a.claims_missing) if a else 0,
            "anchor_claims_explained": len(a.claims_explained) if a else 0,
            "rolling_version": report.rolling_anchor.version if report.rolling_anchor else None,
            "pinned": len(pins.pinned) if pins else 0,
            "not_hers": len(pins.not_hers) if pins else 0,
            "pin_verdict": (None if pins is None else "would_reject" if pins.dropped
                            else "released" if pins.released else "ok"),
        })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pages", default="juniper,origin,lately")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--live-sources", action="store_true", help="newest version: use the page's sources as of now")
    args = ap.parse_args(argv)
    dsn = os.environ.get("POSTGRES_URI")
    if not dsn:
        print("set POSTGRES_URI", file=sys.stderr)
        return 2
    import psycopg

    result = {}
    with psycopg.connect(dsn) as conn:
        conn.read_only = True
        for slug in [s.strip() for s in args.pages.split(",") if s.strip()]:
            cid = f"page:{slug}"
            versions, records, reviewed = load(conn, cid)
            newest = live_sources(conn, cid) if args.live_sources else None
            refs = [r for v in versions for r in page_refs(v.content)] + [s.ref for s in newest or ()]
            quotes = load_prompt_quotes(conn, refs)
            if newest is not None:
                newest = with_prompt_quotes(newest, quotes)
            from orion.memory.pages.registry import FOLD_SPECS

            spec = next((s for s in FOLD_SPECS.values() if s.concept_id == cid), None)
            result[cid] = replay_page(cid, versions, records, reviewed, newest,
                                      rolling_window=bool(getattr(spec, "rolling_window", False)), quotes=quotes)
    if args.json:
        print(json.dumps(result, indent=1))
        return 0
    for cid, rows in result.items():
        print(f"\n{cid}: {len(rows)} versions")
        print("  v   date        chars cites  sim  drop reci lost | anchor  chg%  lost miss expl | pin            flags")
        for r in rows:
            sim = f"{r['prev_similarity']:.2f}" if r["prev_similarity"] is not None else "  - "
            chg = f"{r['anchor_change_pct']:+5.1f}" if r["anchor_change_pct"] is not None else "   - "
            print(f"  {r['version']:<3} {r['date']}  {r['chars']:5d} {r['cites']:5d}  {sim} {r['prev_cites_dropped']:4d} "
                  f"{r['prev_cites_recited']:4d} {r['prev_cites_lost']:4d} | v{r['anchor_version'] or '-':<5} {chg} {r['anchor_cites_lost']:4d} "
                  f"{r['anchor_claims_missing']:4d} {r['anchor_claims_explained']:4d} | {str(r['pin_verdict']):<14} "
                  f"{','.join(r['flags']) or '-'}{'  (live sources)' if r['live_sources'] else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
