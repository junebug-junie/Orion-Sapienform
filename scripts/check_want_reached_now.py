#!/usr/bin/env python3
"""Did a want Orion kept ever reach a later turn's now? Read-only live check (issue #4693, Orion's review round 1).

For each ``orion_want`` experience (``temporal_self_event``), it lists:
  shown     every now read that returned it (``experience_shown``: reader organ, time, run ref);
  rendered  for a shown read whose run ref is a turn (``thought_decision:<corr>``), whether that turn's stored
            stages (``cockpit_turn_sighting.raw``) hold the want's first words, i.e. the line reached the prompt;
  cited     every use a reader stored for it (``experience_use``).

Before any real want exists it prints UNVERIFIED and exits 2. It never writes: SELECTs as ``orion_readonly``
inside a READ ONLY transaction, through ``docker exec <db container> psql``.

    python3 scripts/check_want_reached_now.py [--days 14] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from typing import Any

CONTAINER = "orion-athena-sql-db"
RUN_REF_RE = re.compile(r"^thought_decision:([A-Za-z0-9][A-Za-z0-9:._-]{0,127})$")
SNIPPET_WORDS = 4


def _lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def events_sql(days: int) -> str:
    return f"""SELECT row_to_json(t) FROM (
  SELECT 'event' AS row, event_id, occurred_at, label, correlation_id FROM temporal_self_event
   WHERE source_kind = 'orion_want' AND occurred_at > now() - interval '{int(days)} days'
   ORDER BY occurred_at) t"""


def reads_sql(days: int) -> str:
    """Shown and cited rows for those events, plus whether a turn's stored stages hold a snippet (filled later)."""
    return f"""SELECT row_to_json(t) FROM (
  SELECT 'shown' AS row, e.event_id, s.reader_organ AS organ, s.shown_at AS at, s.reader_run_ref AS ref
    FROM temporal_self_event e JOIN experience_shown s ON e.event_id = ANY (s.event_ids)
   WHERE e.source_kind = 'orion_want' AND e.occurred_at > now() - interval '{int(days)} days'
  UNION ALL
  SELECT 'cited', e.event_id, u.citing_organ, u.cited_at, u.citing_ref
    FROM temporal_self_event e JOIN experience_use u ON u.event_id = e.event_id
   WHERE e.source_kind = 'orion_want' AND e.occurred_at > now() - interval '{int(days)} days') t"""


def snippet(label: str) -> str:
    """The first few of Orion's words after the act prefix ("I want: ..."): plain words, so JSON escaping in the
    stored stage text cannot hide a match."""
    words = str(label or "").split(": ", 1)[-1]
    return " ".join(re.findall(r"[A-Za-z0-9']+", words)[:SNIPPET_WORDS])


def rendered_sql(pairs: list[tuple[str, str]]) -> str:
    """One row per (turn corr, snippet) whose stored stages hold the snippet."""
    if not pairs:
        return "SELECT 1 WHERE false"
    vals = ", ".join(f"({_lit(c)}, {_lit(s)})" for c, s in pairs)
    return f"""SELECT row_to_json(t) FROM (
  SELECT 'rendered' AS row, p.corr, p.snip FROM (VALUES {vals}) AS p(corr, snip)
   WHERE EXISTS (SELECT 1 FROM cockpit_turn_sighting c WHERE c.correlation_id = p.corr
                  AND strpos(lower(c.raw::text), lower(p.snip)) > 0)) t"""


def summarize(events: list[dict], reads: list[dict], rendered: list[dict]) -> dict[str, Any]:
    """Pure: the verdict from the rows (tests/test_check_want_reached_now.py pins it)."""
    hit = {(r.get("corr"), r.get("snip")) for r in rendered}
    by_event: dict[str, dict[str, Any]] = {}
    for e in events:
        by_event[e["event_id"]] = {"event_id": e["event_id"], "at": e.get("occurred_at"), "label": e.get("label"),
                                   "shown": [], "cited": []}
    for r in reads:
        item = by_event.get(r.get("event_id"))
        if item is None:
            continue
        entry = {"organ": r.get("organ"), "at": r.get("at"), "ref": r.get("ref")}
        if r.get("row") == "shown":
            m = RUN_REF_RE.match(str(r.get("ref") or ""))
            entry["rendered"] = bool(m and (m.group(1), snippet(item["label"])) in hit) if m else None
            item["shown"].append(entry)
        elif r.get("row") == "cited":
            item["cited"].append(entry)
    items = list(by_event.values())
    shown = sum(len(i["shown"]) for i in items)
    rendered_n = sum(1 for i in items for s in i["shown"] if s.get("rendered"))
    cited = sum(len(i["cited"]) for i in items)
    if not items:
        verdict = "UNVERIFIED: no orion_want experience exists yet (nothing kept, or not deployed)"
    elif not shown:
        verdict = f"{len(items)} want act(s), none shown in any now read yet"
    else:
        verdict = (f"{len(items)} want act(s); shown in {shown} now read(s); {rendered_n} of those reached the "
                   f"turn's stored stages; cited {cited} time(s)")
    return {"events": items, "acts": len(items), "shown": shown, "rendered": rendered_n, "cited": cited,
            "verdict": verdict, "verified": bool(items)}


def psql(sql: str) -> list[dict]:
    body = f"BEGIN READ ONLY;\n{sql};\nROLLBACK;\n"
    p = subprocess.run(["docker", "exec", "-i", CONTAINER, "psql", "-U", "orion_readonly", "-d", "conjourney",
                        "-qAt", "-v", "ON_ERROR_STOP=1"], input=body, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise SystemExit(f"psql failed: {p.stderr.strip()[:400]}")
    return [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    days = max(1, min(a.days, 90))
    events = psql(events_sql(days))
    reads = psql(reads_sql(days)) if events else []
    labels = {e["event_id"]: e.get("label") for e in events}
    pairs = sorted({(m.group(1), snippet(labels.get(r["event_id"], ""))) for r in reads if r.get("row") == "shown"
                    for m in [RUN_REF_RE.match(str(r.get("ref") or ""))] if m and snippet(labels.get(r["event_id"], ""))})
    rendered = psql(rendered_sql(pairs)) if pairs else []
    out = summarize(events, reads, rendered)
    if a.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        print(out["verdict"])
        for i in out["events"]:
            print(f"- {i['at']} {i['label']}")
            for s in i["shown"]:
                print(f"    shown to {s['organ']} at {s['at']} ({s['ref']}); in the turn's stages: {s.get('rendered')}")
            for c in i["cited"]:
                print(f"    cited by {c['organ']} at {c['at']} ({c['ref']})")
    return 0 if out["verified"] else 2


if __name__ == "__main__":
    sys.exit(main())
