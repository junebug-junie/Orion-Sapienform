#!/usr/bin/env python3
"""Now-mix replay for the body car's experience kinds (Phase 4 spec section 4.3, the parent spec's locked bar). Read-only.

Question: if physical_body rows (embodied_action / embodied_body_event) enter temporal_self_event at a given rate,
do they crowd chat and curiosity out of Orion's now?

How. No table stores built nows (checked 2026-12-08), so this rebuilds them. It reads every temporal_self_event row
of the last --days (+ one window) ONCE, through scripts/orion_sql_read.py (role orion_readonly, BEGIN READ ONLY).
Then, at every hourly instant, it picks the candidates exactly as GET /temporal-self/now does
(services/orion-durable-runs/app/temporal_self_store.py NOW_CANDIDATES_SQL: ingested in (since, as_of], the reader's
own kinds out, the top NOW_MAX_PER_ORGAN rows of each kind by salience desc nulls last, occurred_at desc, event_id)
and builds the now with orion.temporal_self.now.build_now. It does that twice: as stored ("before"), and with
synthetic physical_body candidates added at --rate per day ("after"). --check-sql runs the real SQL for one instant
and fails if this script's candidate pick differs from it.

Bar (locked): FAIL when the chat or curiosity organ loses more than 15 % of its relative seated share (its items /
all items, over every frame), or when dropped_by_organ_cap rises by more than 10 per 100 frames.

    python3 scripts/body_now_mix_replay.py --check-sql           # 7 days, 10 body rows/day, reader prime, 1 h window
    python3 scripts/body_now_mix_replay.py --window-hours 24     # the never-closed reader's 24 h window
    python3 scripts/body_now_mix_replay.py --rate 100 --json      # a stress rate
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from orion.integration.organs import load_organs  # noqa: E402
from orion.schemas.temporal_self import NOW_MAX_PER_ORGAN  # noqa: E402
from orion.temporal_self.now import build_now, keep_latest_review_per_pr  # noqa: E402

WATCHED = ("chat", "curiosity")
BODY_ORGAN = "physical_body"
MAX_SHARE_LOSS = 0.15  # relative
MAX_DROP_RISE_PER_100 = 10.0
SQL_READ = ROOT / "scripts" / "orion_sql_read.py"

ROWS_SQL = """
SELECT coalesce(json_agg(t), '[]'::json) FROM (
  SELECT event_id, source_kind, occurred_at, ingested_at, label, verdict, related_refs, payload_json, salience,
    surprise_nats, source_ref, correlation_id, subject_ref
  FROM temporal_self_event WHERE ingested_at > '{lo}'::timestamptz AND ingested_at <= '{hi}'::timestamptz) t
"""
# The live candidate SQL (temporal_self_store.NOW_CANDIDATES_SQL), for --check-sql.
# Supersedes-first ranking is not copied here (pre-existing drift). The review collapse is: issue #4876
# option D, one seated review per pull request, the latest round in the window (pr_number, round_index).
CHECK_SQL = """
SELECT coalesce(json_agg(event_id ORDER BY event_id), '[]'::json) FROM (
  SELECT e.event_id, row_number() OVER (PARTITION BY e.source_kind
                       ORDER BY e.salience DESC NULLS LAST, e.occurred_at DESC, e.event_id) AS rk
  FROM temporal_self_event e
  WHERE e.ingested_at > '{since}'::timestamptz AND e.ingested_at <= '{as_of}'::timestamptz
    AND e.source_kind <> ALL(ARRAY[{own}]::text[])
    AND NOT (
      e.source_kind = 'body_change_review'
      AND COALESCE(e.payload_json->>'pr_number', '') <> ''
      AND EXISTS (
        SELECT 1 FROM temporal_self_event n
        WHERE n.source_kind = 'body_change_review'
          AND n.ingested_at > '{since}'::timestamptz AND n.ingested_at <= '{as_of}'::timestamptz
          AND n.payload_json->>'pr_number' = e.payload_json->>'pr_number'
          AND (
            CASE WHEN (n.payload_json->>'round_index') ~ '^[0-9]+$'
                 THEN (n.payload_json->>'round_index')::int ELSE 0 END,
            n.occurred_at, n.event_id
          ) > (
            CASE WHEN (e.payload_json->>'round_index') ~ '^[0-9]+$'
                 THEN (e.payload_json->>'round_index')::int ELSE 0 END,
            e.occurred_at, e.event_id
          )
      )
    )) x WHERE rk <= {per_kind}
"""


def sql_json(query: str) -> Any:
    out = subprocess.run([sys.executable, str(SQL_READ), " ".join(query.split())], capture_output=True, text=True,
                         timeout=120, check=False)
    if out.returncode != 0:
        raise SystemExit(f"read failed: {out.stderr.strip()[:500]}")
    return json.loads(out.stdout.strip() or "[]")


def _t(v: str) -> datetime:
    return datetime.fromisoformat(v.replace("Z", "+00:00"))


def load_rows(lo: datetime, hi: datetime) -> list[dict]:
    rows = []
    for r in sql_json(ROWS_SQL.format(lo=lo.isoformat(), hi=hi.isoformat())):
        r["occurred_at"], r["ingested_at"] = _t(r["occurred_at"]), _t(r["ingested_at"])
        r["payload"] = r.pop("payload_json", None) or {}
        r["related_refs"] = r.get("related_refs") or []
        rows.append(r)
    return rows


def body_rows(lo: datetime, hi: datetime, per_day: float) -> list[dict]:
    """Synthetic physical_body candidates, evenly spaced, alternating the two kinds. Salience None (each kind sits under
    20 past events for weeks at this rate, spec section 4.3), labels in the adapters' shape."""
    if per_day <= 0:
        return []
    step = timedelta(days=1) / per_day
    out, t, i = [], lo + step / 2, 0
    while t < hi:
        if i % 2 == 0:
            kind, label, verdict = "embodied_action", "drive 0.2 s at 40/40 (Orion's own) — failed (no_ack_from_uno), motion not observed", "failed"
            payload = {"status": "failed", "motion_observed": None}
        else:
            kind, label, verdict = "embodied_body_event", "car lost its link to the motor board", "link_lost"
            payload = {"kind": "link_lost"}
        out.append({"event_id": f"{kind}:replay-{i}", "source_kind": kind, "occurred_at": t, "ingested_at": t,
                    "label": label, "verdict": verdict, "related_refs": ["body:hermes-car"], "payload": payload,
                    "salience": None, "surprise_nats": None, "source_ref": f"replay-{i}"})
        t, i = t + step, i + 1
    return out


def _rank_key(r: dict) -> tuple:
    sal = r.get("salience")
    # salience DESC NULLS LAST, occurred_at DESC, event_id ASC
    return (sal is None, -(sal or 0.0), -r["occurred_at"].timestamp(), r["event_id"])


def candidates(rows: list[dict], since: datetime, as_of: datetime, own: set[str], per_kind: int) -> list[dict]:
    windowed = [r for r in rows if since < r["ingested_at"] <= as_of and r["source_kind"] not in own]
    # Issue #4876 option D, before the per-kind cut, so kind_total is the collapsed count.
    windowed = keep_latest_review_per_pr(windowed)
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in windowed:
        by_kind[r["source_kind"]].append(r)
    out = []
    for kind_rows in by_kind.values():
        total = len(kind_rows)
        for r in sorted(kind_rows, key=_rank_key)[:per_kind]:
            out.append(dict(r, kind_total=total))
    return out


def run(rows: list[dict], frames: list[datetime], *, reader: str, window: timedelta, registry) -> dict:
    own = set(registry.kinds_of(reader))
    seats: Counter = Counter()
    seated_frames: Counter = Counter()
    items = dropped_organ = dropped_total = 0
    for as_of in frames:
        since = as_of - window
        cands = candidates(rows, since, as_of, own, NOW_MAX_PER_ORGAN)
        now = build_now(cands, reader, since=since, as_of=as_of, shown_id="replay", registry=registry)
        items += len(now.items)
        dropped_organ += now.dropped_by_organ_cap
        dropped_total += now.dropped_by_total_cap
        organs = Counter(i.organ for i in now.items)
        seats.update(organs)
        seated_frames.update(set(organs))
    n = len(frames)
    return {"frames": n, "items": items, "dropped_by_organ_cap_per_100": 100.0 * dropped_organ / n if n else 0.0,
            "dropped_by_total_cap_per_100": 100.0 * dropped_total / n if n else 0.0,
            "share": {o: seats[o] / items if items else 0.0 for o in sorted(seats)},
            "frames_seated": {o: seated_frames[o] for o in sorted(seated_frames)}}


def verdict(before: dict, after: dict) -> dict:
    problems = []
    loss = {}
    for organ in WATCHED:
        b, a = before["share"].get(organ, 0.0), after["share"].get(organ, 0.0)
        loss[organ] = (b - a) / b if b > 0 else 0.0
        if loss[organ] > MAX_SHARE_LOSS:
            problems.append(f"{organ} lost {loss[organ]:.1%} relative seated share (bar {MAX_SHARE_LOSS:.0%})")
    rise = after["dropped_by_organ_cap_per_100"] - before["dropped_by_organ_cap_per_100"]
    if rise > MAX_DROP_RISE_PER_100:
        problems.append(f"dropped_by_organ_cap rose {rise:.1f} per 100 frames (bar {MAX_DROP_RISE_PER_100:.0f})")
    return {"relative_share_loss": loss, "organ_cap_drop_rise_per_100": rise, "pass": not problems,
            "problems": problems}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--rate", type=float, default=10.0, help="physical_body rows per day to inject (pessimistic)")
    ap.add_argument("--reader", default="prime", help="the organ reading the now")
    # 1 h: hourly frames then tile time (each row is offered in exactly one frame), and it sits near Prime's measured
    # read window (experience_shown, 7 days to 2026-12-08: median 45 min, p90 4.8 h). 24 h is the fallback window of
    # a reader that never closed a read; run it too (--window-hours 24): see the PR report for its result.
    ap.add_argument("--window-hours", type=float, default=1.0, help="each frame's since = as_of - window")
    ap.add_argument("--check-sql", action="store_true", help="compare one frame's pick with the live SQL")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    registry = load_organs()
    window = timedelta(hours=a.window_hours)
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=a.days)
    frames = [start + timedelta(hours=h) for h in range(1, int(a.days * 24) + 1)]
    stored = load_rows(start - window, end)
    real_body = sum(1 for r in stored if r["source_kind"] in registry.kinds_of(BODY_ORGAN))
    if a.check_sql:
        as_of = frames[len(frames) // 2]
        own = sorted(registry.kinds_of(a.reader))
        live = set(sql_json(CHECK_SQL.format(since=(as_of - window).isoformat(), as_of=as_of.isoformat(),
                                             own=",".join("'" + k + "'" for k in own), per_kind=NOW_MAX_PER_ORGAN)))
        mine = {r["event_id"] for r in candidates(stored, as_of - window, as_of, set(own), NOW_MAX_PER_ORGAN)}
        if live != mine:
            print(f"check-sql FAILED: {len(live ^ mine)} ids differ at {as_of.isoformat()}", file=sys.stderr)
            return 2
    before = run(stored, frames, reader=a.reader, window=window, registry=registry)
    injected = body_rows(start - window, end, a.rate)
    after = run(stored + injected, frames, reader=a.reader, window=window, registry=registry)
    result = {"days": a.days, "rate_per_day": a.rate, "reader": a.reader, "window_hours": a.window_hours,
              "stored_rows": len(stored), "stored_physical_body_rows": real_body, "injected_rows": len(injected),
              "check_sql": "ok" if a.check_sql else "not run",
              "before": before, "after": after, **verdict(before, after)}
    if a.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"now-mix replay: {before['frames']} hourly frames over {a.days:g} days, reader {a.reader}, "
              f"{a.window_hours:g} h window; {len(stored)} stored rows ({real_body} physical_body), "
              f"{len(injected)} injected at {a.rate:g}/day")
        for organ in (*WATCHED, BODY_ORGAN):
            print(f"  {organ:<14} share {before['share'].get(organ, 0.0):6.1%} -> {after['share'].get(organ, 0.0):6.1%}"
                  f"  frames seated {before['frames_seated'].get(organ, 0)} -> {after['frames_seated'].get(organ, 0)}")
        print(f"  dropped_by_organ_cap per 100 frames {before['dropped_by_organ_cap_per_100']:.1f} -> "
              f"{after['dropped_by_organ_cap_per_100']:.1f}")
        print("PASS" if result["pass"] else "FAIL: " + "; ".join(result["problems"]))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
