"""Step-3 replay for integration patch 7d: does chat's arc use (experience_use) reproduce the old downstream-use
measure (act_downstream_use)? Read-only.

Spec: docs/superpowers/specs/2026-11-25-chat-stance-cites-into-experience-use-design.md, "Step-3 replay rule (fixed
now)". Week = Monday 00:00Z to Monday 00:00Z (--week-start).

* A = acts with act_downstream_use.used true, started in the week, window_closed.
* B = acts started in the week, window_closed, whose output event (the old four link paths: act_downstream_use
  .output_ref, matched exactly on temporal_self_event source_table || ':' || source_ref) has a stance arc use (any
  organ: the stance runs on chat, reading, curiosity and other turns, and each files its cites under its own organ;
  the old measure counted every stance decision too; citing_ref 'thought_decision:<corr>|arc:<id>') with
  cited_at at or after both the act's start and the event's occurred_at, and at or before the act's window_end.
* Pass when: (1) |A| >= 20; (2) Jaccard(A, B) >= 0.90 and, per family among painting, retro leisure, dream cycle,
  |B| >= |A| - 1; (3) every act in A - B or B - A is explained by arc rewriting: its output event is absent (A - B)
  or present (B - A) in the experience_shown.event_ids of the stance's arc reads in its window. An act whose output event
  was shown but not used (lost to the cap) is not explained.

Two modes:

* --mode live (the rule itself, for the first full week after patch 7d is live): B from stance arc uses.

Retention deadline: temporal_self_event and experience_use keep 180 days since 2026-12-15, 30 before (TEMPORAL_SELF_EVENT_RETENTION_DAYS). Run a
week's live replay after its last act window has closed (week start + about 11 days) and before week start + 179 days;
past that, the week's first events and uses are gone and the replay undercounts both sides.
* --mode simulate (before patch 7d is live, e.g. the 2026-11-16 week): B from chat uses rebuilt from
  thought_decision.day_citations.cited_valid and the arcs' CURRENT evidence (the same pure code the route runs:
  orion.temporal_self.now.arc_events / record_arc_use, at most --cap events per decision). Caveat: current arcs,
  like the old measure; rule 3 does not apply (no stored shown rows) and is reported as skipped. --cap 0 means no
  cap (the spec's "none" row).

Known gap in the fixed rule (kept as written): in live mode a chat use exists only for an event of its own shown row,
so every act in B - A has its output event shown in its window and reads as explained. Rule 3 can only fail on
A - B. An event shown behind a shown but uncited arc also counts as shown (unexplained): look at those by hand.

Exit: 0 pass, 1 fail, 2 not ready (a window still open, or |A| < 20: take the next week).

    python orion/temporal_self/evals/run_arc_use_replay.py --week-start 2026-11-16 --mode simulate [--cap 12] [--json]
    --dsn postgresql://...   (default: the host-published conjourney DB, localhost:55432)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from orion.schemas.temporal_self import ARC_USE_MAX_EVENTS  # noqa: E402
from orion.temporal_self.now import _check_cites, arc_events  # noqa: E402

DEFAULT_DSN = "postgresql://postgres:postgres@localhost:55432/conjourney"
FAMILIES = ("thought.painting", "hub.retro_leisure", "dream.cycle")
MIN_A = 20
MIN_JACCARD = 0.90
WINDOW_SLACK = timedelta(hours=72 + 12)  # the longest act window (72 h after the output) plus act length

ACTS_SQL = """
SELECT d.act_id, d.actor, d.started_at, d.window_end, d.window_closed, d.used, d.link_status, d.output_ref,
       e.event_id AS output_event, e.occurred_at AS output_at
FROM act_downstream_use d
LEFT JOIN temporal_self_event e ON e.source_table || ':' || e.source_ref = d.output_ref
WHERE d.started_at >= %(lo)s AND d.started_at < %(hi)s
"""
CHAT_USES_SQL = """
SELECT event_id, cited_at FROM experience_use
WHERE citing_ref LIKE 'thought_decision:%%|arc:%%' AND cited_at >= %(lo)s AND cited_at <= %(hi)s
"""
CHAT_SHOWN_SQL = """
SELECT shown_id, shown_at, event_ids FROM experience_shown
WHERE reader_run_ref LIKE 'thought_decision:%%' AND shown_at >= %(lo)s AND shown_at <= %(hi)s
"""
DECISIONS_SQL = """
SELECT correlation_id, created_at, day_citations->'cited_valid' AS cited
FROM thought_decision
WHERE created_at >= %(lo)s AND created_at <= %(hi)s
  AND jsonb_typeof(day_citations->'cited_valid') = 'array'
  AND jsonb_array_length(day_citations->'cited_valid') > 0
ORDER BY created_at
"""
ARCS_SQL = """
SELECT arc_id, CASE WHEN jsonb_typeof(arc_json->'evidence_refs') = 'array'
                    THEN arc_json->'evidence_refs' ELSE '[]'::jsonb END AS evidence_refs
FROM temporal_self_arc WHERE arc_id = ANY(%(ids)s)
"""
EVENTS_SQL = """
SELECT e.event_id, e.source_table || ':' || e.source_ref AS ref, e.occurred_at
FROM temporal_self_event e
JOIN unnest(%(tables)s::text[], %(refs)s::text[]) AS k(t, r) ON e.source_table = k.t AND e.source_ref = k.r
"""


@dataclass(frozen=True)
class Act:
    act_id: str
    actor: str
    started_at: datetime
    window_end: datetime
    window_closed: bool
    used: Optional[bool]
    output_event: Optional[str]
    output_at: Optional[datetime]


@dataclass
class Verdict:
    a: list[str]
    b: list[str]
    jaccard: Optional[float]
    families: dict[str, dict[str, int]]
    a_minus_b: list[dict[str, Any]]
    b_minus_a: list[dict[str, Any]]
    open_windows: int
    checks: dict[str, Optional[bool]] = field(default_factory=dict)
    status: str = "fail"


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def simulate_uses(decisions: Iterable[tuple[str, datetime, Sequence[str]]], arcs: Mapping[str, Sequence[str]],
                  events: Mapping[str, tuple[str, datetime]], *, cap: int = ARC_USE_MAX_EVENTS
                  ) -> list[tuple[str, datetime]]:
    """Chat uses as the route would have stored them, from each decision's cited arcs and the arcs' evidence:
    (event_id, cited_at). The route's own order (arc_events) and cite rule (record_arc_use's check); cap <= 0 means
    no cap. Pure."""
    out: list[tuple[str, datetime]] = []
    for _corr, at, cited in decisions:
        ids = [c[4:] if str(c).startswith("arc:") else str(c) for c in cited]
        ae = arc_events([(a, arcs.get(a, ())) for a in ids], events)
        limit = cap if cap > 0 else len(ae.event_ids)
        kept, _not_shown, _over = _check_cites(ae.event_ids, ae.event_ids, limit, ())
        out.extend((eid, _utc(at)) for eid in kept)
    return out


def judge(acts: Sequence[Act], uses: Iterable[tuple[str, datetime]],
          shown: Optional[Sequence[tuple[datetime, Sequence[str]]]] = None) -> Verdict:
    """The fixed step-3 rule. shown: chat's shown rows (shown_at, event_ids); None skips rule 3 (simulate)."""
    by_event: dict[str, list[datetime]] = {}
    for eid, at in uses:
        by_event.setdefault(eid, []).append(_utc(at))
    closed = [x for x in acts if x.window_closed]
    open_windows = sum(1 for x in acts if not x.window_closed)
    a = {x.act_id for x in closed if x.used}
    b = set()
    for x in closed:
        if not x.output_event or x.output_at is None:
            continue
        lo = max(x.started_at, x.output_at)
        if any(lo <= t <= x.window_end for t in by_event.get(x.output_event, ())):
            b.add(x.act_id)
    union = a | b
    jac = (len(a & b) / len(union)) if union else None
    fams = {f: {"a": sum(1 for x in closed if x.act_id in a and x.actor == f),
                "b": sum(1 for x in closed if x.act_id in b and x.actor == f)} for f in FAMILIES}
    by_id = {x.act_id: x for x in closed}

    def shown_in_window(x: Act) -> Optional[bool]:
        if shown is None or not x.output_event:
            return None
        return any(x.started_at <= _utc(at) <= x.window_end and x.output_event in set(ids or ()) for at, ids in shown)

    a_b, b_a = [], []
    for act_id in sorted(a - b):
        x = by_id[act_id]
        s = shown_in_window(x)
        # A - B is explained only when the output event was never behind a shown arc in the window (the arc gained it
        # after the decision). An event with no output event at all is not explained either.
        explained = None if shown is None else (x.output_event is not None and s is False)
        a_b.append({"act_id": act_id, "actor": x.actor, "output_event": x.output_event, "shown_in_window": s,
                    "explained": explained})
    for act_id in sorted(b - a):
        x = by_id[act_id]
        s = shown_in_window(x)
        b_a.append({"act_id": act_id, "actor": x.actor, "output_event": x.output_event, "shown_in_window": s,
                    "explained": None if shown is None else bool(s)})
    checks: dict[str, Optional[bool]] = {
        "windows_closed": open_windows == 0,
        "a_at_least_20": len(a) >= MIN_A,
        "jaccard_at_least_0_90": jac is not None and jac >= MIN_JACCARD,
        "families_within_one": all(v["b"] >= v["a"] - 1 for v in fams.values()),
        "diffs_explained": None if shown is None else all(d["explained"] for d in a_b + b_a),
    }
    if not checks["windows_closed"] or not checks["a_at_least_20"]:
        status = "not_ready"
    elif all(v is not False for v in checks.values()):
        status = "pass"
    else:
        status = "fail"
    return Verdict(a=sorted(a), b=sorted(b), jaccard=jac, families=fams, a_minus_b=a_b, b_minus_a=b_a,
                   open_windows=open_windows, checks=checks, status=status)


def read_week(dsn: str, week_start: datetime, *, mode: str, cap: int) -> tuple[list[Act], list, Optional[list]]:
    import psycopg
    from psycopg.rows import dict_row

    lo, hi = week_start, week_start + timedelta(days=7)
    with psycopg.connect(dsn, row_factory=dict_row, autocommit=True) as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '120s'")
            rows = [r for r in conn.execute(ACTS_SQL, {"lo": lo, "hi": hi}).fetchall()
                    if r["started_at"] is not None and r["window_end"] is not None]
            acts = [Act(act_id=r["act_id"], actor=r["actor"], started_at=_utc(r["started_at"]),
                        window_end=_utc(r["window_end"]), window_closed=bool(r["window_closed"]), used=r["used"],
                        output_event=r["output_event"] if r["link_status"] == "linked" else None,
                        output_at=_utc(r["output_at"]) if r["output_at"] and r["link_status"] == "linked" else None)
                    for r in rows]
            span = {"lo": lo, "hi": hi + WINDOW_SLACK}
            if mode == "live":
                uses = [(r["event_id"], r["cited_at"]) for r in conn.execute(CHAT_USES_SQL, span).fetchall()]
                shown = [(r["shown_at"], list(r["event_ids"] or [])) for r in conn.execute(CHAT_SHOWN_SQL, span).fetchall()]
                return acts, uses, shown
            # thought_decision.created_at is UTC without a zone.
            naive = {"lo": lo.replace(tzinfo=None), "hi": (hi + WINDOW_SLACK).replace(tzinfo=None)}
            decisions = [(r["correlation_id"], r["created_at"], list(r["cited"] or []))
                         for r in conn.execute(DECISIONS_SQL, naive).fetchall()]
            ids = sorted({(c[4:] if c.startswith("arc:") else c) for _, _, cs in decisions for c in cs})
            arcs = {r["arc_id"]: list(r["evidence_refs"] or []) for r in conn.execute(ARCS_SQL, {"ids": ids}).fetchall()}
            pairs = sorted({tuple(x.split(":", 1)) for refs in arcs.values() for x in refs if ":" in x})
            events = {r["ref"]: (r["event_id"], _utc(r["occurred_at"])) for r in conn.execute(EVENTS_SQL, {
                "tables": [p[0] for p in pairs], "refs": [p[1] for p in pairs]}).fetchall()} if pairs else {}
            return acts, simulate_uses(decisions, arcs, events, cap=cap), None


def render(v: Verdict, *, mode: str, week_start: datetime, cap: int) -> str:
    inter = len(set(v.a) & set(v.b))
    cap_s = (f", cap {cap}" if cap > 0 else ", no cap") if mode == "simulate" else ""
    lines = [f"arc use replay ({mode}{cap_s}), week "
             f"{week_start:%Y-%m-%d} .. {(week_start + timedelta(days=7)):%Y-%m-%d} (UTC)"]
    if mode == "simulate":
        lines.append("caveat: simulated from the arcs' CURRENT evidence (like the old measure); rule 3 skipped")
    jac = "n/a" if v.jaccard is None else f"{v.jaccard:.2f}"
    lines.append(f"A (old, used) = {len(v.a)}  B (chat arc use) = {len(v.b)}  overlap = {inter}  Jaccard = {jac}")
    for f, c in v.families.items():
        lines.append(f"  {f:<20} A={c['a']:<4} B={c['b']}")
    if v.open_windows:
        lines.append(f"open windows in the week: {v.open_windows} (not ready)")
    for name, rows in (("A - B", v.a_minus_b), ("B - A", v.b_minus_a)):
        for d in rows:
            lines.append(f"  {name}: {d['act_id']} {d['actor']} event={d['output_event']} "
                         f"shown_in_window={d['shown_in_window']} explained={d['explained']}")
    lines.append("checks: " + ", ".join(f"{k}={v2}" for k, v2 in v.checks.items()))
    lines.append(f"status: {v.status.upper()}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    ap.add_argument("--week-start", required=True, help="a Monday, YYYY-MM-DD (UTC)")
    ap.add_argument("--mode", choices=("live", "simulate"), default="live")
    ap.add_argument("--cap", type=int, default=ARC_USE_MAX_EVENTS)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    week_start = datetime.strptime(args.week_start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if week_start.weekday() != 0:
        print(f"--week-start {args.week_start} is not a Monday", file=sys.stderr)
        return 2
    acts, uses, shown = read_week(args.dsn, week_start, mode=args.mode, cap=args.cap)
    v = judge(acts, uses, shown)
    if args.json:
        print(json.dumps({"mode": args.mode, "week_start": args.week_start, "cap": args.cap, **v.__dict__},
                         indent=2, default=str))
    else:
        print(render(v, mode=args.mode, week_start=week_start, cap=args.cap))
    return {"pass": 0, "fail": 1}.get(v.status, 2)


if __name__ == "__main__":
    raise SystemExit(main())
