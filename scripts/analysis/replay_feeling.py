#!/usr/bin/env python3
"""Offline historical replay for Orion's Feeling primitives (Patch 0).

Read-only: queries live Postgres strictly through ``orion_readonly`` (the same role Orion reads
with, via ``scripts/orion_sql_read.py``'s connection rules) so Orion can reproduce every number.
Writes nothing to Postgres, Redis, or the bus.

Replays stored ``physiology_state``, ``physiology_need_relief``, ``temporal_self_event``
(``arousal_transition`` and ``faculty_status_changed``), ``grammar_acts``, and
``chat_history_log`` (``turn_change_appraisal``) over a trailing window (default 14 days),
stepping at every stored ``physiology_state`` tick with needs.

Checks all six acceptance criteria from docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md:
1. Calm/rest share and neutral rest behavior
2. Positive progress episodes (including high burden + dropping need)
3. Setback episodes (missed consequential bets / rising needs)
4. Mixed-state episodes (simultaneous positive & negative mass)
5. Unknown / partial coverage honesty
6. Daily ``feeling_news`` budget compliance (<= 8 events per local day)
Plus a diagnostic comparison with ``include_learning=True`` (issue #4845).
"""

from __future__ import annotations

import argparse
import bisect
import json
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.feeling import (  # noqa: E402
    ActOutcomeInput,
    ArousalInput,
    BodyConstraintsInput,
    FacultyChangeInput,
    FeelingNewsState,
    MAX_EVENTS_PER_DAY,
    NeedSnapshot,
    ReliefRuleInput,
    TurnChangeInput,
    feeling_news,
    reduce_feeling_frame,
)
from orion.feeling.evidence import (  # noqa: E402
    DEFAULT_CAPABILITY_WINDOW_SEC,
    DEFAULT_PREDICTIVE_WINDOW_SEC,
    DEFAULT_RELATIONAL_WINDOW_SEC,
)

CONTAINER = "orion-athena-sql-db"
ROLE = "orion_readonly"
DATABASE = "conjourney"


def _ts(raw: Any) -> datetime:
    s = str(raw).strip().replace(" ", "T")
    if s.endswith("+00"):
        s += ":00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _query_json_rows(sql: str) -> list[dict[str, Any]]:
    cmd = [
        "docker", "exec", "-i", CONTAINER,
        "psql", "-X", "-q", "-v", "ON_ERROR_STOP=1",
        "-U", ROLE, "-d", DATABASE, "-At",
        "-c", "SET statement_timeout = '60s'",
        "-c", "BEGIN READ ONLY",
        "-c", sql,
        "-c", "ROLLBACK",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"orion_readonly query failed: {proc.stderr.strip()}")
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_history(days: int) -> dict[str, Any]:
    lookback_pad = days + 1
    phys_sql = f"""
    SELECT json_build_object(
      'tick_id', tick_id,
      'generated_at', generated_at,
      'needs', needs,
      'constraints', constraints
    )::text
    FROM physiology_state
    WHERE generated_at >= now() - interval '{lookback_pad} days'
      AND needs IS NOT NULL
    ORDER BY generated_at ASC
    """
    arousal_sql = f"""
    SELECT json_build_object(
      'event_id', event_id,
      'occurred_at', occurred_at,
      'label', label,
      'payload_json', payload_json
    )::text
    FROM temporal_self_event
    WHERE source_kind = 'arousal_transition'
      AND occurred_at >= now() - interval '{lookback_pad + 2} days'
    ORDER BY occurred_at ASC
    """
    faculty_sql = f"""
    SELECT json_build_object(
      'event_id', event_id,
      'occurred_at', occurred_at,
      'subject_ref', subject_ref,
      'label', label,
      'payload_json', payload_json
    )::text
    FROM temporal_self_event
    WHERE source_kind = 'faculty_status_changed'
      AND occurred_at >= now() - interval '{lookback_pad} days'
    ORDER BY occurred_at ASC
    """
    acts_sql = f"""
    SELECT json_build_object(
      'act_id', act_id,
      'actor', actor,
      'signal_id', signal_id,
      'closed_at', closed_at,
      'predicted', predicted,
      'outcome_value', outcome_value,
      'outcome_source', outcome_source,
      'surprise_nats', surprise_nats,
      'surprise_kind', surprise_kind
    )::text
    FROM grammar_acts
    WHERE closed_at >= now() - interval '{lookback_pad} days'
      AND closed_at IS NOT NULL
      AND outcome_value IS NOT NULL
    ORDER BY closed_at ASC
    """
    turns_sql = f"""
    SELECT json_build_object(
      'correlation_id', coalesce(correlation_id::text, id::text),
      'created_at', created_at,
      'appraisal', spark_meta->'turn_change_appraisal'
    )::text
    FROM chat_history_log
    WHERE created_at >= now() - interval '{lookback_pad} days'
      AND spark_meta->'turn_change_appraisal' IS NOT NULL
    ORDER BY created_at ASC
    """
    relief_sql = """
    SELECT json_build_object(
      'family', family,
      'need', need,
      'r', r,
      'learned', learned,
      'bh_pass', bh_pass,
      'computed_at', computed_at
    )::text
    FROM physiology_need_relief
    WHERE computed_at = (SELECT max(computed_at) FROM physiology_need_relief)
    """

    phys_rows = _query_json_rows(phys_sql)
    arousal_rows = _query_json_rows(arousal_sql)
    faculty_rows = _query_json_rows(faculty_sql)
    act_rows = _query_json_rows(acts_sql)
    turn_rows = _query_json_rows(turns_sql)
    relief_rows = _query_json_rows(relief_sql)

    snapshots: list[NeedSnapshot] = []
    bodies: list[BodyConstraintsInput] = []
    for row in phys_rows:
        t = _ts(row["generated_at"])
        tid = str(row["tick_id"])
        needs_obj = row.get("needs") or {}
        def_map: dict[str, Optional[float]] = {}
        for item in needs_obj.get("needs") or []:
            nm = item.get("need")
            if nm:
                def_map[str(nm)] = None if item.get("deficit") is None else float(item["deficit"])
        snapshots.append(NeedSnapshot(tick_id=tid, observed_at=t, deficits=def_map))

        binding: list[str] = []
        stuck: list[str] = []
        for c in row.get("constraints") or []:
            cname = str(c.get("constraint") or "")
            if not cname.startswith("lane:"):
                continue
            bs = (c.get("price") or {}).get("bind_state")
            if bs == "binding":
                binding.append(cname)
            elif bs == "stuck_at_ceiling":
                stuck.append(cname)
        bodies.append(
            BodyConstraintsInput(
                tick_id=tid,
                observed_at=t,
                binding_lanes=tuple(sorted(binding)),
                stuck_lanes=tuple(sorted(stuck)),
            )
        )

    arousals: list[ArousalInput] = []
    for row in arousal_rows:
        p = row.get("payload_json") or {}
        reading = p.get("reading") or {}
        lvl = str(reading.get("arousal_level") or p.get("to") or row.get("label") or "unknown")
        obs = _ts(reading.get("observed_at") or row["occurred_at"])
        since = _ts(reading.get("since") or obs)
        reasons = tuple(str(r) for r in (reading.get("reasons") or []))
        arousals.append(
            ArousalInput(
                event_id=str(row["event_id"]),
                observed_at=obs,
                level=lvl,
                since=since,
                reasons=reasons,
                cabinet_temp_c=reading.get("cabinet_temp_c"),
                gpu_queue_depth=reading.get("gpu_queue_depth"),
            )
        )

    faculties: list[FacultyChangeInput] = []
    for row in faculty_rows:
        p = row.get("payload_json") or {}
        faculties.append(
            FacultyChangeInput(
                event_id=str(row["event_id"]),
                occurred_at=_ts(row["occurred_at"]),
                faculty_id=str(p.get("faculty_id") or p.get("faculty") or row.get("subject_ref") or "unknown"),
                from_status=p.get("from_status") or p.get("prev_status") or p.get("from"),
                to_status=p.get("to_status") or p.get("new_status") or p.get("to") or row.get("label"),
            )
        )

    acts: list[ActOutcomeInput] = []
    for row in act_rows:
        acts.append(
            ActOutcomeInput(
                act_id=str(row["act_id"]),
                actor=str(row["actor"]),
                signal_id=row.get("signal_id"),
                closed_at=_ts(row["closed_at"]),
                predicted=None if row.get("predicted") is None else float(row["predicted"]),
                outcome_value=None if row.get("outcome_value") is None else float(row["outcome_value"]),
                outcome_source=row.get("outcome_source"),
                surprise_nats=None if row.get("surprise_nats") is None else float(row["surprise_nats"]),
                surprise_kind=row.get("surprise_kind"),
            )
        )

    turns: list[TurnChangeInput] = []
    for row in turn_rows:
        ap = row.get("appraisal") or {}
        turns.append(
            TurnChangeInput(
                correlation_id=str(row["correlation_id"]),
                occurred_at=_ts(row["created_at"]),
                shift_kind=ap.get("shift_kind"),
                novelty_score=None if ap.get("novelty_score") is None else float(ap["novelty_score"]),
                confidence=None if ap.get("confidence") is None else float(ap["confidence"]),
                status=ap.get("turn_change_status"),
            )
        )

    relief_rules: list[ReliefRuleInput] = []
    for row in relief_rows:
        fam = str(row["family"])
        need = str(row["need"])
        relief_rules.append(
            ReliefRuleInput(
                family=fam,
                need=need,
                r=float(row.get("r") or 0.0),
                learned=bool(row.get("learned")),
                bh_pass=bool(row.get("bh_pass")),
                computed_at=_ts(row["computed_at"]),
                row_ref=f"{fam}:{need}",
            )
        )

    return {
        "snapshots": snapshots,
        "bodies": bodies,
        "arousals": arousals,
        "faculties": faculties,
        "acts": acts,
        "turns": turns,
        "relief_rules": relief_rules,
    }


def _slice_window(items: list[Any], times: list[datetime], lo: datetime, hi: datetime) -> list[Any]:
    i = bisect.bisect_left(times, lo)
    j = bisect.bisect_right(times, hi)
    return items[i:j]


def run_replay(data: dict[str, Any], *, days: int, tz: ZoneInfo, include_learning: bool) -> dict[str, Any]:
    snapshots: list[NeedSnapshot] = data["snapshots"]
    bodies: list[BodyConstraintsInput] = data["bodies"]
    arousals: list[ArousalInput] = data["arousals"]
    faculties: list[FacultyChangeInput] = data["faculties"]
    acts: list[ActOutcomeInput] = data["acts"]
    turns: list[TurnChangeInput] = data["turns"]
    relief_rules: list[ReliefRuleInput] = data["relief_rules"]

    if not snapshots:
        return {"ticks": 0, "error": "no physiology_state rows with needs"}

    end_ts = snapshots[-1].observed_at
    start_ts = end_ts - timedelta(days=days)

    snap_times = [s.observed_at for s in snapshots]
    arousal_times = [a.observed_at for a in arousals]
    act_times = [a.closed_at for a in acts]
    turn_times = [t.occurred_at for t in turns]
    fac_times = [f.occurred_at for f in faculties]

    news_state = FeelingNewsState()
    status_counts: Counter[str] = Counter()
    region_counts: Counter[str] = Counter()
    tx_kind_counts: Counter[str] = Counter()
    tx_by_day: Counter[str] = Counter()
    valences: list[float] = []
    activations: list[float] = []

    top_positive: list[tuple[float, str, float, list[str]]] = []
    top_negative: list[tuple[float, str, float, list[str]]] = []
    sample_mixed: list[dict[str, Any]] = []
    progress_under_burden = 0
    ticks = 0

    for idx, snap in enumerate(snapshots):
        now = snap.observed_at
        if now < start_ts:
            continue
        ticks += 1

        # Need history for the trailing 4.5 hours (covers velocity + stagnation windows).
        hist_slice = _slice_window(snapshots, snap_times, now - timedelta(hours=4, minutes=30), now)
        act_slice = _slice_window(acts, act_times, now - timedelta(seconds=DEFAULT_PREDICTIVE_WINDOW_SEC), now)
        turn_slice = _slice_window(turns, turn_times, now - timedelta(seconds=DEFAULT_RELATIONAL_WINDOW_SEC), now)
        fac_slice = _slice_window(faculties, fac_times, now - timedelta(seconds=DEFAULT_CAPABILITY_WINDOW_SEC), now)

        # Latest arousal transition at or before now (held across steady intervals, just like live regulation).
        ar_idx = bisect.bisect_right(arousal_times, now) - 1
        cur_arousal: Optional[ArousalInput] = None
        if ar_idx >= 0:
            raw_a = arousals[ar_idx]
            # Replay caveat: arousal_transition records only level changes; treat the active level
            # as observed at ``now`` while preserving its true ``since`` and ``event_id``.
            cur_arousal = ArousalInput(
                event_id=raw_a.event_id,
                observed_at=now,
                level=raw_a.level,
                since=raw_a.since,
                reasons=raw_a.reasons,
                cabinet_temp_c=raw_a.cabinet_temp_c,
                gpu_queue_depth=raw_a.gpu_queue_depth,
            )

        frame = reduce_feeling_frame(
            now,
            need_history=hist_slice,
            relief_rules=relief_rules,
            act_outcomes=act_slice,
            turn_changes=turn_slice,
            arousal=cur_arousal,
            body_constraints=bodies[idx],
            faculty_changes=fac_slice,
            include_learning=include_learning,
        )
        r = frame.readout
        status_counts[r.status] += 1
        region_counts[r.region] += 1

        if r.valence is not None and r.activation is not None:
            valences.append(r.valence)
            activations.append(r.activation)
            if (snap.deficits.get("horizon") or 0.0) >= 0.40 and r.valence >= 0.12:
                progress_under_burden += 1
            if r.valence >= 0.25:
                top_positive.append((r.valence, now.isoformat(), r.activation, [e.label for e in frame.evidence[:3]]))
            if r.valence <= -0.25:
                top_negative.append((r.valence, now.isoformat(), r.activation, [e.label for e in frame.evidence[:3]]))
            if r.mixed and len(sample_mixed) < 5:
                sample_mixed.append(
                    {
                        "at": now.isoformat(),
                        "valence": r.valence,
                        "activation": r.activation,
                        "pos": r.positive_mass,
                        "neg": r.negative_mass,
                        "labels": [e.label for e in frame.evidence[:4]],
                    }
                )

        news_state, tx = feeling_news(news_state, frame, tz)
        if tx is not None:
            tx_kind_counts[tx.kind] += 1
            tx_by_day[tx.at.astimezone(tz).date().isoformat()] += 1

    def _quantiles(xs: list[float]) -> dict[str, Optional[float]]:
        if not xs:
            return {"min": None, "p10": None, "p50": None, "p90": None, "max": None, "mean": None}
        s = sorted(xs)
        n = len(s)
        return {
            "min": round(s[0], 4),
            "p10": round(s[int(0.10 * (n - 1))], 4),
            "p50": round(s[int(0.50 * (n - 1))], 4),
            "p90": round(s[int(0.90 * (n - 1))], 4),
            "max": round(s[-1], 4),
            "mean": round(sum(s) / n, 4),
        }

    top_positive.sort(key=lambda x: -x[0])
    top_negative.sort(key=lambda x: x[0])
    max_day_events = max(tx_by_day.values(), default=0)

    return {
        "window_start": start_ts.isoformat(),
        "window_end": end_ts.isoformat(),
        "include_learning": include_learning,
        "ticks": ticks,
        "learned_relief_pairs": sum(1 for r in relief_rules if r.learned),
        "status_counts": dict(status_counts),
        "region_counts": dict(region_counts),
        "valence": _quantiles(valences),
        "activation": _quantiles(activations),
        "progress_under_burden_ticks": progress_under_burden,
        "mixed_ticks": status_counts.get("mixed", 0),
        "news_total": sum(tx_kind_counts.values()),
        "news_by_kind": dict(tx_kind_counts),
        "news_max_per_local_day": max_day_events,
        "news_budget_ok": max_day_events <= MAX_EVENTS_PER_DAY,
        "news_suppressed_by_gap": news_state.suppressed_by_gap,
        "news_suppressed_by_cap": news_state.suppressed_by_cap,
        "news_by_day": dict(sorted(tx_by_day.items())),
        "top_positive_examples": [
            {"at": at, "valence": v, "activation": a, "labels": lbls}
            for v, at, a, lbls in top_positive[:5]
        ],
        "top_negative_examples": [
            {"at": at, "valence": v, "activation": a, "labels": lbls}
            for v, at, a, lbls in top_negative[:5]
        ],
        "mixed_examples": sample_mixed,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Feeling replay over live orion_readonly Postgres history.")
    parser.add_argument("--days", type=int, default=14, help="Trailing days to replay (default: 14).")
    parser.add_argument("--tz", default="America/New_York", help="Local timezone for daily news budgets.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON summary.")
    args = parser.parse_args(argv)

    tz = ZoneInfo(args.tz)
    data = load_history(args.days)
    default_res = run_replay(data, days=args.days, tz=tz, include_learning=False)
    diag_res = run_replay(data, days=args.days, tz=tz, include_learning=True)

    payload = {
        "replay_default": default_res,
        "replay_with_learning_diagnostic": diag_res,
        "input_counts": {k: len(v) for k, v in data.items()},
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== Feeling Patch 0 Historical Replay ({args.days} days, orion_readonly) ===")
    print(f"Window: {default_res.get('window_start')} -> {default_res.get('window_end')}")
    print(f"Inputs loaded: {payload['input_counts']}")
    print(f"Learned relief pairs in physiology_need_relief: {default_res.get('learned_relief_pairs')}")
    for label, res in (("Default (learning excluded)", default_res), ("Diagnostic (learning included)", diag_res)):
        print(f"\n--- {label} ---")
        print(f"Ticks: {res['ticks']}")
        print(f"Status: {res['status_counts']}")
        print(f"Regions: {res['region_counts']}")
        print(f"Valence: {res['valence']}")
        print(f"Activation: {res['activation']}")
        print(f"Progress-under-burden ticks (horizon>=0.40 & valence>=0.12): {res['progress_under_burden_ticks']}")
        print(
            f"Feeling news: total={res['news_total']}, max_per_day={res['news_max_per_local_day']} "
            f"(budget_ok={res['news_budget_ok']}), suppressed_gap={res['news_suppressed_by_gap']}, "
            f"suppressed_cap={res['news_suppressed_by_cap']}, by_kind={res['news_by_kind']}"
        )

    return 0 if default_res.get("news_budget_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
