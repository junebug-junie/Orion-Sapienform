#!/usr/bin/env python3
"""Offline historical replay for Orion's Feeling primitives (Patch 0).

Read-only: routes every Postgres query through ``scripts.orion_sql_read.check`` and
``scripts.orion_sql_read.argv`` (strict ``orion_readonly`` role, ``BEGIN READ ONLY ... ROLLBACK``)
so Orion can reproduce every number. Writes nothing to Postgres, Redis, or the bus.

Every ``physiology_state`` tick is replayed, including ticks written without ``needs``. Those read
``partial``, or ``mixed`` when both masses are high (``mixed`` wins; ``coverage`` still shows the blind
family). The summary counts them apart from the ticks that carried needs.

Arousal freshness. An ``arousal_transition`` row records a level CHANGE; it is not the live reading.
Live, ``regulate`` rewrites Redis ``orion:regulation:latest`` on every temporal_self step, and
``physiology`` runs after it in the same step, so a stored physiology tick is evidence that the
reading was rewritten moments earlier. ``--arousal-age step`` (default) uses that.
``--arousal-age row`` ages each row from its own time under the 360 s gate instead: the bound for a
reader that saw only the transition lane. The full run prints both.

Features added in Orion Round 1 review:
- Per-domain census (status counts, active-polarity ticks, item counts, mean |pos - neg|).
- Pearson ``corr(abs(valence), activation)`` and ``corr(valence, activation)``.
- Per-tick ``physiology_need_relief`` batch selection (``computed_at <= tick_now``; zero look-ahead).
- Live ``evidence_ref`` resolution check against ``orion_readonly`` Postgres (fails on any miss).
- Threshold sensitivity sweep (``SALIENT_VALENCE``, ``MIN_GAP``, ``MAX_EVENTS_PER_DAY``).
- Split-half temporal stability check across the full available ``physiology_state.needs`` history.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence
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
from orion.feeling import appraisal as feeling_appraisal_mod  # noqa: E402
from orion.feeling import classify_region  # noqa: E402
from orion.feeling.noticed import StoredChange, offer_decision  # noqa: E402
from orion.feeling import news as feeling_news_mod  # noqa: E402
from orion.feeling.baselines import DEFAULT_STAGNATION_FLOOR, utc  # noqa: E402
from orion.feeling.evidence import (  # noqa: E402
    CONSEQUENTIAL_SIGNAL_WEIGHTS,
    DEFAULT_CAPABILITY_WINDOW_SEC,
    DEFAULT_PREDICTIVE_HALF_LIFE_SEC,
    DEFAULT_PREDICTIVE_WINDOW_SEC,
    DEFAULT_RELATIONAL_WINDOW_SEC,
)
from orion.feeling import reducer as feeling_reducer_mod  # noqa: E402
from orion.feeling.reducer import (  # noqa: E402
    ACTIVATION_HIGH_BAND,
    MIXED_MASS_THRESHOLD,
    VALENCE_NEUTRAL_BAND,
)
from orion.schemas.feeling import (  # noqa: E402
    EVIDENCE_FAMILIES,
    FeelingEvidenceItemV1,
    FeelingFrameV1,
)
from scripts import orion_sql_read  # noqa: E402

READABLE_LANE_BIND_STATES: frozenset[str] = frozenset(
    {"slack", "binding", "exogenous_bind", "stuck_at_ceiling"}
)
EXAMPLE_MIN_GAP_SEC = 3600.0


def validate_days(days: int) -> int:
    if isinstance(days, bool) or not isinstance(days, int) or days < 1 or days > 365:
        raise ValueError("days must be an integer between 1 and 365")
    return days


def _ts(raw: Any) -> datetime:
    s = str(raw).strip().replace(" ", "T")
    if s.endswith("+00"):
        s += ":00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return utc(datetime.fromisoformat(s))


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 0.0 or dy <= 0.0:
        return None
    return round(num / (dx * dy), 4)


def _query_json_rows(sql: str) -> list[dict[str, Any]]:
    checked = orion_sql_read.check(sql)
    proc = subprocess.run(
        orion_sql_read.argv(checked),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"orion_readonly query failed: {proc.stderr.strip()}")
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_history(days: int) -> dict[str, Any]:
    days = validate_days(days)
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
    ORDER BY generated_at ASC
    """
    # ``:at:`` rows stay in, unlike in the faculty lane below. Arousal is a LEVEL: an ``:at:`` row is the
    # same level re-read later, with the causes present then, so it is the best evidence of the level at
    # that moment. A faculty row is an EVENT: its keepalive would count one flip again every 12 hours.
    arousal_sql = f"""
    WITH win AS (SELECT now() - interval '{lookback_pad} days' AS lo),
    prior AS (
      SELECT event_id, occurred_at, label, payload_json
      FROM temporal_self_event, win
      WHERE source_kind = 'arousal_transition'
        AND occurred_at < win.lo
      ORDER BY occurred_at DESC
      LIMIT 1
    ),
    in_win AS (
      SELECT event_id, occurred_at, label, payload_json
      FROM temporal_self_event, win
      WHERE source_kind = 'arousal_transition'
        AND occurred_at >= win.lo
    ),
    combined AS (
      SELECT * FROM prior
      UNION ALL
      SELECT * FROM in_win
    )
    SELECT json_build_object(
      'event_id', event_id,
      'occurred_at', occurred_at,
      'label', label,
      'payload_json', payload_json
    )::text
    FROM combined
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
      AND event_id NOT LIKE '%:at:%'
      AND coalesce((payload_json->>'keepalive')::boolean, false) = false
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
    # Load ALL batches up to now so replay can join strictly the latest batch computed_at <= tick_now
    # (zero look-ahead once relief pairs learn).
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
    ORDER BY computed_at ASC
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
        readable_lanes = 0
        for c in row.get("constraints") or []:
            cname = str(c.get("constraint") or "")
            if not cname.startswith("lane:"):
                continue
            bs = (c.get("price") or {}).get("bind_state")
            if bs in READABLE_LANE_BIND_STATES:
                readable_lanes += 1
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
                readable_lane_count=readable_lanes,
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
                keepalive=bool(p.get("keepalive", False)),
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
                row_ref=f"{fam}:{need}@{row['computed_at']}",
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


def group_relief_batches(
    relief_rules: Sequence[ReliefRuleInput],
) -> tuple[list[datetime], list[list[ReliefRuleInput]]]:
    """Group relief rules by ``computed_at`` ascending for point-in-time (no look-ahead) lookup."""
    by_ts: dict[datetime, list[ReliefRuleInput]] = {}
    for rule in relief_rules:
        t = utc(rule.computed_at)
        by_ts.setdefault(t, []).append(rule)
    times = sorted(by_ts)
    return times, [by_ts[t] for t in times]


def relief_batch_at(
    batch_times: Sequence[datetime],
    batches: Sequence[Sequence[ReliefRuleInput]],
    now: datetime,
) -> Sequence[ReliefRuleInput]:
    """Return the latest ``physiology_need_relief`` batch with ``computed_at <= now``, or empty."""
    if not batch_times:
        return ()
    idx = bisect.bisect_right(batch_times, utc(now)) - 1
    if idx < 0:
        return ()
    return batches[idx]


def _slice_window(items: list[Any], times: list[datetime], lo: datetime, hi: datetime) -> list[Any]:
    i = bisect.bisect_left(times, lo)
    j = bisect.bisect_right(times, hi)
    return items[i:j]


def _pick_distinct_episodes(
    candidates: list[tuple[float, datetime, float, list[str]]],
    *,
    limit: int = 5,
    min_gap_sec: float = EXAMPLE_MIN_GAP_SEC,
) -> list[dict[str, Any]]:
    chosen: list[tuple[float, datetime, float, list[str]]] = []
    for cand in candidates:
        if all(abs((cand[1] - prev[1]).total_seconds()) >= min_gap_sec for prev in chosen):
            chosen.append(cand)
            if len(chosen) >= limit:
                break
    return [
        {"at": at.isoformat(), "valence": v, "activation": a, "labels": lbls}
        for v, at, a, lbls in chosen
    ]


def verify_evidence_refs(refs: set[str]) -> dict[str, Any]:
    """Verify every cited ``source_table:source_ref`` resolves in live ``orion_readonly`` Postgres."""
    by_table: dict[str, list[str]] = {}
    for ref in sorted(refs):
        table, sep, key = ref.partition(":")
        if not sep or not key:
            by_table.setdefault("<malformed>", []).append(ref)
            continue
        by_table.setdefault(table, []).append(key)

    checked_counts: dict[str, int] = {}
    missing: list[str] = []

    def _sql_in(values: Sequence[str]) -> str:
        # Quote safely as Postgres string literals (single quotes doubled).
        return ",".join("'" + v.replace("'", "''") + "'" for v in values)

    chunk_size = 500
    for table, keys in sorted(by_table.items()):
        checked_counts[table] = len(keys)
        if table == "<malformed>":
            missing.extend(keys)
            continue
        found: set[str] = set()
        for off in range(0, len(keys), chunk_size):
            batch = keys[off : off + chunk_size]
            lit = _sql_in(batch)
            if table == "physiology_state":
                sql = f"SELECT json_build_object('k', tick_id)::text FROM physiology_state WHERE tick_id IN ({lit})"
            elif table == "temporal_self_event":
                sql = f"SELECT json_build_object('k', event_id)::text FROM temporal_self_event WHERE event_id IN ({lit})"
            elif table == "grammar_acts":
                sql = f"SELECT json_build_object('k', act_id)::text FROM grammar_acts WHERE act_id IN ({lit})"
            elif table == "chat_history_log":
                sql = (
                    "SELECT json_build_object('k', k)::text FROM ("
                    f"SELECT correlation_id::text AS k FROM chat_history_log WHERE correlation_id::text IN ({lit}) "
                    "UNION "
                    f"SELECT id::text AS k FROM chat_history_log WHERE id::text IN ({lit})"
                    ") s"
                )
            elif table == "physiology_need_relief":
                sql = (
                    "SELECT json_build_object('k', k)::text FROM (SELECT family || ':' || need || '@' || "
                    "trim(both '\"' from to_json(computed_at)::text) AS k FROM physiology_need_relief) s "
                    f"WHERE k IN ({lit})"
                )
            else:
                missing.extend(f"{table}:{k}" for k in batch)
                continue
            for row in _query_json_rows(sql):
                found.add(str(row["k"]))
        for k in keys:
            if k not in found:
                missing.append(f"{table}:{k}")

    return {
        "total_distinct_refs": len(refs),
        "by_table": checked_counts,
        "missing_count": len(missing),
        "missing_sample": missing[:10],
        "ok": len(missing) == 0,
    }


AT_REST_FLOOR = 0.40
AT_REST_CONNECTION_FLOOR = 0.50


def _needs_map(needs: Any) -> dict[str, float]:
    rows = (needs or {}).get("needs") or []
    return {str(n["need"]): float(n["deficit"]) for n in rows if n.get("need") and n.get("deficit") is not None}


def check_item_content(item: FeelingEvidenceItemV1, now: datetime, row: Optional[dict[str, Any]]) -> Optional[str]:
    """Does the stored row say what the item says? None = yes, else the first disagreement.

    ``now`` is the tick that made the item, so an act outcome's decayed magnitude can be recomputed from
    the stored ``outcome_value`` and ``predicted``. Pure.
    """
    if row is None:
        return "row_missing"
    d = item.detail
    if item.source_table == "physiology_state":
        if item.label.startswith("lanes_"):
            want = {"lanes_stuck_at_ceiling": ("stuck_lanes", "stuck_at_ceiling"), "lanes_binding": ("binding_lanes", "binding")}
            if item.label not in want:  # lanes_slack_only
                states = [
                    (c.get("price") or {}).get("bind_state") for c in row.get("constraints") or []
                    if str(c.get("constraint") or "").startswith("lane:")
                ]
                if any(s in ("binding", "stuck_at_ceiling") for s in states):
                    return "slack_but_bound"
                readable = sum(1 for s in states if s in READABLE_LANE_BIND_STATES)
                return None if readable > 0 and readable == d.get("readable_lane_count") else "readable_lanes_differ"
            key, state = want[item.label]
            stored = {
                str(c.get("constraint")) for c in row.get("constraints") or []
                if str(c.get("constraint") or "").startswith("lane:") and (c.get("price") or {}).get("bind_state") == state
            }
            return None if stored == set(str(d.get(key) or "").split(",")) else f"{state}_lanes_differ"
        deficits = _needs_map(row.get("needs"))
        if item.label in ("homeostatic_at_rest", "homeostatic_rest_except_heat"):
            skip = {"learning"} | ({"heat"} if item.label != "homeostatic_at_rest" else set())
            high = [
                n for n, v in deficits.items()
                if n not in skip and v >= (AT_REST_CONNECTION_FLOOR if n == "connection" else AT_REST_FLOOR)
            ]
            if not deficits:
                return "at_rest_without_needs"
            return f"at_rest_but_high:{','.join(sorted(high))}" if high else None
        stored_v = deficits.get(str(d.get("need")))
        return None if stored_v is not None and abs(stored_v - float(d["current"])) < 1e-6 else "deficit_differs"
    if item.source_table == "grammar_acts":
        err = float(row["outcome_value"]) - float(row["predicted"])
        if item.direction == "neutral":
            return None if abs(err) < 0.05 else "neutral_but_error"
        if item.direction != ("positive" if err > 0 else "negative"):
            return "sign_differs"
        age = max(0.0, (utc(now) - _ts(row["closed_at"])).total_seconds())
        boost = 1.25 if (row.get("surprise_nats") or 0.0) >= math.log(10.0) else 1.0
        want_mag = min(1.0, abs(err) * CONSEQUENTIAL_SIGNAL_WEIGHTS[str(row["signal_id"])] * boost
                       * 0.5 ** (age / DEFAULT_PREDICTIVE_HALF_LIFE_SEC))
        return None if abs(want_mag - item.magnitude) < 1e-3 else "magnitude_differs"
    if item.source_table == "temporal_self_event":
        payload = row.get("payload_json") or {}
        if item.family == "capability":
            stored_to = payload.get("to_status") or payload.get("new_status") or payload.get("to") or row.get("label")
            return None if str(stored_to).lower() == d.get("to") else "faculty_status_differs"
        reading = payload.get("reading") or {}
        if item.label == "embodied_strain_constraint":
            return None if ",".join(reading.get("reasons") or []) == d.get("reasons") else "reasons_differ"
        return None if (reading.get("arousal_level") or row.get("label")) == d.get("arousal_level") else "level_differs"
    if item.source_table == "chat_history_log":
        return None if str(row.get("shift_kind") or "").upper() == d.get("shift_kind") else "shift_kind_differs"
    if item.source_table == "physiology_need_relief":
        return None if abs(float(row["r"]) - float(d["r"])) < 1e-6 else "r_differs"
    return f"no_check_for:{item.source_table}"


CONTENT_SQL: dict[str, str] = {
    "physiology_state": "SELECT json_build_object('k', tick_id, 'needs', needs, 'constraints', constraints)::text "
                        "FROM physiology_state WHERE tick_id IN ({lit})",
    "temporal_self_event": "SELECT json_build_object('k', event_id, 'label', label, 'payload_json', payload_json)::text "
                           "FROM temporal_self_event WHERE event_id IN ({lit})",
    "grammar_acts": "SELECT json_build_object('k', act_id, 'signal_id', signal_id, 'predicted', predicted, "
                    "'outcome_value', outcome_value, 'surprise_nats', surprise_nats, 'closed_at', closed_at)::text "
                    "FROM grammar_acts WHERE act_id IN ({lit})",
    "chat_history_log": "SELECT json_build_object('k', coalesce(correlation_id::text, id::text), 'shift_kind', "
                        "spark_meta->'turn_change_appraisal'->>'shift_kind')::text FROM chat_history_log "
                        "WHERE coalesce(correlation_id::text, id::text) IN ({lit})",
    "physiology_need_relief": "SELECT json_build_object('k', k, 'r', r)::text FROM (SELECT r, family || ':' || need || '@' || "
                              "trim(both '\"' from to_json(computed_at)::text) AS k FROM physiology_need_relief) s "
                              "WHERE k IN ({lit})",
}


def verify_evidence_content(items: dict[str, tuple[datetime, FeelingEvidenceItemV1]]) -> dict[str, Any]:
    """Re-read every cited row and check that it says what the item says (at the first tick that kept it).

    Limit: a need item is checked on its ``current`` deficit only. Its trend (dropping, rising,
    stagnating) spans many rows and is not re-derived here; the unit tests cover that arithmetic.
    """
    keys: dict[str, set[str]] = {}
    for _, it in items.values():
        keys.setdefault(it.source_table, set()).add(it.source_ref)
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for table, wanted in sorted(keys.items()):
        ordered = sorted(wanted)
        for off in range(0, len(ordered), 500):
            lit = ",".join("'" + k.replace("'", "''") + "'" for k in ordered[off : off + 500])
            for row in _query_json_rows(CONTENT_SQL[table].format(lit=lit)):
                rows[(table, str(row["k"]))] = row
    checked: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    sample: list[str] = []
    for now, it in items.values():
        group = it.label.split(":")[0]
        checked[group] += 1
        why = check_item_content(it, now, rows.get((it.source_table, it.source_ref)))
        if why is not None:
            failed[f"{group}:{why.split(':')[0]}"] += 1
            sample.append(f"{it.evidence_id}: {why}")
    return {
        "items_checked": sum(checked.values()),
        "items_failed": sum(failed.values()),
        "checked_by_label": dict(sorted(checked.items())),
        "failed_by_label": dict(failed),
        "failed_sample": sample[:10],
        "ok": not failed,
    }


def ref_census(items: dict[str, tuple[datetime, FeelingEvidenceItemV1]]) -> dict[str, Any]:
    """Distinct cited rows, with and without the ``homeostatic_at_rest`` markers."""
    at_rest = {it.evidence_ref for _, it in items.values() if it.label == "homeostatic_at_rest"}
    other = {it.evidence_ref for _, it in items.values() if it.label != "homeostatic_at_rest"}
    return {
        "refs": len(at_rest | other),
        "refs_cited_only_by_at_rest": len(at_rest - other),
        "refs_excluding_at_rest": len(other),
        "refs_excluding_at_rest_by_table": dict(Counter(r.split(":")[0] for r in other)),
    }


def _newly_blocked(before: Optional[FeelingNewsState], after: FeelingNewsState) -> list[str]:
    """"cap:onset", "gap:recovered", ...: the transition this tick blocked, if it was not the one blocked on the tick before.

    A blocked onset at the cap and a blocked ``recovered`` clear ``last_blocked_key``, so those two are read from what the news
    state did instead: the onset has its own counter, and the episode closed."""
    was = before or FeelingNewsState()
    for name, old, new in (("cap", was.suppressed_cap_events, after.suppressed_cap_events),
                           ("gap", was.suppressed_gap_events, after.suppressed_gap_events)):
        if new > old:
            if after.last_blocked_key:
                return [after.last_blocked_key]
            if after.suppressed_cap_onsets > was.suppressed_cap_onsets:
                return ["cap:onset"]
            return [f"{name}:recovered"]
    return []


def run_replay(
    data: dict[str, Any],
    *,
    days: int,
    tz: ZoneInfo,
    include_learning: bool,
    window_start: Optional[datetime] = None,
    window_end: Optional[datetime] = None,
    collect_frames: bool = False,
    arousal_age: str = "step",
) -> dict[str, Any]:
    days = validate_days(days)
    if arousal_age not in ("step", "row"):
        raise ValueError("arousal_age must be 'step' or 'row'")
    raw_snaps: list[NeedSnapshot] = list(data.get("snapshots") or ())
    raw_bodies: list[BodyConstraintsInput] = list(data.get("bodies") or ())
    if not raw_snaps:
        return {"ticks": 0, "error": "no physiology_state rows"}

    if len(raw_bodies) == len(raw_snaps):
        paired = sorted(zip(raw_snaps, raw_bodies), key=lambda p: utc(p[0].observed_at))
        snapshots = [p[0] for p in paired]
        bodies: list[Optional[BodyConstraintsInput]] = [p[1] for p in paired]
    else:
        snapshots = sorted(raw_snaps, key=lambda s: utc(s.observed_at))
        bodies = [None] * len(snapshots)

    arousals = sorted(list(data.get("arousals") or ()), key=lambda a: utc(a.observed_at))
    faculties = sorted(list(data.get("faculties") or ()), key=lambda f: utc(f.occurred_at))
    acts = sorted(list(data.get("acts") or ()), key=lambda a: utc(a.closed_at))
    turns = sorted(list(data.get("turns") or ()), key=lambda t: utc(t.occurred_at))
    relief_rules: list[ReliefRuleInput] = list(data.get("relief_rules") or ())
    relief_times, relief_batches = group_relief_batches(relief_rules)

    end_ts = utc(window_end) if window_end is not None else utc(snapshots[-1].observed_at)
    start_ts = utc(window_start) if window_start is not None else (end_ts - timedelta(days=days))

    snap_times = [utc(s.observed_at) for s in snapshots]
    arousal_times = [utc(a.observed_at) for a in arousals]
    act_times = [utc(a.closed_at) for a in acts]
    turn_times = [utc(t.occurred_at) for t in turns]
    fac_times = [utc(f.occurred_at) for f in faculties]

    news_state = FeelingNewsState()
    status_counts: Counter[str] = Counter()
    region_counts: Counter[str] = Counter()
    tx_kind_counts: Counter[str] = Counter()
    tx_by_day: Counter[str] = Counter()
    transitions: list[Any] = []
    valences: list[float] = []
    activations: list[float] = []
    frames_out: list[FeelingFrameV1] = []
    all_refs: set[str] = set()
    items_seen: dict[str, tuple[datetime, FeelingEvidenceItemV1]] = {}
    status_by_needs: dict[str, Counter[str]] = {"with_needs": Counter(), "without_needs": Counter()}
    coverage_counts: Counter[float] = Counter()
    dom_why_blind: Counter[str] = Counter()
    arousal_warnings: Counter[str] = Counter()
    need_read: Counter[str] = Counter()
    need_high: Counter[str] = Counter()
    stagnation_item_ticks = 0
    stagnation_item_negative_ticks = 0
    # Independent 4-hour continuous valence <= -0.20 spell tracker (Orion Round 3 Q2 starvation attribution).
    neg_spell_start: Optional[datetime] = None
    neg_spell_reached_4h = False
    eligible_4h_negative_spells = 0
    eligible_4h_negative_windows = 0
    neg_spell_last_mark: Optional[datetime] = None
    longest_negative_spell = timedelta(0)
    # Blocked runs, "<cap|gap>:<kind>" (Orion's review of PR #5976: the live rollup counts ticks and names no kind). onset and
    # recovered count once each. The other kinds stay pending, so one change can count again after a tick where nothing was due.
    blocked_by_kind: Counter[str] = Counter()

    # Per-domain census across every replayed tick (Orion Q2).
    dom_status: dict[str, Counter[str]] = {fam: Counter() for fam in EVIDENCE_FAMILIES}
    dom_items: Counter[str] = Counter()
    dom_nonzero_valence_ticks: Counter[str] = Counter()
    dom_nonzero_mob_ticks: Counter[str] = Counter()
    dom_abs_val_sum: dict[str, float] = {fam: 0.0 for fam in EVIDENCE_FAMILIES}

    top_positive: list[tuple[float, datetime, float, list[str]]] = []
    top_negative: list[tuple[float, datetime, float, list[str]]] = []
    mixed_candidates: list[tuple[float, datetime, float, list[str], float, float]] = []
    progress_under_burden = 0
    ticks = 0

    for idx, snap in enumerate(snapshots):
        now = utc(snap.observed_at)
        if now < start_ts or now > end_ts:
            continue
        ticks += 1

        hist_slice = _slice_window(snapshots, snap_times, now - timedelta(hours=4, minutes=30), now)
        act_slice = _slice_window(acts, act_times, now - timedelta(seconds=DEFAULT_PREDICTIVE_WINDOW_SEC), now)
        turn_slice = _slice_window(turns, turn_times, now - timedelta(seconds=DEFAULT_RELATIONAL_WINDOW_SEC), now)
        fac_slice = _slice_window(faculties, fac_times, now - timedelta(seconds=DEFAULT_CAPABILITY_WINDOW_SEC), now)
        cur_relief = relief_batch_at(relief_times, relief_batches, now)

        ar_idx = bisect.bisect_right(arousal_times, now) - 1
        cur_arousal: Optional[ArousalInput] = None
        if ar_idx >= 0:
            raw_a = arousals[ar_idx]
            cur_arousal = ArousalInput(
                event_id=raw_a.event_id,
                # step: rewritten in this very step. row: only as fresh as the stored row.
                observed_at=now if arousal_age == "step" else raw_a.observed_at,
                level=raw_a.level,
                since=raw_a.since,
                reasons=raw_a.reasons,
                cabinet_temp_c=raw_a.cabinet_temp_c,
                gpu_queue_depth=raw_a.gpu_queue_depth,
            )

        frame = reduce_feeling_frame(
            now,
            need_history=hist_slice,
            relief_rules=cur_relief,
            act_outcomes=act_slice,
            turn_changes=turn_slice,
            arousal=cur_arousal,
            body_constraints=bodies[idx],
            faculty_changes=fac_slice,
            include_learning=include_learning,
        )
        if collect_frames:
            frames_out.append(frame)
        all_refs.update(frame.evidence_refs)
        for it in frame.evidence:
            items_seen.setdefault(it.evidence_id, (now, it))
        arousal_warnings.update(w for w in frame.warnings if w.startswith("arousal_"))
        for need, deficit in snap.deficits.items():
            if deficit is not None:
                need_read[need] += 1
                need_high[need] += deficit >= DEFAULT_STAGNATION_FLOOR
        if any("_stagnating:" in it.label for it in frame.evidence):
            stagnation_item_ticks += 1
            if (frame.readout.valence or 0.0) <= feeling_news_mod.NEGATIVE_ESCALATION_FLOOR:
                stagnation_item_negative_ticks += 1

        for fam, dom in frame.appraisal.by_family().items():
            dom_status[fam][dom.status] += 1
            if dom.status == "unread":
                dom_why_blind[f"{fam}:{dom.why}"] += 1
            dom_items[fam] += dom.item_count
            if dom.positive > 0.0 or dom.negative > 0.0:
                dom_nonzero_valence_ticks[fam] += 1
                dom_abs_val_sum[fam] += abs(dom.positive - dom.negative)
            if dom.mobilization > 0.0:
                dom_nonzero_mob_ticks[fam] += 1

        r = frame.readout
        status_counts[r.status] += 1
        region_counts[
            classify_region(status=r.status, mixed=r.mixed, valence=r.valence, activation=r.activation)
        ] += 1
        status_by_needs["with_needs" if snap.deficits else "without_needs"][r.status] += 1
        coverage_counts[r.coverage] += 1

        if r.valence is not None and r.activation is not None:
            valences.append(r.valence)
            activations.append(r.activation)
            if (snap.deficits.get("horizon") or 0.0) >= 0.40 and r.valence >= 0.12:
                progress_under_burden += 1
            if r.valence >= 0.25:
                top_positive.append((r.valence, now, r.activation, [e.label for e in frame.evidence[:3]]))
            if r.valence <= -0.25:
                top_negative.append((r.valence, now, r.activation, [e.label for e in frame.evidence[:3]]))
            if r.mixed:
                mixed_candidates.append(
                    (
                        min(r.positive_mass, r.negative_mass),
                        now,
                        r.activation,
                        [e.label for e in frame.evidence[:4]],
                        r.valence,
                        r.positive_mass,
                    )
                )

        before = news_state
        news_state, tx = feeling_news(news_state, frame, tz)
        blocked_by_kind.update(_newly_blocked(before, news_state))
        if tx is not None:
            tx_kind_counts[tx.kind] += 1
            tx_by_day[tx.at.astimezone(tz).date().isoformat()] += 1
            transitions.append(tx)

        # Track genuine 4-hour continuous valence <= -0.20 spells independently of budget/episode state.
        if r.status != "unknown" and r.valence is not None and r.valence <= feeling_news_mod.NEGATIVE_ESCALATION_FLOOR:
            if neg_spell_start is None:
                neg_spell_start = now
                neg_spell_reached_4h = False
                neg_spell_last_mark = now
            longest_negative_spell = max(longest_negative_spell, now - neg_spell_start)
            if (now - neg_spell_last_mark) >= feeling_news_mod.STAGNATION_REMINDER_INTERVAL:
                eligible_4h_negative_windows += 1
                neg_spell_last_mark = now
                if not neg_spell_reached_4h:
                    neg_spell_reached_4h = True
                    eligible_4h_negative_spells += 1
        else:
            neg_spell_start = None
            neg_spell_reached_4h = False
            neg_spell_last_mark = None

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
    mixed_candidates.sort(key=lambda x: -x[0])
    distinct_mixed: list[dict[str, Any]] = []
    chosen_mixed_times: list[datetime] = []
    for _score, at, act, lbls, val, pos in mixed_candidates:
        if all(abs((at - prev_t).total_seconds()) >= EXAMPLE_MIN_GAP_SEC for prev_t in chosen_mixed_times):
            chosen_mixed_times.append(at)
            distinct_mixed.append(
                {
                    "at": at.isoformat(),
                    "valence": val,
                    "activation": act,
                    "pos": pos,
                    "neg": round(pos - val, 4),
                    "labels": lbls,
                }
            )
            if len(distinct_mixed) >= 5:
                break

    max_day_events = max(tx_by_day.values(), default=0)
    domain_census = {
        fam: {
            "status_counts": dict(dom_status[fam]),
            "total_items": dom_items[fam],
            "nonzero_valence_ticks": dom_nonzero_valence_ticks[fam],
            "nonzero_valence_pct": round(100.0 * dom_nonzero_valence_ticks[fam] / max(1, ticks), 2),
            "nonzero_mob_ticks": dom_nonzero_mob_ticks[fam],
            "mean_abs_polarity_when_active": (
                round(dom_abs_val_sum[fam] / dom_nonzero_valence_ticks[fam], 4)
                if dom_nonzero_valence_ticks[fam]
                else 0.0
            ),
        }
        for fam in EVIDENCE_FAMILIES
    }

    out: dict[str, Any] = {
        "window_start": start_ts.isoformat(),
        "window_end": end_ts.isoformat(),
        "include_learning": include_learning,
        "ticks": ticks,
        "learned_relief_pairs_latest_batch": sum(1 for r in (relief_batches[-1] if relief_batches else ()) if r.learned),
        "relief_batches_loaded": len(relief_batches),
        "status_counts": {k: status_counts.get(k, 0) for k in ("known", "partial", "mixed", "unknown")},
        "status_counts_by_needs": {k: dict(v) for k, v in status_by_needs.items()},
        "coverage_counts": {str(k): v for k, v in sorted(coverage_counts.items())},
        "blind_reasons": dict(dom_why_blind),
        "arousal_age_basis": arousal_age,
        "arousal_warnings": dict(arousal_warnings),
        "need_share_at_or_above_stagnation_floor": {
            n: {"ticks": need_high[n], "read": need_read[n], "pct": round(100.0 * need_high[n] / need_read[n], 2)}
            for n in sorted(need_read)
        },
        "stagnation_item_ticks": stagnation_item_ticks,
        "stagnation_item_ticks_at_or_below_negative_floor": stagnation_item_negative_ticks,
        "region_counts": dict(region_counts),
        "domain_census": domain_census,
        "valence": _quantiles(valences),
        "activation": _quantiles(activations),
        "corr_abs_valence_activation": _pearson([abs(v) for v in valences], activations),
        "corr_valence_activation": _pearson(valences, activations),
        "progress_under_burden_ticks": progress_under_burden,
        "mixed_ticks": status_counts.get("mixed", 0),
        "news_total": sum(tx_kind_counts.values()),
        "news_by_kind": dict(tx_kind_counts),
        "news_max_per_local_day": max_day_events,
        "_transitions": transitions,
        "news_budget_ok": feeling_news_mod.MAX_EVENTS_PER_DAY is None or max_day_events <= MAX_EVENTS_PER_DAY,
        "news_suppressed_by_gap": news_state.suppressed_by_gap,
        "news_suppressed_by_cap": news_state.suppressed_by_cap,
        "news_suppressed_gap_events": news_state.suppressed_gap_events,
        "news_suppressed_cap_events": news_state.suppressed_cap_events,
        "news_suppressed_cap_onsets": news_state.suppressed_cap_onsets,
        "news_blocked_by_kind": dict(sorted(blocked_by_kind.items())),
        "stagnation_attribution": {
            "longest_negative_spell_h": round(longest_negative_spell.total_seconds() / 3600.0, 2),
            "eligible_4h_negative_spells": eligible_4h_negative_spells,
            "eligible_4h_negative_windows": eligible_4h_negative_windows,
            "emitted_stagnation": tx_kind_counts.get("stagnation", 0),
            "suppressed_by_cap_6": news_state.suppressed_cap_stagnations,
            "suppressed_by_gap": news_state.suppressed_gap_stagnations,
        },
        "news_by_day": dict(sorted(tx_by_day.items())),
        "arousal_replay_caveat": (
            "step: each tick holds the last recorded level, because regulate rewrites the live reading in the "
            "same step that writes the tick; time between ticks is not replayed (audit_arousal_readers.py "
            "reports it). row: each level is only as fresh as its own transition row."
        ),
        "top_positive_examples": _pick_distinct_episodes(top_positive),
        "top_negative_examples": _pick_distinct_episodes(top_negative),
        "mixed_examples": distinct_mixed,
        "_evidence_refs": all_refs,
        "_items": items_seen,
    }
    if collect_frames:
        out["_frames"] = frames_out
    return out


def offers_by_day(transitions: Sequence[Any], tz: ZoneInfo) -> dict[str, Any]:
    """Stored and offered changes per local day, by the rule the service uses. The first days have few earlier changes to
    compare with, and with fewer than 5 of a kind none is held back for size: they show more offers than a later day would."""
    seen: list[StoredChange] = []
    reasons: Counter[str] = Counter()
    days: dict[str, dict[str, int]] = {}
    for tx in transitions:
        change = StoredChange(tx.at, tx.kind, tx.valence, tx.activation)
        decision = offer_decision(change, tx.causes, seen)
        seen.append(change)
        reasons[decision.reason] += 1
        day = days.setdefault(tx.at.astimezone(tz).date().isoformat(), {"stored": 0, "offered": 0})
        day["stored"] += 1
        day["offered"] += int(decision.offered)
    return {"days": days, "reasons": dict(reasons)}


def run_news_sensitivity(frames: Sequence[FeelingFrameV1], tz: ZoneInfo) -> list[dict[str, Any]]:
    """Sweep SALIENT_VALENCE, MIN_GAP, and MAX_EVENTS_PER_DAY over precomputed frames (Orion Q9)."""
    orig_sv = feeling_news_mod.SALIENT_VALENCE
    orig_gap = feeling_news_mod.MIN_GAP
    orig_cap = feeling_news_mod.MAX_EVENTS_PER_DAY
    configs = [
        (0.25, 30, 8),
        (0.30, 30, 8),  # current default
        (0.35, 30, 8),
        (0.40, 30, 8),
        (0.30, 45, 8),
        (0.30, 60, 8),
        (0.35, 45, 8),
        (0.30, 30, 6),
        (0.30, 30, 12),
    ]
    rows: list[dict[str, Any]] = []
    try:
        for sv, gap_m, cap in configs:
            feeling_news_mod.SALIENT_VALENCE = sv
            feeling_news_mod.MIN_GAP = timedelta(minutes=gap_m)
            feeling_news_mod.MAX_EVENTS_PER_DAY = cap
            st = FeelingNewsState()
            by_day: Counter[str] = Counter()
            by_kind: Counter[str] = Counter()
            for fr in frames:
                st, tx = feeling_news(st, fr, tz)
                if tx is not None:
                    by_day[tx.at.astimezone(tz).date().isoformat()] += 1
                    by_kind[tx.kind] += 1
            days_at_cap = sum(1 for c in by_day.values() if c >= cap)
            rows.append(
                {
                    "salient_valence": sv,
                    "min_gap_min": gap_m,
                    "max_per_day": cap,
                    "total_events": sum(by_kind.values()),
                    "days_active": len(by_day),
                    "days_at_cap": days_at_cap,
                    "suppressed_gap": st.suppressed_by_gap,
                    "suppressed_cap": st.suppressed_by_cap,
                    "suppressed_gap_events": st.suppressed_gap_events,
                    "suppressed_cap_events": st.suppressed_cap_events,
                    "suppressed_cap_onsets": st.suppressed_cap_onsets,
                }
            )
    finally:
        feeling_news_mod.SALIENT_VALENCE = orig_sv
        feeling_news_mod.MIN_GAP = orig_gap
        feeling_news_mod.MAX_EVENTS_PER_DAY = orig_cap
    return rows


def run_region_sensitivity(frames: Sequence[FeelingFrameV1]) -> list[dict[str, Any]]:
    """Region shares (percent of all frames) as each provisional band moves, one at a time."""
    d_v, d_a, d_m = VALENCE_NEUTRAL_BAND, ACTIVATION_HIGH_BAND, MIXED_MASS_THRESHOLD
    rows: list[dict[str, Any]] = []
    for v, a, m in (
        (d_v, d_a, d_m), (0.08, d_a, d_m), (0.16, d_a, d_m), (d_v, 0.30, d_m), (d_v, 0.60, d_m),
        (d_v, d_a, 0.15), (d_v, d_a, 0.25), (d_v, d_a, 0.30),
    ):
        regions: Counter[str] = Counter()
        for fr in frames:
            r = fr.readout
            regions[
                classify_region(
                    status=r.status, mixed=r.positive_mass >= m and r.negative_mass >= m,
                    valence=r.valence, activation=r.activation, neutral_band=v, high_band=a,
                )
            ] += 1
        n = max(1, len(frames))
        rows.append(
            {"neutral_band": v, "high_band": a, "mixed_mass": m,
             "share_pct": {k: round(100.0 * c / n, 1) for k, c in sorted(regions.items())}}
        )
    return rows


def run_domain_weight_sensitivity(
    data: dict[str, Any], *, days: int, tz: ZoneInfo, arousal_age: str = "step"
) -> list[dict[str, Any]]:
    """Valence and activation as each domain weight moves, one at a time. Restores the live weights."""
    live_v = dict(feeling_reducer_mod.VALENCE_WEIGHTS)
    live_a = dict(feeling_reducer_mod.ACTIVATION_WEIGHTS)
    rows: list[dict[str, Any]] = []

    def _row(family: Optional[str], valence_weight: Optional[float], activation_weight: Optional[float]) -> dict[str, Any]:
        res = run_replay(data, days=days, tz=tz, include_learning=False, arousal_age=arousal_age)
        return {
            "family": family,
            "valence_weight": valence_weight,
            "activation_weight": activation_weight,
            "valence": res.get("valence"),
            "activation": res.get("activation"),
            "corr_abs_valence_activation": res.get("corr_abs_valence_activation"),
            "news_total": res.get("news_total"),
        }

    try:
        rows.append(_row(None, None, None))
        for fam, authored in live_v.items():
            feeling_reducer_mod.VALENCE_WEIGHTS[fam] = 0.0  # type: ignore[index]
            rows.append(_row(fam, 0.0, live_a[fam]))
            feeling_reducer_mod.VALENCE_WEIGHTS[fam] = authored  # type: ignore[index]
            feeling_reducer_mod.VALENCE_WEIGHTS[fam] = authored * 2.0  # type: ignore[index]
            rows.append(_row(fam, authored * 2.0, live_a[fam]))
            feeling_reducer_mod.VALENCE_WEIGHTS[fam] = authored  # type: ignore[index]
        for fam, authored in live_a.items():
            feeling_reducer_mod.ACTIVATION_WEIGHTS[fam] = 0.0  # type: ignore[index]
            rows.append(_row(fam, live_v[fam], 0.0))
            feeling_reducer_mod.ACTIVATION_WEIGHTS[fam] = authored  # type: ignore[index]
            feeling_reducer_mod.ACTIVATION_WEIGHTS[fam] = authored * 2.0  # type: ignore[index]
            rows.append(_row(fam, live_v[fam], authored * 2.0))
            feeling_reducer_mod.ACTIVATION_WEIGHTS[fam] = authored  # type: ignore[index]
    finally:
        for fam, authored in live_v.items():
            feeling_reducer_mod.VALENCE_WEIGHTS[fam] = authored  # type: ignore[index]
        for fam, authored in live_a.items():
            feeling_reducer_mod.ACTIVATION_WEIGHTS[fam] = authored  # type: ignore[index]
    return rows


def replay_without_signed_item_gains(
    data: dict[str, Any], *, days: int, tz: ZoneInfo, arousal_age: str = "step"
) -> dict[str, Any]:
    """The same replay with both signed-item mobilization gains at 0. One authored coupling stays: a
    ``strained`` reading emits a mobilizing item and a small negative one together (evidence.py)."""
    mod = feeling_appraisal_mod
    saved = (mod.POSITIVE_MOBILIZATION_GAIN, mod.NEGATIVE_MOBILIZATION_GAIN)
    try:
        mod.POSITIVE_MOBILIZATION_GAIN = mod.NEGATIVE_MOBILIZATION_GAIN = 0.0
        res = run_replay(data, days=days, tz=tz, include_learning=False, arousal_age=arousal_age)
    finally:
        mod.POSITIVE_MOBILIZATION_GAIN, mod.NEGATIVE_MOBILIZATION_GAIN = saved
    return _brief(res)


def _brief(res: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "ticks", "arousal_age_basis", "arousal_warnings", "status_counts", "region_counts", "valence", "activation",
        "corr_abs_valence_activation", "corr_valence_activation", "news_total", "news_by_kind",
    )
    return {**{k: res.get(k) for k in keys}, "embodied": (res.get("domain_census") or {}).get("embodied")}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Feeling replay over live orion_readonly Postgres history.")
    parser.add_argument("--days", type=int, default=14, help="Trailing days to replay (default: 14).")
    parser.add_argument("--tz", default="America/New_York", help="Local timezone for daily news budgets.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON summary.")
    parser.add_argument("--skip-ref-check", action="store_true", help="Skip live Postgres verification of evidence_refs.")
    parser.add_argument(
        "--sensitivity", action="store_true",
        help="Run news-threshold and domain-weight sensitivity sweeps.",
    )
    parser.add_argument(
        "--arousal-age", choices=("step", "row"), default="step",
        help="Age of the arousal reading at each tick (module docstring). The other one is printed beside it.",
    )
    parser.add_argument("--split-half", action="store_true", help="Run split-half temporal stability check.")
    parser.add_argument("--no-daily-limit", action="store_true",
                        help="Store without the daily limit, as with FEELING_NOTICED_ENABLED, and show what is offered per day.")
    args = parser.parse_args(argv)
    if args.no_daily_limit:
        feeling_news_mod.MAX_EVENTS_PER_DAY = None

    days = validate_days(args.days)
    tz = ZoneInfo(args.tz)
    data = load_history(days)
    default_res = run_replay(data, days=days, tz=tz, include_learning=False, collect_frames=args.sensitivity,
                             arousal_age=args.arousal_age)
    diag_res = run_replay(data, days=days, tz=tz, include_learning=True, arousal_age=args.arousal_age)
    other_age = "row" if args.arousal_age == "step" else "step"
    comparisons = {
        f"arousal_age_{other_age}": _brief(
            run_replay(data, days=days, tz=tz, include_learning=False, arousal_age=other_age)
        ),
        "no_signed_item_gains": replay_without_signed_item_gains(data, days=days, tz=tz, arousal_age=args.arousal_age),
    }
    # load_history pads one extra day for lookback; keep every comparison inside the asked window.
    last_tick = max((utc(s.observed_at) for s in data["snapshots"]), default=None)
    needs_ticks = sorted(
        utc(s.observed_at) for s in data["snapshots"]
        if s.deficits and utc(s.observed_at) >= last_tick - timedelta(days=days)
    )
    if needs_ticks:
        comparisons["ticks_since_first_needs"] = _brief(
            run_replay(data, days=days, tz=tz, include_learning=False, window_start=needs_ticks[0],
                       arousal_age=args.arousal_age)
        )
    offers = offers_by_day(default_res.pop("_transitions", ()), tz)
    diag_res.pop("_transitions", None)
    default_items = default_res.pop("_items", {})
    census = ref_census(default_items)
    items = {**diag_res.pop("_items", {}), **default_items}

    refs = set(default_res.pop("_evidence_refs", set())) | set(diag_res.pop("_evidence_refs", set()))
    frames = default_res.pop("_frames", [])

    ref_check: Optional[dict[str, Any]] = None
    content_check: Optional[dict[str, Any]] = None
    if not args.skip_ref_check:
        ref_check = verify_evidence_refs(refs)
        content_check = verify_evidence_content(items)

    sensitivity = run_news_sensitivity(frames, tz) if args.sensitivity else None
    region_sensitivity = run_region_sensitivity(frames) if args.sensitivity else None
    domain_weight_sensitivity = (
        run_domain_weight_sensitivity(data, days=days, tz=tz, arousal_age=args.arousal_age) if args.sensitivity else None
    )

    split_half: Optional[dict[str, Any]] = None
    if args.split_half and needs_ticks:
        first_t, last_t = needs_ticks[0], needs_ticks[-1]
        mid_t = first_t + (last_t - first_t) / 2
        h1 = run_replay(data, days=days, tz=tz, include_learning=False, window_start=first_t, window_end=mid_t,
                        arousal_age=args.arousal_age)
        h2 = run_replay(data, days=days, tz=tz, include_learning=False, window_start=mid_t, window_end=last_t,
                        arousal_age=args.arousal_age)
        split_half = {
            "arousal_age_basis": args.arousal_age,
            "first_needs_at": first_t.isoformat(),
            "midpoint": mid_t.isoformat(),
            "last_needs_at": last_t.isoformat(),
            "half_1": {
                "ticks": h1["ticks"],
                "status_counts": h1["status_counts"],
                "valence": h1["valence"],
                "activation": h1["activation"],
                "corr_abs_valence_activation": h1["corr_abs_valence_activation"],
            },
            "half_2": {
                "ticks": h2["ticks"],
                "status_counts": h2["status_counts"],
                "valence": h2["valence"],
                "activation": h2["activation"],
                "corr_abs_valence_activation": h2["corr_abs_valence_activation"],
            },
        }

    payload = {
        "replay_default": default_res,
        "replay_with_learning_diagnostic": diag_res,
        "comparisons": comparisons,
        "evidence_ref_verification": ref_check,
        "evidence_content_verification": content_check,
        "evidence_ref_census": census,
        "region_sensitivity": region_sensitivity,
        "domain_weight_sensitivity": domain_weight_sensitivity,
        "sensitivity": sensitivity,
        "offers": offers,
        "split_half_stability": split_half,
        "input_counts": {k: len(v) for k, v in data.items()},
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== Feeling Patch 0 Historical Replay ({days} days, orion_readonly) ===")
    print(f"Window: {default_res.get('window_start')} -> {default_res.get('window_end')}")
    print(f"Inputs loaded: {payload['input_counts']} (relief batches: {default_res.get('relief_batches_loaded')})")
    print(f"Learned relief pairs (latest batch): {default_res.get('learned_relief_pairs_latest_batch')}")
    for label, res in (("Default (learning excluded)", default_res), ("Diagnostic (learning included)", diag_res)):
        print(f"\n--- {label} ---")
        print(f"Ticks: {res['ticks']}")
        print(f"Status: {res['status_counts']} by needs: {res['status_counts_by_needs']}")
        print(f"Coverage: {res['coverage_counts']} blind: {res['blind_reasons']}")
        print(f"Arousal age basis: {res['arousal_age_basis']} warnings: {res['arousal_warnings']}")
        print(f"Needs at/above stagnation floor: {res['need_share_at_or_above_stagnation_floor']}")
        print(
            f"Stagnation items on {res['stagnation_item_ticks']} ticks, of which valence at/below the negative floor: "
            f"{res['stagnation_item_ticks_at_or_below_negative_floor']}"
        )
        print(f"Regions: {res['region_counts']}")
        print(f"Valence: {res['valence']}")
        print(f"Activation: {res['activation']}")
        print(
            f"Axis correlation: corr(|valence|, activation)={res['corr_abs_valence_activation']}, "
            f"corr(valence, activation)={res['corr_valence_activation']}"
        )
        print(f"Progress-under-burden ticks (horizon>=0.40 & valence>=0.12): {res['progress_under_burden_ticks']}")
        print(
            f"Feeling news: total={res['news_total']}, max_per_day={res['news_max_per_local_day']} "
            f"(budget_ok={res['news_budget_ok']}), suppressed_gap_ticks={res['news_suppressed_by_gap']} "
            f"(events={res['news_suppressed_gap_events']}), suppressed_cap_ticks={res['news_suppressed_by_cap']} "
            f"(events={res['news_suppressed_cap_events']}, cap_onsets={res['news_suppressed_cap_onsets']}), "
            f"by_kind={res['news_by_kind']}, blocked_by_kind={res['news_blocked_by_kind']}"
        )
        print(f"Stagnation attribution: {res['stagnation_attribution']}")
        print("Per-domain census:")
        for fam, dc in res["domain_census"].items():
            print(
                f"  {fam}: status={dc['status_counts']} items={dc['total_items']} "
                f"nonzero_val={dc['nonzero_valence_ticks']} ({dc['nonzero_valence_pct']}%) "
                f"nonzero_mob={dc['nonzero_mob_ticks']} mean_|pol|={dc['mean_abs_polarity_when_active']}"
            )

    stored_days = [d["stored"] for d in offers["days"].values()]
    offered_days = [d["offered"] for d in offers["days"].values()]
    print(f"\nStored and offered per local day ({'no daily limit' if args.no_daily_limit else 'with the daily limit'}):")
    for day, d in sorted(offers["days"].items()):
        print(f"  {day}: stored={d['stored']} offered={d['offered']}")
    print(f"  stored: total={sum(stored_days)} max={max(stored_days, default=0)} mean={sum(stored_days) / max(1, days):.1f} a day; "
          f"offered: total={sum(offered_days)} max={max(offered_days, default=0)} mean={sum(offered_days) / max(1, days):.1f} a day; "
          f"reasons={offers['reasons']}")

    print("\nComparisons (learning excluded):")
    for label, brief in comparisons.items():
        print(f"  {label}: {brief}")
    if region_sensitivity is not None:
        print("\nRegion band sensitivity:")
        for row in region_sensitivity:
            print(f"  {row}")
    if domain_weight_sensitivity is not None:
        print("\nDomain weight sensitivity:")
        for row in domain_weight_sensitivity:
            print(f"  {row}")
    print(f"\nEvidence refs with and without at_rest markers (learning excluded): {census}")
    if content_check is not None:
        print(f"\nEvidence content verification: {content_check}")

    if ref_check is not None:
        print(
            f"\nEvidence ref verification: total={ref_check['total_distinct_refs']}, "
            f"missing={ref_check['missing_count']}, ok={ref_check['ok']}, by_table={ref_check['by_table']}"
        )
    if split_half is not None:
        print(f"\nSplit-half temporal stability (arousal age: {split_half['arousal_age_basis']}):")
        print(f"  Half 1 ({split_half['first_needs_at']} .. {split_half['midpoint']}): {split_half['half_1']}")
        print(f"  Half 2 ({split_half['midpoint']} .. {split_half['last_needs_at']}): {split_half['half_2']}")
    if sensitivity is not None:
        print("\nNews threshold sensitivity:")
        for row in sensitivity:
            print(f"  {row}")

    ok = bool(default_res.get("news_budget_ok")) and all(c is None or c["ok"] for c in (ref_check, content_check))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
