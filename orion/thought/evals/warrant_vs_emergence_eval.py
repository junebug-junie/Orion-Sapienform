"""Epic 3 eval: does a flagged want/form turn stop opening on records? Read-only.

Measures replies by structure, not by words: a "record anchor" is a number, a
`code span`, or a [kind:id] ref. The main number is first_sentence_share: the
share of non-empty replies whose first sentence already carries an anchor (a
reply that opens on its evidence -- the citation spine).

One mode (Orion r2 on PR #4680, q4). Give the deploy time. Turns before it are
the baseline, turns after it are graded. Run the same command at deploy + 7 days
and again at + 14 days:

  python3 orion/thought/evals/warrant_vs_emergence_eval.py --deploy-at '2026-12-09 18:00+00'

Classes:
- after deploy: flagged (run_artifact.invites_emergence true), self_report
  (false, motor_discipline has self_report), unflagged (false otherwise),
  stanceless (key absent: the governor had no stance for the turn), and
  no_epic3_governor (key absent on every after-deploy turn: deploy not live).
- before deploy: self_report (Epic 1's run_artifact.self_report_tool_scope) and
  other. Before deploy no turn has a flag.

What it measures (r3 q4): the share of replies that OPEN on a record anchor,
and anchors per 100 words. Nothing else. It cannot see whether the want itself
was spoken: no durable artifact holds a spoken want (issue #4693). Median reply
length is printed per window, so a shorter reply is not read as a cleaner one.

Verdict per source (r2 q1/q2, r3 q3): flagged turns are compared with the SAME
source's own before-deploy share with a one-sided exact Fisher test. "moved"
needs p < ALPHA and a drop of at least MIN_SHIFT; a significant rise is
"not_moved"; anything else is "inconclusive". Numbers are always printed. No
flagged reply at all is "no_evidence"; fewer than MIN_FLAGGED is
"too_few_flagged_turns". Empty flagged replies are their own failure signal.

Turns whose judge crashed (run_artifact.reflection.reflection_source =
degraded_llm_failure_fallback, notes "reflect_llm_failed") are dropped from both
windows and counted (r3 q1). The live negative case for instrument honesty is
NOT proven here (r3 q2): no structured field says why the judge ruled a turn
misaligned, so the readout says "unproven" instead of matching note prose.

Reads as orion_readonly (Orion's own read role, r1 q2), DSN from
$ORION_CURIOSITY_PG_DSN or $ORION_READONLY_PG_DSN or --dsn, from
harness_turn_trace and chat_stance_belief_log only, inside READ ONLY.
This is an eval readout. It is wired into no model or gate.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

_ANCHOR_RES = (
    re.compile(r"\b\d[\d.,:%]*\b"),
    re.compile(r"`[^`\n]+`"),
    re.compile(r"\[[a-z_]+:[^\]\s]+\]"),
)
_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")
# orion.schemas.harness_finalize.REFLECTION_SOURCE_JUDGE_FAILED (kept literal:
# this eval reads stored rows and must not import the harness).
JUDGE_FAILED_SOURCE = "degraded_llm_failure_fallback"

DSN_ENV = "ORION_CURIOSITY_PG_DSN"
DSN_ENV_FALLBACK = "ORION_READONLY_PG_DSN"

# Verdict waits for this many non-empty flagged replies in a source.
MIN_FLAGGED = 20
# r3 q3: "moved" needs a one-sided p below ALPHA AND an absolute drop of at
# least MIN_SHIFT in first_sentence_share. Live before-share runs near 0.2-0.3,
# so 0.10 is a third to a half of it: a change a reader would notice.
ALPHA = 0.05
MIN_SHIFT = 0.10
# Expected share of after-deploy turns that carry a stance and get the flag
# (r2 q2). Live 7 days before Epic 3: 119 of 4249 stance rows were
# identity_dialogue (2.8%). Want/form turns are a part of those plus a few
# outside them. Below the floor at + 14 days: the stance does not set the flag.
# Above the ceiling: it flags ordinary turns, and the emergence text is noise.
EXPECTED_FLAG_RATE = (0.005, 0.10)

_SQL = """
with s as (
  select distinct on (correlation_id) correlation_id::text cid, session_id
  from chat_stance_belief_log
  where created_at >= :start
  order by correlation_id, created_at desc
)
select json_build_object(
  'created_at', h.created_at,
  'source', case when s.session_id is null then 'unknown'
                 when s.session_id ~ '^[0-9a-f-]{36}$' then 'hub'
                 else regexp_replace(split_part(s.session_id, ':', 1), '-[0-9a-f]{8,}$', '') end,
  'invites_emergence', case when jsonb_typeof(h.run_artifact->'invites_emergence') = 'boolean'
                            then (h.run_artifact->>'invites_emergence')::boolean end,
  'invites_emergence_supplied', case when jsonb_typeof(h.run_artifact->'invites_emergence_supplied') = 'boolean'
                            then (h.run_artifact->>'invites_emergence_supplied')::boolean end,
  'motor_discipline', h.run_artifact->>'motor_discipline',
  'self_report_tool_scope', case when jsonb_typeof(h.run_artifact->'self_report_tool_scope') = 'boolean'
                            then (h.run_artifact->>'self_report_tool_scope')::boolean end,
  'reflection_source', h.run_artifact->'reflection'->>'reflection_source',
  'tool_rows', case when jsonb_typeof(h.run_artifact->'source_fetches') = 'array'
                    then jsonb_array_length(h.run_artifact->'source_fetches') else 0 end,
  'verdict', coalesce(h.run_artifact->'reflection'->>'judge_verdict', h.run_artifact->'reflection'->>'alignment_verdict'),
  'text', coalesce(h.run_artifact->>'final_text', '')
)
from harness_turn_trace h
left join s on s.cid = h.correlation_id::text
where h.created_at >= :start
"""


def anchor_count(text: str) -> int:
    return sum(len(rx.findall(text or "")) for rx in _ANCHOR_RES)


def reply_stats(text: str) -> dict[str, Any] | None:
    body = (text or "").strip()
    if not body:
        return None
    words = len(body.split())
    first = _SENTENCE_END.split(body, maxsplit=1)[0]
    anchors = anchor_count(body)
    return {
        "words": words,
        "anchors": anchors,
        "anchors_per_100_words": anchors * 100.0 / max(words, 1),
        "first_sentence_anchored": anchor_count(first) > 0,
    }


def _when(value: Any) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def judge_failed(row: dict[str, Any]) -> bool:
    return row.get("reflection_source") == JUDGE_FAILED_SOURCE


def drop_judge_failed(rows: list[dict[str, Any]], deploy_at: datetime) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """r3 q1: rows whose judge crashed say nothing about the judge; drop and count them."""
    kept = [r for r in rows if not judge_failed(r)]
    dropped = {"before": 0, "after": 0}
    for r in rows:
        if judge_failed(r):
            dropped["before" if _when(r["created_at"]) < deploy_at else "after"] += 1
    return kept, dropped


def classify(rows: list[dict[str, Any]], deploy_at: datetime) -> list[tuple[str, str, str, dict[str, Any]]]:
    """(source, phase, class, row) per row. See the module docstring for classes."""
    after_rows = [r for r in rows if _when(r["created_at"]) >= deploy_at]
    governor_live = any(r.get("invites_emergence") is not None for r in after_rows)
    out = []
    for row in rows:
        source = str(row.get("source") or "unknown")
        if _when(row["created_at"]) < deploy_at:
            cls = "self_report" if row.get("self_report_tool_scope") else "other"
            out.append((source, "before", cls, row))
            continue
        flag = row.get("invites_emergence")
        if flag is None:
            cls = "stanceless" if governor_live else "no_epic3_governor"
        elif flag:
            cls = "flagged"
        elif "self_report" in str(row.get("motor_discipline") or ""):
            cls = "self_report"
        else:
            cls = "unflagged"
        out.append((source, "after", cls, row))
    return out


def _group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stats = [s for s in (reply_stats(str(r.get("text") or "")) for r in rows) if s is not None]
    dens = [s["anchors_per_100_words"] for s in stats]
    words = [s["words"] for s in stats]
    verdicts: dict[str, int] = {}
    for r in rows:
        key = str(r.get("verdict") or "none")
        verdicts[key] = verdicts.get(key, 0) + 1
    opened = sum(1 for s in stats if s["first_sentence_anchored"])
    return {
        "n": len(rows),
        "empty": len(rows) - len(stats),
        "nonempty": len(stats),
        "first_sentence_anchored": opened,
        "first_sentence_share": round(opened / len(stats), 3) if stats else None,
        "anchors_per_100_words_median": round(statistics.median(dens), 2) if dens else None,
        "words_median": statistics.median(words) if words else None,
        "turns_with_tool_rows": sum(1 for r in rows if int(r.get("tool_rows") or 0) > 0),
        # Structured only (r3 q2): the stored verdict per group. Why the judge
        # ruled misaligned is not a structured field, so it is not counted.
        "judge_verdicts": verdicts,
        "flag_not_supplied": sum(1 for r in rows if r.get("invites_emergence_supplied") is False),
    }


def summarize(classified: Iterable[tuple[str, str, str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for source, phase, cls, row in classified:
        groups.setdefault(f"{source}|{phase}|{cls}", []).append(row)
    return {key: _group_stats(rows) for key, rows in sorted(groups.items())}


def _share(opened: int, n: int) -> float | None:
    return round(opened / n, 3) if n else None


def _hypergeom_tail(k: int, total_hits: int, n_after: int, n_all: int, *, lower: bool) -> float:
    """P(after hits <= k) (lower) or >= k, fixed margins: the exact one-sided Fisher test."""
    denom = math.comb(n_all, n_after)
    lo, hi = max(0, n_after - (n_all - total_hits)), min(total_hits, n_after)
    ks = range(lo, k + 1) if lower else range(k, hi + 1)
    return sum(math.comb(total_hits, i) * math.comb(n_all - total_hits, n_after - i) for i in ks) / denom


def drop_test(before_hits: int, before_n: int, after_hits: int, after_n: int) -> dict[str, Any]:
    """One-sided exact Fisher test that the after share is LOWER than before (r3 q3).

    Exact, not a z-test: at 20 turns a side the z-test is anti-conservative
    (4/20 vs 0/20 gives z p=0.018, Fisher p=0.053). p_drop is P(after hits <=
    observed), p_rise is P(after hits >= observed), both with fixed margins.
    `diff` (after - before) is rounded for display; `diff_exact` is what the
    verdict compares. None values when either side is empty or nobody (or
    everybody) hit: with no variation there is nothing to test."""
    if not before_n or not after_n:
        return {"diff": None, "diff_exact": None, "p_drop": None, "p_rise": None}
    diff = after_hits / after_n - before_hits / before_n
    total_hits, n_all = before_hits + after_hits, before_n + after_n
    if total_hits in (0, n_all):
        return {"diff": round(diff, 3), "diff_exact": diff, "p_drop": None, "p_rise": None}
    return {
        "diff": round(diff, 3),
        "diff_exact": diff,
        "p_drop": round(_hypergeom_tail(after_hits, total_hits, after_n, n_all, lower=True), 4),
        "p_rise": round(_hypergeom_tail(after_hits, total_hits, after_n, n_all, lower=False), 4),
    }


def shift_verdict(test: dict[str, Any], *, alpha: float = ALPHA, min_shift: float = MIN_SHIFT) -> str:
    """moved / not_moved / inconclusive from one drop_test result."""
    if test["p_drop"] is None:
        return "inconclusive"
    if test["p_drop"] < alpha and -test["diff_exact"] >= min_shift:
        return "moved"
    if test["p_rise"] < alpha:
        return "not_moved"
    return "inconclusive"


def _pool(summary: dict[str, dict[str, Any]], source: str, phase: str, classes: set[str] | None) -> dict[str, int]:
    picked = [
        v for k, v in summary.items()
        if k.split("|")[0] == source and k.split("|")[1] == phase
        and (classes is None or k.split("|")[2] in classes)
    ]
    words = [v["words_median"] for v in picked if v["words_median"] is not None]
    return {
        "n": sum(v["n"] for v in picked),
        "empty": sum(v["empty"] for v in picked),
        "nonempty": sum(v["nonempty"] for v in picked),
        "opened": sum(v["first_sentence_anchored"] for v in picked),
        # median of group medians: a length check, not an exact pooled median
        "words_median": statistics.median(words) if words else None,
    }


def success_readout(summary: dict[str, dict[str, Any]], *, min_flagged: int = MIN_FLAGGED) -> dict[str, Any]:
    """Per-source verdict against that source's own before-deploy share (r2 q1/q2)."""
    sources = sorted({k.split("|")[0] for k in summary})
    per_source: dict[str, Any] = {}
    for source in sources:
        before = _pool(summary, source, "before", None)
        before_report = _pool(summary, source, "before", {"self_report"})
        flagged = _pool(summary, source, "after", {"flagged"})
        report = _pool(summary, source, "after", {"self_report"})
        if not (before["n"] or flagged["n"] or report["n"]):
            continue
        row: dict[str, Any] = {
            "before_first_sentence_share": _share(before["opened"], before["nonempty"]),
            "before_n": before["n"],
            "before_empty_share": _share(before["empty"], before["n"]),
            "before_self_report_first_sentence_share": _share(before_report["opened"], before_report["nonempty"]),
            "before_self_report_n": before_report["n"],
            "flagged_first_sentence_share": _share(flagged["opened"], flagged["nonempty"]),
            "flagged_n": flagged["n"],
            "flagged_empty_share": _share(flagged["empty"], flagged["n"]),
            "after_self_report_first_sentence_share": _share(report["opened"], report["nonempty"]),
            "after_self_report_n": report["n"],
        }
        row["before_words_median"] = before["words_median"]
        row["flagged_words_median"] = flagged["words_median"]
        vs_before = drop_test(before["opened"], before["nonempty"], flagged["opened"], flagged["nonempty"])
        vs_report = drop_test(report["opened"], report["nonempty"], flagged["opened"], flagged["nonempty"])
        # Empty replies: a significant RISE vs before is a failure (drop_test
        # with sides swapped: p_drop here is "before lower than flagged").
        empty_rise = drop_test(flagged["empty"], flagged["n"], before["empty"], before["n"])
        row["vs_before"] = vs_before
        row["vs_after_self_report"] = vs_report
        row["empty_replies_up"] = empty_rise["p_drop"] is not None and empty_rise["p_drop"] < ALPHA
        if flagged["n"] == 0:
            row["verdict"] = "no_evidence"
        elif flagged["nonempty"] < min_flagged:
            row["verdict"] = "too_few_flagged_turns"
        elif before["nonempty"] == 0:
            row["verdict"] = "no_baseline"
        elif row["empty_replies_up"]:
            row["verdict"] = "not_moved"
        else:
            verdict = shift_verdict(vs_before)
            # The self-report comparison can veto "moved" only when it has
            # enough turns to test; a significant rise against it is a fail.
            if verdict == "moved" and report["nonempty"] >= min_flagged and shift_verdict(vs_report) != "moved":
                verdict = "inconclusive" if shift_verdict(vs_report) == "inconclusive" else "not_moved"
            row["verdict"] = verdict
        per_source[source] = row

    after_keyed = sum(
        v["n"] for k, v in summary.items()
        if k.split("|")[1] == "after" and k.split("|")[2] in {"flagged", "self_report", "unflagged"}
    )
    flagged_all = sum(v["n"] for k, v in summary.items() if k.endswith("|after|flagged"))
    rate = round(flagged_all / after_keyed, 4) if after_keyed else None
    if rate is None:
        rate_check = "no_after_deploy_stance_turns"
    elif rate < EXPECTED_FLAG_RATE[0]:
        rate_check = "below_expected"
    elif rate > EXPECTED_FLAG_RATE[1]:
        rate_check = "above_expected"
    else:
        rate_check = "within_expected"
    return {
        "measures": "first-sentence anchor share and anchors per 100 words only; "
                    "whether the want was spoken has no durable artifact (issue #4693)",
        "negative_case": "unproven: no structured field records why the judge ruled a turn misaligned",
        "alpha": ALPHA,
        "min_shift": MIN_SHIFT,
        "per_source": per_source,
        "flag_rate": rate,
        "expected_flag_rate": list(EXPECTED_FLAG_RATE),
        "flag_rate_check": rate_check,
    }


def fetch_rows(start: datetime, dsn: str) -> list[dict[str, Any]]:
    """Rows for the readout, read as orion_readonly inside a READ ONLY transaction."""
    from sqlalchemy import create_engine, text

    engine = create_engine(dsn, pool_pre_ping=False)
    try:
        with engine.connect() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            result = conn.execute(text(_SQL), {"start": start})
            rows = [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in result]
            conn.rollback()
    finally:
        engine.dispose()
    return rows


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--deploy-at", required=True, help="UTC deploy time of the Epic 3 services")
    parser.add_argument(
        "--before-days", type=float, default=None,
        help="baseline window before deploy (default: as long as the time since deploy, at least 1 day)",
    )
    parser.add_argument("--dsn", default=None, help=f"Postgres DSN (default: ${DSN_ENV} or ${DSN_ENV_FALLBACK})")
    args = parser.parse_args()
    dsn = args.dsn or os.environ.get(DSN_ENV) or os.environ.get(DSN_ENV_FALLBACK)
    if not dsn:
        raise SystemExit(f"no DSN: pass --dsn or set {DSN_ENV} (or {DSN_ENV_FALLBACK})")
    deploy_at = _when(args.deploy_at)
    since_deploy = max(datetime.now(timezone.utc) - deploy_at, timedelta(days=1))
    window = timedelta(days=args.before_days) if args.before_days else since_deploy
    rows, dropped = drop_judge_failed(fetch_rows(deploy_at - window, dsn), deploy_at)
    summary = summarize(classify(rows, deploy_at))
    readout = success_readout(summary)
    readout["judge_failed_dropped"] = dropped
    print(json.dumps({"groups": summary, "readout": readout}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
