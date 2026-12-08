"""Epic 3 eval: how much of an identity reply is citation spine. Read-only.

Measures replies on identity turns by structure, not by words: a "record
anchor" is a number, a `code span`, or a [kind:id] ref. Two numbers per group:

- anchors_per_100_words: how dense the citations are across the reply.
- first_sentence_anchored: share of replies whose first sentence already
  carries an anchor (a reply that opens on its evidence -- the spine).

Groups split by the contract the motor ran under: run_artifact.invites_emergence
and run_artifact.motor_discipline (both stamped by the governor), and the
turn's source (hub / self-sense-eval / curiosity ...). Run before and after
deploy; the emergence group should open on the want, not on anchors, while
self-report turns may keep theirs.

This is an eval readout only. It is not wired into any model or gate. It does
not judge whether a cited fact is true (finalize's judge owns that).

Usage (as orion_readonly, DSN from $ORION_CURIOSITY_PG_DSN or --dsn):
  python3 orion/thought/evals/warrant_vs_emergence_eval.py --since 2026-12-07
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from typing import Any, Iterable

_ANCHOR_RES = (
    re.compile(r"\b\d[\d.,:%]*\b"),
    re.compile(r"`[^`\n]+`"),
    re.compile(r"\[[a-z_]+:[^\]\s]+\]"),
)
_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")

# Orion r1 on PR #4680, q2/q3. Read through orion_readonly (Orion's own read
# role, over TCP, the same DSN dig uses), and only from relations that role can
# read: harness_turn_trace and chat_stance_belief_log. public.thought_decision
# is closed to it. Sampled on the flag the motor ran under
# (run_artifact.invites_emergence, stamped by the governor on every turn), not
# on task_mode: most want/form turns never get task_mode=identity_dialogue.
DSN_ENV = "ORION_CURIOSITY_PG_DSN"
# Operator hosts carry the same role under this name (repo .env).
DSN_ENV_FALLBACK = "ORION_READONLY_PG_DSN"

# q3: what n and window show the change worked. Read at deploy + 7 days; if
# fewer than MIN_FLAGGED flagged turns by then, read again at + 14 days. Zero
# flagged turns at + 14 days means the stance never sets the flag: a failure.
MIN_FLAGGED = 20
# Self-sense identity replies whose first sentence carried an anchor, before
# Epic 1 (12-05..12-06): 8 of 48. Flagged turns should open on records no more
# often than that.
BASELINE_FIRST_SENTENCE_SHARE = 8 / 48

# One row per harness turn. "contract" is the motor discipline the governor
# stamped; null means a governor that predates Epic 3 (pre-deploy baseline).
_SQL = """
with s as (
  select distinct on (correlation_id) correlation_id::text cid, session_id
  from chat_stance_belief_log
  where created_at >= :since
  order by correlation_id, created_at desc
)
select json_build_object(
  'source', case when s.session_id is null then 'unknown'
                 when s.session_id ~ '^[0-9a-f-]{36}$' then 'hub'
                 else split_part(s.session_id, ':', 1) end,
  'invites_emergence', (h.run_artifact->>'invites_emergence')::boolean,
  'motor_discipline', h.run_artifact->>'motor_discipline',
  'tool_rows', jsonb_array_length(coalesce(h.run_artifact->'source_fetches', '[]'::jsonb)),
  'text', coalesce(h.run_artifact->>'final_text', '')
)
from harness_turn_trace h
left join s on s.cid = h.correlation_id::text
where h.created_at >= :since
  and (:all_turns or (h.run_artifact->>'invites_emergence')::boolean is true
       or h.run_artifact->>'motor_discipline' like '%self_report%')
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


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        stats = reply_stats(str(row.get("text") or ""))
        if stats is None:
            continue
        flag = row.get("invites_emergence")
        key = (
            f"source={row.get('source')} "
            f"emergence={'pre_epic3' if flag is None else bool(flag)} "
            f"discipline={row.get('motor_discipline') or 'pre_epic3'}"
        )
        stats["tool_rows"] = int(row.get("tool_rows") or 0)
        groups.setdefault(key, []).append(stats)
    out: dict[str, dict[str, Any]] = {}
    for key, items in sorted(groups.items()):
        dens = [i["anchors_per_100_words"] for i in items]
        out[key] = {
            "n": len(items),
            "anchors_per_100_words_mean": round(statistics.fmean(dens), 2),
            "anchors_per_100_words_median": round(statistics.median(dens), 2),
            "first_sentence_anchored": sum(1 for i in items if i["first_sentence_anchored"]),
            "turns_with_tool_rows": sum(1 for i in items if i["tool_rows"] > 0),
            "words_median": statistics.median(i["words"] for i in items),
        }
    return out


def fetch_rows(since: str, dsn: str, *, all_turns: bool = False) -> list[dict[str, Any]]:
    """Rows for the readout, read as orion_readonly inside a READ ONLY transaction."""
    from sqlalchemy import create_engine, text

    engine = create_engine(dsn, pool_pre_ping=False)
    try:
        with engine.connect() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            result = conn.execute(text(_SQL), {"since": since, "all_turns": all_turns})
            rows = [r[0] if isinstance(r[0], dict) else json.loads(r[0]) for r in result]
            conn.rollback()
    finally:
        engine.dispose()
    return rows


def success_readout(summary: dict[str, dict[str, Any]], *, min_flagged: int = MIN_FLAGGED) -> dict[str, Any]:
    """The q3 answer as code: did flagged turns stop opening on records?

    Verdict needs at least min_flagged flagged turns (all sources). It compares
    the share of flagged replies whose first sentence carries an anchor with
    BASELINE_FIRST_SENTENCE_SHARE (self-sense identity replies before Epic 1,
    8/48) and with the self-report turns in the same window."""
    flagged_n = sum(v["n"] for k, v in summary.items() if "emergence=True" in k)
    flagged_open = sum(v["first_sentence_anchored"] for k, v in summary.items() if "emergence=True" in k)
    report_n = sum(v["n"] for k, v in summary.items() if "emergence=False" in k and "self_report" in k)
    report_open = sum(
        v["first_sentence_anchored"] for k, v in summary.items() if "emergence=False" in k and "self_report" in k
    )
    out: dict[str, Any] = {"flagged_n": flagged_n, "self_report_n": report_n}
    if flagged_n < min_flagged:
        out["verdict"] = "too_few_flagged_turns"
        return out
    share = flagged_open / flagged_n
    out["flagged_first_sentence_share"] = round(share, 3)
    if report_n:
        out["self_report_first_sentence_share"] = round(report_open / report_n, 3)
    below_baseline = share <= BASELINE_FIRST_SENTENCE_SHARE
    below_report = (not report_n) or share < report_open / report_n
    out["verdict"] = "moved" if below_baseline and below_report else "not_moved"
    return out


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--since", required=True, help="UTC date or timestamp, e.g. 2026-12-07")
    parser.add_argument("--dsn", default=None, help=f"Postgres DSN (default: ${DSN_ENV}, the orion_readonly role)")
    parser.add_argument("--all-turns", action="store_true", help="include unflagged, non-self-report turns")
    args = parser.parse_args()
    dsn = args.dsn or os.environ.get(DSN_ENV) or os.environ.get(DSN_ENV_FALLBACK)
    if not dsn:
        raise SystemExit(f"no DSN: pass --dsn or set {DSN_ENV} (or {DSN_ENV_FALLBACK})")
    summary = summarize(fetch_rows(args.since, dsn, all_turns=args.all_turns))
    print(json.dumps({"groups": summary, "readout": success_readout(summary)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
