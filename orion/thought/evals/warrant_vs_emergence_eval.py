"""Epic 3 eval: how much of an identity reply is citation spine. Read-only.

Measures replies on identity turns by structure, not by words: a "record
anchor" is a number, a `code span`, or a [kind:id] ref. Two numbers per group:

- anchors_per_100_words: how dense the citations are across the reply.
- first_sentence_anchored: share of replies whose first sentence already
  carries an anchor (a reply that opens on its evidence -- the spine).

Groups split by stance: invites_emergence (Epic 3 flag, from
thought_decision.stance_harness_slice), needs_self_model_check (Epic 1), and
the turn's source (hub / self-sense-eval / curiosity ...). Run before and after
deploy; the emergence group should open on the want, not on anchors, while
self-report turns may keep theirs.

This is an eval readout only. It is not wired into any model or gate. It does
not judge whether a cited fact is true (finalize's judge owns that).

Usage:
  python3 orion/thought/evals/warrant_vs_emergence_eval.py --since 2026-12-07
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import statistics
import subprocess
from typing import Any, Iterable

_ANCHOR_RES = (
    re.compile(r"\b\d[\d.,:%]*\b"),
    re.compile(r"`[^`\n]+`"),
    re.compile(r"\[[a-z_]+:[^\]\s]+\]"),
)
_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")

DEFAULT_PSQL = "docker exec orion-athena-sql-db psql -U postgres -d conjourney"

# One row per correlation_id: the latest stance decision for that turn, joined
# to the harness trace that holds the reply. Hub sessions are bare UUIDs.
_SQL = """
with d as (
  select distinct on (correlation_id) correlation_id::text cid, session_id,
         stance_harness_slice s
  from thought_decision
  where created_at >= %(since)s and stance_harness_slice->>'task_mode' = 'identity_dialogue'
  order by correlation_id, created_at desc
)
select json_build_object(
  'source', case when d.session_id ~ '^[0-9a-f-]{36}$' then 'hub' else split_part(d.session_id, ':', 1) end,
  'invites_emergence', coalesce((d.s->>'invites_emergence')::boolean, false),
  'needs_self_model_check', coalesce((d.s->>'needs_self_model_check')::boolean, false),
  'tool_rows', jsonb_array_length(coalesce(h.run_artifact->'source_fetches', '[]'::jsonb)),
  'text', coalesce(h.run_artifact->>'final_text', '')
)
from d join harness_turn_trace h on h.correlation_id::text = d.cid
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
        key = (
            f"source={row.get('source')} emergence={bool(row.get('invites_emergence'))} "
            f"self_check={bool(row.get('needs_self_model_check'))}"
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


def fetch_rows(since: str, psql: str) -> list[dict[str, Any]]:
    sql = _SQL.replace("%(since)s", "'" + since.replace("'", "") + "'")
    proc = subprocess.run(
        [*shlex.split(psql), "-At", "-c", sql], capture_output=True, text=True, check=True
    )
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--since", required=True, help="UTC date or timestamp, e.g. 2026-12-07")
    parser.add_argument("--psql", default=DEFAULT_PSQL, help="psql command prefix (read-only use)")
    args = parser.parse_args()
    print(json.dumps(summarize(fetch_rows(args.since, args.psql)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
