"""Read-only replay: which recent reverie questions would have cited the experience they grew from?

Rate finding on #3429 (Juniper, 2026-12-01: reverie questions should cite what they grew from). For every recent
``reverie_question`` row with a now read (``experience_shown``, reader_run_ref ``reverie_question:<id>``), this
replays what the read would have held (app/reverie.py ``seed_held_refs``), which rows of the last 24 h the server
would have matched by exact id (orion/temporal_self/now.py ``held_lookup`` / ``held_refs_of``, the same columns as
orion-durable-runs' NOW_HELD_SQL), and which of them code would have cited (``seed_grounded_cites`` against the
question's own stored refs). It writes nothing.

It also measures the LOSS (Orion's review of #4090): a held row that was not already shown takes a seat, so when
the read was full (NOW_MAX_ITEMS) the last shown rows drop out. Those are counted by source kind.

Approximation, said plainly: the server gives held rows at most NOW_MAX_HELD seats and NOW_MAX_PER_ORGAN per organ;
the replay applies both caps but not the competition with ordinary rows, so it is an upper bound on held seats, and
"dropped" assumes the displaced rows are the last of the stored order (build_now's order; per-organ caps can move it).

After deploy, ``--live-seed-cites`` counts what the running code actually wrote: experience_use rows of reverie whose
citing_ref carries "|seed:" (code-written), and plain ones (model-made), per reverie_question in the window.

    python services/orion-thought/evals/reverie_question_cite_replay.py [--days 7] [--show 20] [--live-seed-cites]

DSN: ``REVERIE_CITE_REPLAY_DSN`` (default the host-published athena Postgres, localhost:55432).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[2]))
sys.path.insert(0, str(_HERE.parent))

ROWS_SQL = """
SELECT q.question_id, q.created_at, q.seed_kind, q.seed_refs, q.refs, q.cites, q.question, q.refused_reason,
       s.shown_at, s.event_ids,
       (SELECT array_agg(e.source_kind ORDER BY i.n) FROM unnest(s.event_ids) WITH ORDINALITY i(eid, n)
          LEFT JOIN temporal_self_event e ON e.event_id = i.eid) AS shown_kinds
FROM reverie_question q
JOIN experience_shown s ON s.reader_organ = 'reverie' AND s.reader_run_ref = 'reverie_question:' || q.question_id
WHERE q.created_at > now() - make_interval(days => :days)
ORDER BY q.created_at DESC
"""

HELD_SQL = """
SELECT e.event_id, e.source_kind, e.occurred_at, e.source_ref, e.correlation_id, e.subject_ref, e.related_refs
FROM temporal_self_event e
WHERE e.ingested_at > :lo AND e.ingested_at <= :as_of AND e.source_kind <> ALL(:own)
  AND (e.event_id = ANY(:keys) OR e.source_ref = ANY(:keys) OR e.correlation_id = ANY(:keys)
       OR e.subject_ref = ANY(:keys) OR e.related_refs && CAST(:keys AS text[]))
ORDER BY e.occurred_at DESC, e.event_id
LIMIT 50
"""


@dataclass
class Replayed:
    question_id: str
    seed_kind: str
    asked: bool  # an accepted question (refs stored, no refusal): only these get seed-grounded cites
    stored_cites: list[str]
    would_cite: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)  # held seats the server would have given
    dropped_kinds: list[str] = field(default_factory=list)  # shown rows a new held seat would push out


def held_seats(matches: Sequence[Mapping[str, Any]], lookup: Mapping[str, Any], organ_of: Mapping[str, str],
               *, max_held: int, max_per_organ: int) -> list[Mapping[str, Any]]:
    """The rows that would win held seats: direct matches before arc-subject ones, newest first, the caps applied."""
    from orion.temporal_self.now import held_tier

    ranked = sorted((m for m in matches if held_tier(m, lookup) is not None),
                    key=lambda m: (held_tier(m, lookup), -m["occurred_at"].timestamp(), str(m["event_id"])))
    seats: list[Mapping[str, Any]] = []
    per_organ: Counter[str] = Counter()
    for m in ranked:
        organ = organ_of.get(str(m["source_kind"]), "?")
        if len(seats) >= max_held:
            break
        if per_organ[organ] >= max_per_organ:
            continue
        per_organ[organ] += 1
        seats.append(m)
    return seats


def replay_row(row: Mapping[str, Any], matches: Sequence[Mapping[str, Any]], organ_of: Mapping[str, str], *,
               max_held: int = 3, max_per_organ: int = 2, max_items: int = 12) -> Replayed:
    """One stored question, re-cited by today's code over the rows the held read would have matched. Pure."""
    from app.reverie import merge_cites, seed_grounded_cites, seed_held_refs
    from orion.temporal_self.now import held_lookup, held_refs_of

    held_map = seed_held_refs(list(row.get("seed_refs") or []))
    lookup = held_lookup(list(held_map))
    refs = list(row.get("refs") or [])
    out = Replayed(question_id=str(row["question_id"]), seed_kind=str(row["seed_kind"]),
                   asked=bool(row.get("question")) and bool(refs) and not row.get("refused_reason"),
                   stored_cites=list(row.get("cites") or []))
    seats = held_seats(matches, lookup, organ_of, max_held=max_held, max_per_organ=max_per_organ)
    now_seed_refs = {}
    for m in seats:
        srefs = tuple(dict.fromkeys(held_map[h] for h in held_refs_of(m, lookup) if h in held_map))
        if srefs:
            now_seed_refs[str(m["event_id"])] = srefs
    out.matched = list(now_seed_refs)
    shown = list(row.get("event_ids") or [])
    new_seats = sum(1 for m in seats if str(m["event_id"]) not in set(shown))
    overflow = max(0, len(shown) + new_seats - max_items)
    kinds = list(row.get("shown_kinds") or [None] * len(shown))
    out.dropped_kinds = [str(k or "?") for k in kinds[len(shown) - overflow:]] if overflow else []
    if out.asked:
        grounded = seed_grounded_cites(refs, now_seed_refs, list(now_seed_refs))
        out.would_cite = merge_cites(grounded, out.stored_cites)
    else:
        out.would_cite = list(out.stored_cites)
    return out


def summarize(results: Sequence[Replayed]) -> dict[str, Any]:
    by_kind: dict[str, dict[str, int]] = {}
    for r in results:
        k = by_kind.setdefault(r.seed_kind, {"reads": 0, "asked": 0, "cited_before": 0, "cited_after": 0})
        k["reads"] += 1
        k["asked"] += int(r.asked)
        k["cited_before"] += int(bool(r.stored_cites))
        k["cited_after"] += int(bool(r.would_cite))
    dropped: Counter[str] = Counter(k for r in results for k in r.dropped_kinds)
    return {"reads": len(results), "cited_before": sum(bool(r.stored_cites) for r in results),
            "cited_after": sum(bool(r.would_cite) for r in results), "by_kind": by_kind,
            "reads_losing_rows": sum(bool(r.dropped_kinds) for r in results), "dropped": dict(dropped.most_common())}


# Post-deploy (#4117), counts per seed kind with n, on questions asked AFTER --since (new question texts, not
# yesterday's questions re-scored). A question's cites come from experience_use: "|seed:" = code-written, plain =
# the model's own. Effect side: how the questions themselves look before vs after (accepted, refusal mix, refs named).
LIVE_SQL = """
SELECT q.question_id, q.seed_kind, q.created_at, q.question IS NOT NULL AND q.refused_reason IS NULL
         AND q.none_reason IS NULL AS accepted,
       q.refused_reason, q.none_reason IS NOT NULL AS none_given, cardinality(q.refs) AS refs_named,
       cardinality(q.seed_refs) AS seed_refs,
       (SELECT count(*) FROM experience_use u WHERE u.citing_organ = 'reverie'
         AND u.citing_ref LIKE 'reverie_question:' || q.question_id || :mark || '%') AS seed_cites,
       (SELECT count(*) FROM experience_use u WHERE u.citing_organ = 'reverie'
         AND u.citing_ref = 'reverie_question:' || q.question_id) AS model_cites,
       left(coalesce(q.question, q.none_reason, ''), 120) AS text
FROM reverie_question q WHERE q.created_at >= :lo AND q.created_at < :hi
ORDER BY q.created_at
"""


def live_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Per seed kind: n questions, accepted, accepted with a seed cite, accepted with a model cite, refusals by
    reason, none_reasons, and how many named every seed ref. Counts only, never a percentage. Pure."""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        k = out.setdefault(str(r["seed_kind"]), Counter())
        k["n"] += 1
        k["accepted"] += int(bool(r["accepted"]))
        k["accepted_with_seed_cite"] += int(bool(r["accepted"]) and int(r["seed_cites"] or 0) > 0)
        k["accepted_with_model_cite"] += int(bool(r["accepted"]) and int(r["model_cites"] or 0) > 0)
        k["none_reason"] += int(bool(r["none_given"]))
        k["named_every_seed_ref"] += int(bool(r["accepted"]) and int(r["refs_named"] or 0) >= int(r["seed_refs"] or 1))
        if r.get("refused_reason"):
            k[f"refused:{r['refused_reason']}"] += 1
    return {k: dict(v) for k, v in out.items()}



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--show", type=int, default=20)
    ap.add_argument("--live-seed-cites", action="store_true", help="count what deployed code wrote (post-deploy)")
    ap.add_argument("--since", help="deploy time (ISO, UTC): --live-seed-cites compares questions asked before vs after")
    args = ap.parse_args()

    from sqlalchemy import create_engine, text

    from orion.integration.organs import load_organs
    from orion.schemas.temporal_self import NOW_MAX_PER_ORGAN
    from orion.schemas.temporal_self import NOW_MAX_ITEMS
    from orion.temporal_self.now import NOW_MAX_HELD, held_lookup

    from app.reverie import seed_held_refs

    registry = load_organs()
    own = sorted(registry.kinds_of("reverie"))
    dsn = os.getenv("REVERIE_CITE_REPLAY_DSN", "postgresql://postgres:postgres@localhost:55432/conjourney")
    eng = create_engine(dsn)
    results: list[Replayed] = []
    if args.live_seed_cites:
        from datetime import datetime, timezone

        from orion.schemas.temporal_self import SEED_CITE_MARK

        now = datetime.now(timezone.utc)
        since = datetime.fromisoformat(args.since.replace("Z", "+00:00")) if args.since else now - timedelta(days=args.days)
        with eng.connect() as c:
            c.execute(text("SET TRANSACTION READ ONLY"))
            q = lambda lo, hi: [dict(r._mapping) for r in c.execute(text(LIVE_SQL), {  # noqa: E731
                "lo": lo, "hi": hi, "mark": SEED_CITE_MARK})]
            after = q(since, now)
            before = q(since - (now - since), since) if args.since else []
        for label, rows in (("before", before), ("after", after)):
            if not rows and label == "before":
                continue
            print(f"{label} ({len(rows)} questions):")
            for kind, k in sorted(live_summary(rows).items()):
                print(f"  {kind}: " + " ".join(f"{name}={v}" for name, v in sorted(k.items())))
        # The negative case, readable: every accepted question after --since with no code-written cite.
        misses = [r for r in after if r["accepted"] and not int(r["seed_cites"] or 0)]
        print(f"accepted with no seed cite: {len(misses)} (grep orion-thought logs for 'reverie_now' with this "
              f"question's run ref: about_seed=0 = the server matched nothing; held=off = the switch was off)")
        for r in misses[: args.show]:
            print(f"  - {r['question_id']} ({r['seed_kind']}): {r['text']}")
        return 0
    with eng.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        rows = [dict(r._mapping) for r in c.execute(text(ROWS_SQL), {"days": args.days})]
        for row in rows:
            keys = sorted(held_lookup(list(seed_held_refs(list(row.get("seed_refs") or [])))))
            matches = [dict(m._mapping) for m in c.execute(text(HELD_SQL), {
                "lo": row["shown_at"] - timedelta(hours=24), "as_of": row["shown_at"], "own": own, "keys": keys,
            })] if keys else []
            results.append(replay_row(row, matches, registry.organ_of, max_held=NOW_MAX_HELD,
                                      max_per_organ=NOW_MAX_PER_ORGAN, max_items=NOW_MAX_ITEMS))
    s = summarize(results)
    print(f"reverie reads={s['reads']} cited_before={s['cited_before']} cited_after={s['cited_after']}")
    for kind, k in sorted(s["by_kind"].items()):
        print(f"  {kind}: reads={k['reads']} asked={k['asked']} cited_before={k['cited_before']} "
              f"cited_after={k['cited_after']}")
    print(f"  loss: reads losing shown rows={s['reads_losing_rows']} dropped by kind={s['dropped']}")
    shown = 0
    for r in results:
        new = [c for c in r.would_cite if c not in r.stored_cites]
        if new and shown < args.show:
            shown += 1
            print(f"  + {r.question_id} ({r.seed_kind}) would cite {', '.join(new)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
