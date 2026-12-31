"""Has a mark told us anything? The figures the 8-week decision needs (living memory, build 1). Read-only.

    PGURL=<orion_readonly dsn> python -m orion.living_memory.report [--days 56] [--hand-read <dir of the hand read>]

Marks change nothing in the prompt until Juniper says so. This prints, from the stored rows only: how good the reader is (the
decoys), how many old memories were used, whether the order with marks would have put the used memories higher than today's
order did, and whether two memories used together early are used together again later. The rules it is judged by are in
docs/superpowers/specs/2026-12-24-living-memory-design.md. No memory's words are printed.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Collection, Iterable, Optional, Sequence

from orion.living_memory import steering
from orion.living_memory.evals.run_memory_use_trial import interval
from orion.living_memory.reading import PROMPT_VERSION
from orion.schemas.said import words_are_junipers_sql

OLD_DAYS = 7.0        # what the design counted: 535 of 709 offers in 28 days were of memories older than this
OLDER_DAYS = 30.0     # printed beside it
MIN_OLD_MARKS = 100   # of OLD_DAYS. Under this after 8 weeks, paths do not steer (design, "what build 1 can show")
LOOKBACK_DAYS = 28.0   # LIVING_MEMORY_LOOKBACK_DAYS: a reply older than this is not read any more
MOST_MARKED = 10       # a memory named again and again is loved, or is one the reader keeps misnaming: look at it
MIN_COMPARED = 100     # recalls with both orders. Under this, or with more than MAX_LEFT_OUT of them left out, the order decides nothing
MAX_LEFT_OUT = 0.2
MARKS_REFRESH = timedelta(minutes=15)  # recall's copy of the marks can be a little old, so a void reaches its order late
TRAIN_SHARE = 5 / 8   # the first 5 of 8 weeks make the paths, the last 3 test them

ROWS_SQL = """
SELECT u.output_ref, u.output_at, u.status, u.offered, u.decoys, u.decoys_claimed, u.list_degraded,
       coalesce((SELECT jsonb_agg(m.memory_ref) FROM memory_mark m WHERE m.reading_id = u.reading_id
         AND coalesce((SELECT v.action FROM memory_mark_void v WHERE v.output_ref = m.output_ref AND v.memory_ref = m.memory_ref ORDER BY v.at DESC, v.event_id DESC LIMIT 1), '') <> 'void'), '[]'::jsonb) AS used,
       (SELECT count(*) FROM memory_mark m WHERE m.reading_id = u.reading_id) AS named,
       (SELECT jsonb_agg(r.lived_trace->'why' || jsonb_build_object('at', r.created_at)) FROM recall_telemetry r
         WHERE r.corr_id = u.correlation_id AND r.lived_trace ? 'why') AS whys
FROM memory_use_reading u WHERE u.output_at > %(since)s AND u.prompt_version = %(version)s ORDER BY u.output_at
"""
# Every reply that should have a reading: the same turns TURNS_SQL picks, without their words.
TURNS_OFFERED_SQL = f"""
SELECT DISTINCT ON (c.correlation_id) 'chat_history_log:' || c.id AS output_ref, c.created_at AT TIME ZONE 'UTC' AS replied_at
FROM chat_history_log c
WHERE c.source = 'hub_orion' AND length(coalesce(c.response, '')) > 0 AND length(coalesce(c.prompt, '')) > 0 AND {words_are_junipers_sql("c")}
  AND c.created_at > (%(since)s::timestamptz AT TIME ZONE 'UTC') AND c.created_at <= (%(until)s::timestamptz AT TIME ZONE 'UTC')
  AND EXISTS (SELECT 1 FROM recall_telemetry r WHERE r.corr_id = c.correlation_id
              AND jsonb_array_length(coalesce(r.lived_trace->'injected_ids', '[]'::jsonb)) > 0)
ORDER BY c.correlation_id, c.created_at DESC
"""
# Marks Orion voided, and while each counted: an order recall stored in that time may have been lifted by it.
VOIDED_SQL = """
SELECT m.memory_ref AS ref, min(u.stored_at) AS counted_from, max(v.at) AS counted_until, bool_or(v.at < now_read.read_at) AS said_before_newest_reading,
       bool_and(EXISTS (SELECT 1 FROM orion_turn_step s WHERE s.correlation_id = v.turn_corr)) AS known_turn
FROM memory_mark m JOIN memory_use_reading u ON u.reading_id = m.reading_id
JOIN LATERAL (SELECT x.action, x.at, x.turn_corr FROM memory_mark_void x WHERE x.output_ref = m.output_ref AND x.memory_ref = m.memory_ref
              ORDER BY x.at DESC, x.event_id DESC LIMIT 1) v ON v.action = 'void'
LEFT JOIN LATERAL (SELECT n.read_at FROM memory_use_reading n WHERE n.output_ref = m.output_ref AND n.status = 'read' ORDER BY n.read_at DESC LIMIT 1) now_read ON true
GROUP BY m.output_ref, m.memory_ref
"""
# Turns in which Orion opened the list of marks or voided one. It says that they looked, not which marks they weighed.
LOOKED_SQL = """
SELECT count(DISTINCT correlation_id) AS n FROM orion_turn_step
WHERE recorded_at > %(since)s AND step->'raw'->>'type' = 'assistant' AND step::text ~ 'orion[.]dig (marks|unmark)'
"""
AGES_SQL = """
SELECT 'episode_memory:' || memory_id AS ref, coalesce(occurred_at, created_at) AS at FROM episode_memory
UNION ALL SELECT 'stance:' || crystallization_id, created_at FROM memory_crystallizations
UNION ALL SELECT 'person_fact:' || fact_id, created_at FROM person_fact
"""


def order_change(rows: Iterable[dict[str, Any]], voided: Collection[dict[str, Any]] = ()) -> dict[str, Any]:
    """For each used memory in a recall that has both orders: its place today and its place with marks (1 is first).
    ``lost_with_marks``: marks would have pushed it out of the lines Orion is given. That is the harm to look for, and it is
    counted as lower too. Blind on one side: a memory only the marked order would have given was never offered, so whether it
    would have been used is not in here.
    A recall made while a since-voided mark counted, and lifting that memory, is left out and counted. A second mark may have
    lifted it too; the stored row does not say which, so it is left out all the same."""
    def lifted_by_false(why: dict[str, Any]) -> bool:
        at = datetime.fromisoformat(why["at"]) if why.get("at") else None
        up_now = {x["id"] for x in why.get("rows") or [] if x.get("near", 0) > x.get("age", 0)}
        return any(v["ref"] in up_now and (at is None or v["counted_from"] <= at <= v["counted_until"] + MARKS_REFRESH) for v in voided)

    compared = up = down = same = lost = no_order = moved_by_false = 0
    today_sum = marks_sum = 0
    for r in rows:
        both = [w for w in r["whys"] or [] if w.get("today") and w.get("with_marks") is not None]
        fair = [w for w in both if not lifted_by_false(w)]
        compared, moved_by_false = compared + len(fair), moved_by_false + len(both) - len(fair)
        no_order += len(set(r["used"]) - {ref for w in both for ref in w["today"]})
        for why in fair:
            today, with_marks = why["today"], why["with_marks"]
            lost += len((set(r["used"]) & set(today)) - set(with_marks))
            for ref in set(r["used"]) & set(today) & set(with_marks):
                a, b = today.index(ref) + 1, with_marks.index(ref) + 1
                today_sum, marks_sum = today_sum + a, marks_sum + b
                up, down, same = up + (b < a), down + (b > a), same + (b == a)
    n = up + down + same
    share = moved_by_false / (compared + moved_by_false) if compared + moved_by_false else 0.0
    return {"can_decide": compared >= MIN_COMPARED and share <= MAX_LEFT_OUT, "left_out_share": round(share, 3),
            "used_and_ranked": n + lost, "higher_with_marks": up, "lower_with_marks": down + lost, "same": same, "lost_with_marks": lost,
            "used_without_both_orders": no_order, "recalls_compared": compared, "recalls_left_out_voided_mark": moved_by_false,
            "mean_place_today": round(today_sum / n, 2) if n else None, "mean_place_with_marks": round(marks_sum / n, 2) if n else None}


def path_test(rows: Sequence[dict[str, Any]], since: datetime, now: datetime) -> dict[str, Any]:
    """Pairs OFFERED together in the last weeks: how often were both used, with and without an earlier path?"""
    cut = since + (now - since) * TRAIN_SHARE
    known = {p for r in rows if r["output_at"] <= cut for p in combinations(sorted(r["used"]), 2)}
    seen: Counter[bool] = Counter()
    both: Counter[bool] = Counter()
    for r in rows:
        if r["output_at"] > cut:
            for p in combinations(sorted(r["offered"]), 2):
                seen[p in known] += 1
                both[p in known] += set(p) <= set(r["used"])
    return {"paths_made": len(known), "pairs_with_a_path": seen[True], "used_together_again": both[True],
            "pairs_without": seen[False], "used_together_anyway": both[False]}


def never_read(turns: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]], now: datetime) -> dict[str, int]:
    """Replies with no reading of any status: "nobody looked", which is not "used nothing"."""
    have = {r["output_ref"] for r in rows}
    left = [t for t in turns if t["output_ref"] not in have]
    late = sum(now - t["replied_at"] > timedelta(days=LOOKBACK_DAYS) for t in left)
    return {"replies_offered_a_memory": len(turns), "never_read": len(left), "never_read_and_now_too_old": late}


def report(rows: Sequence[dict[str, Any]], ages: dict[str, datetime], *, since: datetime, now: datetime,
           turns: Sequence[dict[str, Any]] = (), hand: Optional[dict[str, Any]] = None, voided: Collection[dict[str, Any]] = (),
           looked: Optional[int] = None) -> dict[str, Any]:
    read = [r for r in rows if r["status"] == "read" and r["offered"]]
    unreadable = sum(r["status"] == "unreadable" for r in rows)

    def old(r: dict[str, Any], ref: str, days: float = OLD_DAYS) -> bool:
        at: Optional[datetime] = ages.get(ref)
        return at is not None and r["output_at"] - at > timedelta(days=days)

    offered, used = [(r, x) for r in read for x in r["offered"]], [(r, x) for r in read for x in r["used"]]
    decoys, claimed = sum(len(r["decoys"]) for r in read), sum(len(r["decoys_claimed"]) for r in read)
    kinds = {k: {"offered": sum(x.startswith(k + ":") for _, x in offered), "used": sum(x.startswith(k + ":") for _, x in used)}
             for k in ("episode_memory", "stance", "person_fact")}
    old_used = sum(old(r, x) for r, x in used)
    return {
        "since": since.isoformat(), "reader": PROMPT_VERSION, **never_read(turns, rows, now), "replies_read": len(read), "unreadable": unreadable,
        "not_asked_memories_gone": len(rows) - len(read) - unreadable,
        "replies_that_used_one": sum(bool(r["used"]) for r in read), "offered": len(offered), "used": len(used),
        "voided": sum(r["named"] - len(r["used"]) for r in read),  # Orion said these marks are false (dig unmark); in no figure here
        "voided_before_the_newest_reading": sum(bool(v["said_before_newest_reading"]) for v in voided),  # Orion judged an older reader: look again
        "voided_with_no_such_turn": sum(not v["known_turn"] for v in voided),  # nothing on the bus proves who sent a void: look at these
        "steering_lacks": steering.missing(),
        "turns_orion_looked_at_marks": looked,  # not how many marks they weighed: that is not recorded
        "decoys": decoys, "decoys_claimed": claimed,
        "decoy_rate": round(claimed / decoys, 3) if decoys else None,  # a floor. The hand read's rates are the ones that decide
        "hand_read": {k: hand[k] for k in ("replies_read_by_hand", "missed_rate", "wrong_rate", "decoy_rate_same_replies", "verdict")}
                     if hand else "not given: no go, so nothing may steer",
        "gap_95": interval(read), "by_kind": kinds,
        "old_offered": sum(old(r, x) for r, x in offered), "old_used": old_used, "enough_old_marks": old_used >= MIN_OLD_MARKS,
        "most_marked": Counter(x for _, x in used).most_common(MOST_MARKED),
        "older_than_30d_used": sum(old(r, x, OLDER_DAYS) for r, x in used),
        "order": order_change(read, voided), "paths": path_test(read, since, now),
        "cannot_be_marked": "every part but chat: build 1 reads only chat replies, so nothing here says the others used nothing",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=float, default=56.0)
    ap.add_argument("--hand-read", help="the folder hand_read wrote; its result.json is printed beside the decoys")
    args = ap.parse_args(argv)
    hand = json.loads((Path(args.hand_read) / "result.json").read_text()) if args.hand_read else None
    import psycopg
    from psycopg.rows import dict_row

    now = datetime.now(timezone.utc)
    since = now - timedelta(days=args.days)
    with psycopg.connect(os.environ["PGURL"], row_factory=dict_row, options="-c default_transaction_read_only=on") as conn:
        rows = conn.execute(ROWS_SQL, {"since": since, "version": PROMPT_VERSION}).fetchall()
        voided = conn.execute(VOIDED_SQL).fetchall()
        looked = conn.execute(LOOKED_SQL, {"since": since}).fetchone()["n"]
        turns = conn.execute(TURNS_OFFERED_SQL, {"since": since, "until": now - timedelta(minutes=10)}).fetchall()
        ages = {r["ref"]: r["at"] for r in conn.execute(AGES_SQL).fetchall() if r["at"]}
    print(json.dumps(report(rows, ages, since=since, now=now, turns=turns, hand=hand, voided=voided, looked=looked), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
