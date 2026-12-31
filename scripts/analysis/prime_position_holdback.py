#!/usr/bin/env python3
"""Do the positions Orion has lived by change what Prime picks? (Wonders design, test 3.) Read-only.

    python3 scripts/analysis/prime_position_holdback.py --dsn "$POSTGRES_URI"   # with orion-durable-runs' own login
    python3 scripts/analysis/prime_position_holdback.py --progress              # for anyone, Orion too: both groups together
    python3 scripts/analysis/prime_position_holdback.py --check-login           # in a turn of Orion's: the database refuses them the groups

The positions are held back from 1 of Prime's thoughts in 5 (prime_position_arm). NO DIFFERENCE MEANS THE SECTION COMES OUT OF PRIME AGAIN.

FIXED BEFORE ANY DATA. There is no option to change these; changing one after the first row is a new comparison on new thoughts.
- Size: PER_GROUP thoughts with a stored choice in each group. The held-back group fills last, so that is about 750 choices in all, a
  month at the 24 a day of 2026-12.
- Stop: at the thought that fills the second group. Later thoughts are not read, so asking again gives the same answer.
- Time: MAX_DAYS after the first thought. Still too small then is no answer, and not "no difference": Juniper decides if the section stays.
- One question: did Prime pick a concern, or decline them all? Fisher's exact test, two-sided, at ALPHA. Only thoughts with two or more
  concerns on the table count: with one, a "none" is stored and a pick is not (orion/prime/choice.py), so it can not be compared.

It answers "does it change anything", never "is it better". WHAT IT CAN MISS: with these sizes and today's half of thoughts that decline,
a real gap of 10 points is found about half the time, 15 points 9 times in 10 (simulated 2026-12-30). A shown thought also leaves its mark
on later ones, held back or not: that can hide a difference, never make one. And it does not see Prime picking ANOTHER concern as often
as before. That was tried on 609 real choices with made-up groups, by comparing how often each concern was picked when it was on the
table: Prime picking a different one every time was found 1 time in 9, because most concerns are on the table only a few times. So it is
not here, and a section that only does that comes out too.

WHAT IT CAN NOT TELL APART: the words, and the prompt being longer by them. A section is both. The length is bounded (POSITIONS_CHARS, 1,500
characters, about 375 tokens; Prime's prompt was 14,769 tokens with a spread of 2,440 over 156 calls, 2026-12-30), and filler in the
held-back thoughts would be a treatment of its own. So "they change it" means the section does, not that Orion's words do.

WHO IS IN IT. Only thoughts that were given a group and had the section on offer. A thought with no position to show (none are Orion's yet,
none fit, or a read or the draw failed) has no group and is in neither. A thought asked for a second time is given nothing, whatever
its group was, and is lost with those whose answer came too late. ``drawn_and_lost`` counts the lost per group when the comparison is
over. A low ``lost_p`` means one group lost more than the other, and then the answer is not to be trusted.

METRIC GATE
- Provenance: prime_position_arm (orion-durable-runs, at the draw), personality_choice (Prime's own pick, stored by orion-mind), and
  prime_thought_attention.prime_reads (the thought really had the section on offer; an answer that came too late does not count).
- Independence: the group is a salted hash of the thought's id. Nothing Prime reads, the body or the market is in it.
- Theory: a randomized holdback. If the section does nothing, the groups differ by chance only, and Fisher's test (1935) is exact for that.
  It says nothing about a self.
- Live check, 2026-12-30: 344 choices in 14 days, about half of them "none", so the number can move both ways and is not stuck.
- Reversible: it steers nothing. Taking the section out is one pull request.

BESIDE THE PICTURE'S OWN COMPARISON (prime_picture_holdback.py), and the one of Orion's own words. Each draws its group alone, so each
group here has the same mix of theirs, and theirs of this one. The answer here is the effect averaged over that mix, and the other two
stay as readable as they were. If one of them ends in the middle of this one, it ends for both groups at once. The share of thoughts
that had the picture is printed for each group: far apart would mean a broken draw.

BLIND. The full report goes to Juniper, never to GitHub or into a turn before the comparison is over. --progress never reads the groups.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import prime_self_holdback as sibling  # noqa: E402
from orion.prime.evals.run_prime_report import ALPHA, fisher_exact_two_sided  # noqa: E402
from orion.schemas.prime_positions import POSITIONS_OFFERED  # noqa: E402

PER_GROUP = 150
MAX_DAYS = 90
HOLDBACK = 0.2  # app/prime_positions.py; a test holds them equal
GROUPS = ("shown", "held_back")
COMES_OUT = "no difference shown: the section comes out of Prime again"
NO_ANSWER = "too few thoughts in time: no answer, Juniper decides if the section stays"
# NULL: no choice that can be compared.
DECLINED = "CASE WHEN jsonb_array_length(c.alternatives) >= 2 OR NOT c.declined_all THEN c.declined_all END AS declined_all"

SQL = f"""
SELECT a.thought_id, a.drawn_at, a.arm, {DECLINED}, p.arm AS picture, t.thought_id IS NOT NULL AS on_offer
FROM prime_position_arm a
LEFT JOIN prime_thought_attention t ON t.thought_id = a.thought_id AND %(header)s = ANY(t.prime_reads)
LEFT JOIN personality_choice c ON c.choice_id = 'prime:' || a.thought_id AND c.lane = 'prime'
LEFT JOIN prime_picture_arm p ON p.thought_id = a.thought_id
ORDER BY a.drawn_at, a.thought_id
"""
PROGRESS_SQL = f"""
SELECT coalesce(json_agg(r), '[]') FROM (
  SELECT t.thought_id, t.thought_at, {DECLINED}
  FROM prime_thought_attention t LEFT JOIN personality_choice c ON c.choice_id = 'prime:' || t.thought_id AND c.lane = 'prime'
  WHERE '{POSITIONS_OFFERED}' = ANY(t.prime_reads)) r
"""


def in_window(rows: Sequence[Mapping[str, Any]], per_group: int) -> tuple[list[Mapping[str, Any]], bool]:
    """``rows``: oldest first. (the thoughts that count, are both groups full)."""
    out: list[Mapping[str, Any]] = []
    n = dict.fromkeys(GROUPS, 0)
    for r in rows:
        if r["drawn_at"] > rows[0]["drawn_at"] + timedelta(days=MAX_DAYS):
            break
        out.append(r)
        n[r["arm"]] += r["declined_all"] is not None
        if min(n.values()) >= per_group:
            return out, True
    return out, False


def readout(rows: Sequence[Mapping[str, Any]], *, now: datetime, per_group: int = PER_GROUP) -> dict[str, Any]:
    lost, rows = [r for r in rows if not r.get("on_offer", True)], [r for r in rows if r.get("on_offer", True)]
    used, full = in_window(rows, per_group)
    if not full:
        late = bool(rows) and now > rows[0]["drawn_at"] + timedelta(days=MAX_DAYS)
        # No number per group: read twice, it would give the group of the thought between.
        return {"status": "TOO_FEW_IN_TIME" if late else "KEEP_GOING", "choices": sum(r["declined_all"] is not None for r in used),
                "per_group": per_group, "verdict": NO_ANSWER if late else "no result before both groups are full"}
    got = sibling.summarize(used, per_group=per_group)

    def picture_share(group: str) -> Optional[float]:
        had = [r["picture"] == "shown" for r in used if r["arm"] == group and r["picture"]]
        return round(sum(had) / len(had), 2) if had else None

    gone = {g: sum(r["arm"] == g and r["drawn_at"] <= used[-1]["drawn_at"] for r in lost) for g in GROUPS}
    kept = {g: sum(r["arm"] == g for r in used) for g in GROUPS}
    return {
        "status": "READY", "per_group": per_group, "alpha": ALPHA,
        **{g: {k: got[g][k] for k in ("with_choice", "no_choice", "declined", "acted", "decline_rate")} for g in GROUPS},
        "decline_gap": got["decline_gap"], "decline_ci_95": got["decline_ci_95"], "decline_p": got["decline_p"],
        "no_choice_p": got["no_choice_p"],
        "had_the_picture": {g: picture_share(g) for g in GROUPS},
        "drawn_and_lost": gone, "lost_p": fisher_exact_two_sided(gone["shown"], kept["shown"], gone["held_back"], kept["held_back"]),
        "verdict": "the positions change how often Prime picks something" if got["decline_p"] < ALPHA else COMES_OUT,
    }


def progress(rows: Sequence[Mapping[str, Any]], *, now: Optional[datetime] = None) -> dict[str, Any]:
    return sibling.progress_summary(rows, per_group=PER_GROUP, holdback=HOLDBACK, now=now)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dsn", default="")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--check-login", action="store_true")
    args = parser.parse_args(argv)
    if args.check_login:
        return sibling.check_login("prime_position_arm")
    if args.progress:
        rows = json.loads(sibling.check_self_now_gate._read(PROGRESS_SQL) or "[]")
        print(json.dumps(progress(rows), indent=2))
        return 0
    dsn = (args.dsn or os.environ.get("POSTGRES_URI") or "").strip()
    if not dsn:
        print("Set --dsn or POSTGRES_URI: orion-durable-runs' own login.", file=sys.stderr)
        return 2
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        rows = conn.execute(SQL, {"header": POSITIONS_OFFERED}).fetchall()
    print(json.dumps(readout(rows, now=datetime.now(timezone.utc)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
