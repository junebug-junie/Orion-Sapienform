#!/usr/bin/env python3
"""Does the standing picture change what Prime chooses? (Understanding Step 1b.) Read-only.

    python3 scripts/analysis/prime_picture_holdback.py --dsn "$POSTGRES_URI" [--per-group 100]

The picture is held back from a share of Prime's thoughts at random (prime_picture_arm). A thought counts when Prime made a
choice, the picture named at least one of the concerns to choose from, and it left at least one out. The question is then: did
Prime pick a concern the picture is about, more or less often than without it? Fisher's exact test, two-sided.
Beside it: how often Prime declined every option. Only thoughts whose stored list of what Prime read has the picture's section are
counted: that list has it for both groups, and not when the answer came too late to be used.

It says no result before BOTH groups have --per-group thoughts. Looking earlier and stopping at a good moment would make the
test mean nothing. If the picks do not differ, the picture does nothing for Prime, and the design removes the link.

BLIND. Orion must not see which thought was in which group, and the read login they use cannot. Run this with
orion-durable-runs' own login, and do not hand its output to a turn before the comparison is over.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from orion.physiology.weights import OPTION_FAMILY_SEP  # noqa: E402
from orion.prime.evals.run_prime_report import ALPHA, fisher_exact_two_sided  # noqa: E402
from orion.understanding.picture import PICTURE_HEADER  # noqa: E402

PER_GROUP = 100
GROUPS = ("shown", "held_back")
SQL = """
SELECT a.thought_id, a.arm, a.concern_ids AS named, c.declined_all, c.chosen->>'key' AS picked,
       ARRAY(SELECT x->>'key' FROM jsonb_array_elements(c.alternatives) x) AS others
FROM prime_picture_arm a
JOIN personality_choice c ON c.choice_id = 'prime:' || a.thought_id AND c.lane = 'prime'
JOIN prime_thought_attention t ON t.thought_id = a.thought_id AND %(header)s = ANY(t.prime_reads)
"""


def concern_of(key: Optional[str]) -> Optional[str]:
    """The concern in an option's key: ``<family>::<concern id>``, or the id alone (orion/prime/choice.py option_key)."""
    return key.rsplit(OPTION_FAMILY_SEP, 1)[-1] if key else None


def readout(rows: Iterable[Mapping[str, Any]], per_group: int = PER_GROUP) -> dict[str, Any]:
    count = {g: {"choices": 0, "could_tell": 0, "picked_named": 0, "declined": 0} for g in GROUPS}
    for r in rows:
        c = count[r["arm"]]
        c["choices"] += 1
        c["declined"] += bool(r["declined_all"])
        picked, named = concern_of(r["picked"]), set(r["named"] or [])
        options = {concern_of(k) for k in [*(r["others"] or []), r["picked"]] if k}
        if r["declined_all"] or not picked or not options & named or not options - named:
            continue
        c["could_tell"] += 1
        c["picked_named"] += picked in named
    ready = all(count[g]["could_tell"] >= per_group for g in GROUPS)
    if not ready:
        return {"ready": False, "per_group": per_group, "could_tell": {g: count[g]["could_tell"] for g in GROUPS}}
    a, b = count["shown"], count["held_back"]

    def compare(key: str, whole: str) -> dict[str, Any]:
        p = fisher_exact_two_sided(a[key], a[whole] - a[key], b[key], b[whole] - b[key])
        return {"shown": a[key] / a[whole], "held_back": b[key] / b[whole], "p": p, "differs": p < ALPHA}

    return {"ready": True, "per_group": per_group, "could_tell": {g: count[g]["could_tell"] for g in GROUPS},
            "picked_a_concern_the_picture_names": compare("picked_named", "could_tell"), "declined_every_option": compare("declined", "choices")}


def text(got: Mapping[str, Any]) -> str:
    n = got["could_tell"]
    head = f"thoughts that can tell: {n['shown']} with the picture, {n['held_back']} without"
    if not got["ready"]:
        return f"{head}. Too early: {got['per_group']} in each group are needed, and no share is shown before that."
    lines = [head]
    for key, words in (("picked_a_concern_the_picture_names", "picked a concern the picture names"),
                       ("declined_every_option", "declined every option")):
        g = got[key]
        lines.append(f"{words}: {g['shown']:.0%} with, {g['held_back']:.0%} without, p={g['p']:.3f} "
                     f"({'differs' if g['differs'] else 'no difference shown'})")
    main = got["picked_a_concern_the_picture_names"]
    lines.append("The picture changes what Prime picks." if main["differs"] else
                 "The picture is not shown to change what Prime picks: by the design, the link goes.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--per-group", type=int, default=PER_GROUP)
    args = ap.parse_args(argv)
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(args.dsn, row_factory=dict_row, options="-c default_transaction_read_only=on") as conn:
        print(text(readout(conn.execute(SQL, {"header": PICTURE_HEADER}).fetchall(), args.per_group)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
