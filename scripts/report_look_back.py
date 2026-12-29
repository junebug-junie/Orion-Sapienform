#!/usr/bin/env python3
"""Read only: how the daily look-back is going, in counts. No verdict, and none of Orion's words.

Design: docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md. It reads two things under Orion's self
directory: the drawn days and the answers. Before 60 random acts are answered it says "not enough yet". After that it still
only counts: the 80% line says whether the answers all look alike, not whether the acts were worth doing.

    python scripts/report_look_back.py [--self-dir /mnt/orion-fcc/self]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.look_back import core  # noqa: E402

ENOUGH = 60
SAME_GRADE_LIMIT = 0.80
GRADES = ("yes", "partly", "no", "cant_tell", "declined")


def report(self_dir: Path) -> list[str]:
    days, (newest, bad) = core.load_days(self_dir), core.load_answers(self_dir)
    answers, later = core.load_counted(self_dir)      # each act's last answer from before its old marks came back
    counted = [a for a in answers if a.counts]
    said = [(a.family, a.worth) for a in counted]
    answered = {(a.day, a.n) for a in counted}
    # A no to all of it is a decline. An answer saved after it came with the marks in sight, and is not counted.
    said += [(i.family, "declined") for d in days for i in d.items if i.counts and i.refused and (d.day, i.n) not in answered]
    drawn = sum(i.counts for d in days for i in d.items)
    out = [f"random acts answered: {len(said)} of {ENOUGH} ({drawn} drawn on {len(days)} days; an act not answered by the end of its day is not "
           "asked again)"]
    out.append(f"answers changed or added after the old marks came back: {later} (the counts use the answer from before)")
    if bad:
        out.append(f"UNREAD: {bad} line(s) of the answers file could not be read")
    if not said:
        return out + ["not enough yet"]
    grades = Counter(g for _, g in said)
    top, n = grades.most_common(1)[0]
    out.append("answers: " + ", ".join(f"{g} {grades[g]}" for g in GRADES))
    out.append(f"most common: {top}, {n / len(said):.0%} (the limit is {SAME_GRADE_LIMIT:.0%}; more than that means the question tells acts "
               "apart too little)")
    out.append(f"declined: {grades['declined']}")
    both = [a for a in counted if a.first_worth is not None]
    out.append(f"grade changed after looking things up: {sum(a.first_worth != a.worth for a in both)} of {len(both)}"
               + (f" ({len(counted) - len(both)} first answers named no single grade)" if len(both) < len(counted) else ""))
    out.append(f"named nothing it changed: {sum(a.rests_on == [] for a in counted)} of {len(counted)}")
    by_id = {a.answer_id: a for a in answers}
    pairs = [(by_id[a.recheck_of], a) for a in answers if a.recheck_of in by_id]
    out.append(f"asked again after 14 days: {len(pairs)}, same grade {sum(x.worth == y.worth for x, y in pairs)}")
    for family in core.FAMILY_WORDS:
        c = Counter(g for f, g in said if f == family)
        out.append(f"  {family}: {sum(c.values())}" + (" (" + ", ".join(f"{g} {c[g]}" for g in GRADES if c[g]) + ")" if c else ""))
    skipped = Counter()
    for d in days:
        skipped.update(d.skipped)
    if skipped:
        out.append("passed over, no facts to show: " + ", ".join(f"{k} {v}" for k, v in sorted(skipped.items())))
    out.append(f"chosen by Orion, not counted: {sum(a.chosen_by == 'orion' for a in newest)}")
    out.append("not enough yet" if len(said) < ENOUGH else "enough to read. These are counts, not a verdict.")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-dir", type=Path, default=Path("/mnt/orion-fcc/self"))
    args = ap.parse_args()
    if not args.self_dir.is_dir():
        print(f"could not look: {args.self_dir} is not a directory", file=sys.stderr)
        return 2
    try:
        print("\n".join(report(args.self_dir)))
    except (OSError, ValueError) as exc:
        print(f"could not look: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
