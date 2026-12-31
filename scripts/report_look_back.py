#!/usr/bin/env python3
"""Read only: how the daily look-back is going, in counts. No verdict, and none of Orion's words.

Design: docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md. It reads two things under Orion's self
directory: the drawn days and the answers. The two rules below were fixed before the first answer (Orion's first review of PR #6062):

* 60 random acts with a grade are needed before anything is read. An act Orion declined, or one lost to a failed or late turn, has no
  grade: each is counted apart, by family, and never toward the 60 or the 80%. CAN'T TELL is a grade. If 80% or more of the 60 have one same grade, the question tells acts apart too little: it stops
  by itself (services/orion-durable-runs/app/look_back_poll.py).
* Every count but the pairs below starts with page version 2. The answers of 2026-12-29 and 2026-12-30 were given on pages that left out what a concern's run had done
  (orion/look_back/core.py COUNTED_FROM_PAGE). They are shown on a line of their own.
* A family with 10 or more graded acts, 80% or more of them with one same grade, may not be used by any chooser, whatever the total says.
* Asked again after 14 days: at least 10 pairs are needed in which the second turn did not show the first answer. A pair in which it did is
  set aside and listed; one where that is not known is counted apart, not as steady. If more than 30% of them have a different grade, the answers are too unsteady
  for anything to choose by them. That is never called an error: an act can come to look different.

    python scripts/report_look_back.py [--self-dir /mnt/orion-fcc/self]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.look_back import core, gather  # noqa: E402

ENOUGH, SAME_GRADE_LIMIT = core.ENOUGH, core.SAME_GRADE_LIMIT
ENOUGH_IN_A_FAMILY = 10
ENOUGH_PAIRS = 10
CHANGED_LIMIT = 0.30
GRADES = ("yes", "partly", "no", "cant_tell")


def _counts(grades: Iterable[str]) -> str:
    c = Counter(grades)
    return ", ".join(f"{g} {c[g]}" for g in GRADES if c[g]) or "none"


def marks_report(graded: list[core.LookedBackV1]) -> list[str]:
    """The grades split by whether a mark of code came up, unless that is not known for half of the answers or more: then no split."""
    unknown = sum(a.touched_marks == "cannot_tell" for a in graded)
    if 2 * unknown >= len(graded):
        return [f"cannot tell whether looking moved the answers: for {unknown} of {len(graded)} it is not known whether a mark of code came up"]
    return [f"  a mark of code came up, {words}: {_counts(a.worth for a in graded if a.touched_marks == k)}" for k, words in core.TOUCHED_WORDS.items()]


def pair_report(answers: list[core.LookedBackV1]) -> list[str]:
    by_id = {a.answer_id: a for a in answers}
    asked = [(by_id[a.recheck_of], a) for a in answers if a.recheck_of in by_id]
    both = [(x, y) for x, y in asked if "declined" not in (x.worth, y.worth)]
    pairs = [(x, y) for x, y in both if y.read_earlier == "no"]
    led = [(x, y) for x, y in both if y.read_earlier == "yes"]
    unknown = [p for p in both if p not in pairs and p not in led]
    changed = sum(x.worth != y.worth for x, y in pairs)
    if len(pairs) < ENOUGH_PAIRS:
        read = "not enough pairs yet"
    elif changed / len(pairs) > CHANGED_LIMIT:
        read = f"more than {CHANGED_LIMIT:.0%} changed: too unsteady for anything to choose by. Not an error: a change can be real"
    else:
        read = f"{CHANGED_LIMIT:.0%} or fewer changed: steady enough"
    out = [f"asked again after 14 days: {len(pairs)} pairs of {ENOUGH_PAIRS}, different grade {changed}"
           + (f", {len(asked) - len(both)} more declined the second time" if len(asked) > len(both) else "") + f". {read}"]
    if led:
        out.append(f"set aside, the first answer was read before the second one was saved: {len(led)}")
    if unknown:
        out.append(f"counted apart, not known whether the first answer was read: {len(unknown)}, different grade {sum(x.worth != y.worth for x, y in unknown)}")
    why = {id(y): words for group, words in ((led, ", set aside"), (unknown, ", counted apart")) for _x, y in group}
    return out + [f"  {y.act_id}: {x.worth} on {x.day}, {y.worth} on {y.day}{why.get(id(y), '')}" for x, y in asked]


def ends_report(graded: list[core.LookedBackV1], days: list[core.LookBackDayV1]) -> list[str]:
    """The answers on something Prime took on, by how its page says the work ended. A merge and a run that broke off are records, not marks, but
    they can still decide the answer. If the grades follow them line by line, the question only repeats the page."""
    texts = {(d.day, i.n): " ".join(r.text for r in i.sheet.after) for d in days for i in d.items if i.family == "concern"}
    on: dict[str, list[str]] = {"a merged pull request": [], "a run that ended before it finished": [], "neither": []}
    for a in graded:
        if (text := texts.get((a.day, a.n))) is not None:
            on["a merged pull request" if gather.MERGED in text else "a run that ended before it finished" if gather.BROKE_OFF in text else "neither"].append(a.worth)
    return [f"  taken on, and the page shows {k}: {_counts(g)}" for k, g in on.items()]


def fates(days: list[core.LookBackDayV1], graded: set[tuple[str, int]], declined: set[tuple[str, int]], now: datetime,
          turned_back: dict[tuple[str, int], list[str]]) -> dict[str, Counter]:
    """family -> what became of its drawn acts. "lost": its day is over with no answer from before the marks came back, because a turn
    failed or came late; "lost_too_long", "lost_turned_back" and "lost_no_save": dig had turned a save back for its length, or only for something
    else, or no refused save is on record. "open": its day is not over yet."""
    out: dict[str, Counter] = {f: Counter() for f in core.FAMILY_WORDS}
    for d in days:
        for i in d.items:
            if i.counts:
                key = (d.day, i.n)
                over = i.marks_back is not None or datetime.fromisoformat(d.cover_until) <= now
                out[i.family]["drawn"] += 1
                fate = "graded" if key in graded else "declined" if key in declined else "lost" if over else "open"
                out[i.family][fate] += 1
                if fate == "lost":
                    why = turned_back.get(key)
                    out[i.family]["lost_too_long" if why and "too_long" in why else "lost_turned_back" if why else "lost_no_save"] += 1
    return out


def report(self_dir: Path, now: datetime | None = None) -> list[str]:
    every, (newest, bad) = core.load_days(self_dir), core.load_answers(self_dir)
    answers, later = core.load_counted(self_dir)      # each act's last answer from before its old marks came back
    before_answer, tried, bad_tries = core.turned_back(self_dir)
    older = core.on_older_pages(every)
    days = [d.model_copy(update={"items": kept}) for d in every if (kept := [i for i in d.items if (d.day, i.n) not in older])]
    counted = [a for a in answers if a.counts and (a.day, a.n) not in older]
    before = [a.worth for a in answers if a.counts and (a.day, a.n) in older and a.worth != "declined"]
    said = [(a.family, a.worth) for a in counted]
    answered = {(a.day, a.n) for a in counted}
    # A no to all of it is a decline. An answer saved after it came with the marks in sight, and is not counted.
    refused = {(d.day, i.n): i.family for d in days for i in d.items if i.counts and i.refused and (d.day, i.n) not in answered}
    said += [(family, "declined") for family in refused.values()]
    graded = [a for a in counted if a.worth != "declined"]
    fate = fates(days, {(a.day, a.n) for a in graded}, refused.keys() | {(a.day, a.n) for a in counted if a.worth == "declined"},
                 now or datetime.now(timezone.utc), tried)
    total = sum(fate.values(), Counter())
    out = [f"random acts with a grade: {len(graded)} of {ENOUGH}. The {ENOUGH} and the {SAME_GRADE_LIMIT:.0%} rest only on these",
           f"declined, counted apart: {len(said) - len(graded)}",
           f"drawn on {len(days)} days: {total['drawn']}; lost to a failed or late turn, and not asked again: {total['lost']}; still open today: {total['open']}"]
    out += [f"  {f}: drawn {c['drawn']}, graded {c['graded']}, declined {c['declined']}, lost {c['lost']}" + (f", still open {c['open']}" if c["open"] else "")
            for f, c in fate.items() if c["drawn"]]
    if total["lost"]:
        out.append(f"  of the lost, dig had turned a save back for its length: {total['lost_too_long']}, only for something else: {total['lost_turned_back']}, "
                   f"none on record: {total['lost_no_save']}")
    out.append(f"given on the first pages, which often listed nothing although records existed: {len(before)} ({_counts(before)}). Kept, and in no count here")
    out.append(f"answers changed or added after the old marks came back: {later} (the counts use the answer from before)")
    if bad:
        out.append(f"UNREAD: {bad} line(s) of the answers file could not be read")
    if bad_tries:
        out.append(f"UNREAD: {bad_tries} line(s) of the file of tries could not be read")
    if not graded:
        return out + ["not enough yet"]
    grades = Counter(a.worth for a in graded)
    top, n, _ = core.one_grade_share(graded)
    alike = n / len(graded) >= SAME_GRADE_LIMIT
    out.append("answers: " + ", ".join(f"{g} {grades[g]}" for g in GRADES))
    out.append(f"most common: {top}, {n / len(graded):.0%} (at {SAME_GRADE_LIMIT:.0%} or more the question tells acts apart too little)")
    looked = {"none": lambda a: a.lookups == 0, "one or more": lambda a: bool(a.lookups), "not known": lambda a: a.lookups is None}
    out += [f"  looked up before saving, {k}: {_counts(a.worth for a in graded if f(a))}" for k, f in looked.items()]
    out += marks_report(graded)
    tries = [before_answer[a.answer_id] for a in graded if a.answer_id in before_answer]
    out.append(f"saves dig turned back before the answer went through: {core.turned_back_words([w for t in tries for w in t])}, on "
               f"{sum(map(bool, tries))} of {len(tries)} answers" + (f"; not known for {len(graded) - len(tries)}" if len(tries) < len(graded) else ""))
    out += ends_report(graded, days)
    both = [a for a in graded if a.first_worth is not None]
    out.append(f"saved grade differs from the first one, before anything could be looked up: {sum(a.first_worth != a.worth for a in both)} of {len(both)}"
               + (f" ({len(graded) - len(both)} first answers named no single grade)" if len(both) < len(graded) else ""))
    out.append(f"named nothing it changed: {sum(a.rests_on == [] for a in graded)} of {len(graded)}")
    out += pair_report(answers)
    out.append("answers by family:")
    for family in core.FAMILY_WORDS:
        c = Counter(g for f, g in said if f == family)
        top, n, of = core.one_grade_share(a for a in graded if a.family == family)
        out.append(f"  {family}: {sum(c.values())}" + (" (" + ", ".join(f"{g} {c[g]}" for g in (*GRADES, "declined") if c[g]) + ")" if c else "")
                   + (f". May not be used by any chooser: {n} of {of} are {top}" if of >= ENOUGH_IN_A_FAMILY and n / of >= SAME_GRADE_LIMIT else ""))
    skipped = Counter()
    for d in every:
        skipped.update(d.skipped)
    if skipped:
        out.append("passed over, no facts to show: " + ", ".join(f"{k} {v}" for k, v in sorted(skipped.items())))
    out.append(f"chosen by Orion, not counted: {sum(a.chosen_by == 'orion' for a in newest)}")
    out.append("not enough yet" if len(graded) < ENOUGH else f"STOP: {SAME_GRADE_LIMIT:.0%} or more of the grades are the same. The daily question has ended and covers "
               "no mark. Now set LOOK_BACK_ENABLED=false, restart orion-durable-runs, and run the undo at the end of "
               "scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql: it gives Orion the whole tables back" if alike
               else "enough to read. These are counts, not a verdict on any act.")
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
