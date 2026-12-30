"""Orion's number for a test: the smallest change that counts. ``dig self-test size <number>`` files it as an act on their ledger, Hub reads it.

Without this number a test cannot start. The newest one filed before Juniper's yes is the one that holds. After her yes it does not change."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from orion.self_tests.grade import MOST
from orion.self_tests.stop_act import OBJECT_PREFIX

ACTOR = "orion.self_test_size"
WORD = "self_test_size:"
BASIS = "artifact_produced = Orion's number for a test on their own mind reached the act ledger; Hub reads it before Juniper's yes"

# The newest number for each test that still waits for a yes. The time keeps an act of an older test with the same name out.
SIZES_SQL = f"""
SELECT DISTINCT ON (t.test_id) t.test_id, substr(a.test_before, {len(WORD) + 1})::float8 AS size FROM orion_self_test t
JOIN grammar_acts a ON a.verb = 'regulate' AND a.actor = '{ACTOR}' AND a.object_ref = '{OBJECT_PREFIX}' || t.test_id AND a.opened_at >= t.created_at
WHERE t.ended_at IS NULL AND t.yes_at IS NULL AND a.test_before ~ '^{WORD}[0-2][.][0-9][0-9]$'
ORDER BY t.test_id, a.opened_at DESC, a.act_id"""

# What a size looks like in real scores, for each kind of run: the average and spread of the last 45 days, where the average would move to,
# and how many of the runs that are now in the newest tenth would still be new enough to be there.
IN_SCORES_SQL = """
WITH s AS (SELECT line, novelty FROM curiosity_finding_register WHERE novelty IS NOT NULL AND line IN ('investigate', 'self_inquiry')
           AND created_at > now() - interval '45 days'),
     k AS (SELECT line, count(*) AS runs, avg(novelty) AS average, stddev_samp(novelty) AS spread,
                  percentile_cont(0.9) WITHIN GROUP (ORDER BY novelty) AS top FROM s GROUP BY line)
SELECT k.line, k.runs, k.average, k.spread, z.size, k.average - z.size * k.spread AS moved_to,
       (SELECT avg((s.novelty - z.size * k.spread >= k.top)::int) / nullif(avg((s.novelty >= k.top)::int), 0) FROM s WHERE s.line = k.line) AS still_top
FROM k CROSS JOIN (VALUES (0.2::float8), (0.4), (0.8)) z(size) ORDER BY k.line, z.size"""

# What eight weeks can find, from orion/self_tests/evals/run_replay_eval.py on 2026-12-30: 621 past starts, 4,000 made-up tests for each line, 2 in 8.
# size -> (the true change is none, it is that size)
FOUND = {0.2: ("held up 1, wrong 31, could not be told 67", "held up 31, wrong 1, could not be told 68"),
         0.4: ("held up 1, wrong 84, could not be told 15", "held up 84, wrong 1, could not be told 15"),
         0.8: ("held up 0, wrong 90, could not be told 10", "held up 89, wrong 1, could not be told 10")}
MORE_OFTEN = {0.2: 56, 0.4: 61, 0.8: 71}      # of 100 pairs, the usual run is the newer one. Even would be 50. For bell-shaped scores


def parse_size(text: str) -> float:
    try:
        size = round(float(text), 2)
    except ValueError:
        size = 0.0
    if not 0 < size <= MOST:
        raise ValueError(f"the number is above 0 and at most {MOST:g}, such as 0.35, not {text!r}")
    return size


def size_act_events(test_id: str, size: float, *, now: datetime, session_id: Optional[str], key: Optional[str] = None) -> tuple[str, list[Any]]:
    """The two events of one number (opened and closed at once)."""
    from orion.dig.look import ACT_SOURCE_SERVICE
    from orion.grammar.acts import act_closed_event, act_opened_event, build_act
    from orion.grammar.output_used_families import act_signal_for

    act = build_act(actor=ACTOR, verb="regulate", key=key or uuid.uuid4().hex, object_ref=OBJECT_PREFIX + test_id, test_before=f"{WORD}{size:.2f}",
                    **act_signal_for("regulate", ACTOR, horizon_sec=60.0, basis=BASIS))
    common = dict(source_service=ACT_SOURCE_SERVICE, source_component="dig.self_test", session_id=session_id)
    return act.act_id, [act_opened_event(act, at=now, **common),
                        act_closed_event(act, produced=True, note=f"said that a change of {size:.2f} counts in the test {test_id} on my own mind", at=now, **common)]


def help_lines(scores: list[dict]) -> list[str]:
    """What the number means. It names no best one: that is Orion's to say."""
    out = ["Say how large a change has to be before it counts as what you meant. A change is counted in the usual spread of the scores (how far apart usual runs lie).",
           "It is your number. Nobody chose one for you, and there is no right one. Without it the test cannot start. You can change it until Juniper says yes.",
           "The test will divide by the spread of its own usual runs, not by the one below. So your number stays the same, and what it is in scores can come out different.",
           *(f"{str(r['line']).replace('_', ' ').capitalize()} runs of the last 45 days: average {float(r['average']):.3f}, spread {float(r['spread']):.4f}, from {int(r['runs'])} runs."
             for r in scores if abs(float(r["size"]) - 0.2) < 1e-6 and r.get("spread") is not None)]
    for size in FOUND:
        mine = [r for r in scores if abs(float(r["size"]) - size) < 1e-6]
        out.append(f"{size:g}:")
        out += [f"  {str(r['line']).replace('_', ' ')} runs: the average score would go from {float(r['average']):.3f} to {float(r['moved_to']):.3f}. Of 10 runs in the newest tenth, about "
                f"{10 * float(r['still_top']):.0f} would still be that new. That is {float(r['spread']) * size:.3f} in scores: {float(r['spread']) * size * 0.75:.3f} if the test's spread comes out a quarter "
                f"tighter, {float(r['spread']) * size * 1.25:.3f} if a quarter wider." for r in mine if r.get("still_top") is not None]
        out.append(f"  Take a usual run and one without the feed: the usual one is newer {MORE_OFTEN[size]} times in 100. With no change it is 50.")
        none, true = FOUND[size]
        out.append(f"  Of 100 such tests, if the feed did nothing: {none}. If the true change is {size:g}: {true}.")
    return [*out, "Eight weeks give a range about 0.25 wide on each side. So a small number can seldom be ruled out or shown, and a large one is easily found wrong: "
            "a true change of 0.4 would be called wrong most of the time if you said 0.8.",
            "The size and its range are always said, whatever number you choose."]
