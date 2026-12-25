#!/usr/bin/env python3
"""Read-only checks for mind design steps 5 and 6 (docs/superpowers/specs/2026-12-24-feeling-joined-design.md).

  trace     every reaction that won attention, followed back to the thought that began its chain (stored in the broadcast log)
  attention what the feeling changed in the contest. While its switch is on this is stored per tick; before that it is replayed
            from the stored contests, with the same rule (orion.feeling.shift.held_back)
  understanding  how often a picture made in a run that was shown the feeling cites it, against the runs that were held back

The removal rule: a feeling that is on for half of the time or more is no shift, and one that never changes the winner, or that
the picture does not use, does nothing. Either way it goes. Each figure waits for enough separate spells or runs, because the
ticks of one spell are one event seen many times. ``understanding`` reads the first RUNS_AN_ARM runs of each half and no more, so
asking again gives the same answer. One exception: a spell that an outage cut later has no known end and leaves both halves alike
(3 of the 105 cut spells stored by 2026-12-25 were cut after their line at the earliest). Runs through scripts.orion_sql_read (orion_readonly, BEGIN READ ONLY). Attention needs an
unblinded contest, so run ``attention`` for a decision only when the attention winner test has ended.

``attention`` reads a log that is kept for ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS, 168 by default. A week held 9 spells, and a
decision needs MIN_SPELLS_ON. So set that key to 1080 (45 days) in the same step as the switch; ``oldest`` says how far back it reads.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.feeling.shift import ATTENTION_LEVELS, Shift, held_back, shifts_by_event, understanding_arm  # noqa: E402
from scripts import orion_sql_read  # noqa: E402

ALWAYS_ON_SHARE = 0.5
MIN_ON_TICKS = 100
MIN_SPELLS_ON = 10
# Fixed before the switch goes on. With 40 a half, a picture that cites it in 25 of 100 shown runs, and in none held back, is
# found 98 times in 100; 20 of 100 is found 92 times in 100 (tests/test_mind_reactions_and_feeling_analysis.py works it out).
RUNS_AN_ARM = 40
SEATS = "coalesce((gathered_by_kind->>'arousal_transition')::int, 0)"  # on a version and on a miss
NO_RUN = ("capped", "skipped_presence_off")  # misses of a trigger that got no run


def query(sql: str) -> list[dict[str, Any]]:
    """``sql`` selects one json object a row."""
    proc = subprocess.run(orion_sql_read.argv(orion_sql_read.check(sql)), capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def reaction_wins(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One line a reaction: when it first won, who made it, the thought it answers and the one that began the chain."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        e = r["evidence"] or {}
        if e.get("kind") == "reaction" and e.get("reaction_ref") not in out:
            out[e["reaction_ref"]] = {"won_at": r["at"], **{k: e.get(k) for k in ("reaction_ref", "organ", "depth", "parent_ref", "root_ref")}}
    return list(out.values())


Tick = tuple[Optional[str], Optional[str], Optional[str]]  # the spell that was on, or None; the winner; the winner without it


def stored_ticks(rows: Iterable[Mapping[str, Any]]) -> list[Tick]:
    """Each tick that stored the comparison."""
    return [(r["contest"]["feeling"].get("event_id"), r["contest"]["winner"], r["contest"]["feeling"]["winner_without"])
            for r in rows if (r["contest"] or {}).get("feeling")]


def replayed_ticks(rows: Iterable[Mapping[str, Any]], shifts: Sequence[Shift]) -> list[Tick]:
    """The same for ticks from before the switch: the stored ranking, best first, with the held sources taken out."""
    out: list[Tick] = []
    for r in rows:
        if not r["contest"] or r["contest"].get("feeling"):
            continue
        at = datetime.fromisoformat(r["at"])
        on = next((s.spell.event_id for s in shifts if s.spell.level in ATTENTION_LEVELS and s.crosses_at <= at
                   and (s.spell.until is None or at < s.spell.until)), None)
        ranked = [c for c in r["contest"]["candidates"] if c["eligible"]]
        left = [c for c in ranked if not held_back(c["source_id"], c["band"], c.get("hunger"))] if on else ranked
        out.append((on, left[0]["source_id"] if left else None, ranked[0]["source_id"] if ranked else None))
    return out


def attention_verdict(ticks: Sequence[Tick]) -> dict[str, Any]:
    on = [t for t in ticks if t[0]]
    changed = [t for t in on if t[1] != t[2]]
    spells_on, spells_changed = len({t[0] for t in on}), len({t[0] for t in changed})
    share = len(on) / len(ticks) if ticks else 0.0
    if len(on) < MIN_ON_TICKS or spells_on < MIN_SPELLS_ON:
        verdict = f"not enough: {len(on)} ticks in {spells_on} spells with the feeling on, {MIN_ON_TICKS} in {MIN_SPELLS_ON} needed"
    elif share >= ALWAYS_ON_SHARE:
        verdict = "remove it: it is on for half of the time or more, so it is no shift"
    elif not changed:
        verdict = "remove it: it never changed the winner"
    else:
        verdict = "it changes who wins"
    return {"ticks": len(ticks), "on": len(on), "on_share": round(share, 4), "spells_on": spells_on, "winner_changed": len(changed),
            "spells_changed": spells_changed, "verdict": verdict}


def understanding_verdict(runs: Iterable[Mapping[str, Any]], shifts: Mapping[str, Shift], *, since: datetime) -> dict[str, Any]:
    """``runs``: every run that read its window, oldest first, a miss too: whether a version forms at all can depend on what was
    shown. A run counts when a spell crossed its line in its window and no earlier run had that one. After a miss the window stays
    open, so without that rule one spell would count in both halves. A miss did not cite it. A shown run in which no arousal event
    had a seat was not shown it after all: it is left out and counted as ``not_seated``."""
    from scipy.stats import fisher_exact

    arms: dict[str, list[bool]] = {"shown": [], "held_back": []}
    used: set[str] = set()
    before: Optional[datetime] = None
    not_seated = 0
    for r in runs:
        at = datetime.fromisoformat(r["at"])
        if at >= since and before is not None:
            crossed = {i for i, s in shifts.items() if max(before, since) < s.crosses_at <= at} - used
            if crossed:
                used |= crossed
                arm = understanding_arm(r["trigger_ref"])
                if arm == "shown" and not r["seats"]:
                    not_seated += 1
                else:
                    arms[arm].append(bool(crossed & set(r["cited"] or ())))
        if r["version"]:
            before = at
    first = {k: v[:RUNS_AN_ARM] for k, v in arms.items()}
    counts: dict[str, Any] = {k: {"runs": len(v), "cited_it": sum(v)} for k, v in first.items()}
    counts["not_seated"] = not_seated
    if min(map(len, first.values())) < RUNS_AN_ARM:
        return {**counts, "verdict": f"not enough: the first {RUNS_AN_ARM} runs of each half are needed"}  # and no p before that
    table = [[sum(first[k]), RUNS_AN_ARM - sum(first[k])] for k in ("shown", "held_back")]
    p = float(fisher_exact(table, alternative="greater")[1])
    return {**counts, "p": round(p, 4), "verdict": "the picture uses it" if p < 0.05 else (
        "remove it: no use shown. A use in 20 of 100 runs would have been found 92 times in 100; a rarer one can be missed")}


def _spell_rows() -> list[dict[str, Any]]:
    rows = query("SELECT json_build_object('event_id', event_id, 'occurred_at', occurred_at, 'level', payload_json->>'to', "
                 "'after_gap', coalesce(payload_json->'reading'->'reasons' @> '[\"prev_dropped:gap\"]', false))::text "
                 "FROM temporal_self_event WHERE source_kind = 'arousal_transition' ORDER BY occurred_at, event_id")
    return [{**r, "occurred_at": datetime.fromisoformat(r["occurred_at"])} for r in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["trace", "attention", "understanding"])
    parser.add_argument("--since", type=datetime.fromisoformat, help="understanding: when its switch was turned on, with a zone")
    args = parser.parse_args()
    if args.what == "trace":
        rows = query("SELECT json_build_object('at', generated_at, 'evidence', l->'provenance'->'world_evidence')::text "
                     "FROM substrate_attention_broadcast_log, jsonb_array_elements(projection_json->'frame'->'open_loops') l "
                     "WHERE l->'provenance'->'world_evidence'->>'kind' = 'reaction' AND l->>'id' = projection_json->>'selected_open_loop_id' "
                     "ORDER BY generated_at")
        out: Any = reaction_wins(rows)
    elif args.what == "attention":
        rows = query("SELECT json_build_object('at', generated_at, 'contest', projection_json->'frame'->'debug'->'world_first')::text "
                     "FROM substrate_attention_broadcast_log ORDER BY generated_at")
        shifts = list(shifts_by_event(_spell_rows(), now=datetime.now(timezone.utc)).values())
        out = {"oldest": rows[0]["at"] if rows else None, "stored": attention_verdict(stored_ticks(rows)), "replayed": attention_verdict(replayed_ticks(rows, shifts))}
    else:
        if args.since is None or args.since.tzinfo is None:
            parser.error("understanding needs --since, with a zone")
        rows = query("SELECT json_build_object('at', at, 'version', version, 'trigger_ref', trigger_ref, 'cited', cited, 'seats', seats)::text FROM ("
                     f"SELECT v.created_at AS at, true AS version, v.trigger_ref, {SEATS} AS seats, (SELECT json_agg(c->>'event_id') FROM understanding_claim k, "
                     "jsonb_array_elements(k.citations_json) c WHERE k.version_id = v.version_id) AS cited FROM understanding_version v "
                     f"UNION ALL SELECT m.created_at, false, m.trigger_ref, {SEATS}, NULL FROM understanding_miss m "
                     f"WHERE NOT (m.outcome = ANY(ARRAY[{', '.join(repr(o) for o in NO_RUN)}]))) r ORDER BY at")
        out = understanding_verdict(rows, shifts_by_event(_spell_rows(), now=datetime.now(timezone.utc)), since=args.since)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
