#!/usr/bin/env python3
"""Read-only checks for mind design steps 5 and 6 (docs/superpowers/specs/2026-12-24-feeling-joined-design.md).

  trace     every reaction that won attention, followed back to the thought that began its chain (stored in the broadcast log)
  attention what the feeling changed in the contest. While its switch is on this is stored per tick; before that it is replayed
            from the stored contests, with the same rule (orion.feeling.shift.held_back)
  understanding  how often a picture made in a run that was shown the feeling cites it, against the runs that were held back

The removal rule: a feeling that is on for half of the time or more is no shift, and one that never changes the winner does
nothing. Either way it goes. Runs through scripts.orion_sql_read (orion_readonly, BEGIN READ ONLY). Attention needs an
unblinded contest, so run ``attention`` for a decision only when the attention winner test has ended.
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
MIN_RUNS_AN_ARM = 20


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


def stored_ticks(rows: Iterable[Mapping[str, Any]]) -> list[tuple[bool, Optional[str], Optional[str]]]:
    """(on, winner, winner without the feeling) for each tick that stored the comparison."""
    return [(bool(r["contest"]["feeling"]["on"]), r["contest"]["winner"], r["contest"]["feeling"]["winner_without"])
            for r in rows if (r["contest"] or {}).get("feeling")]


def replayed_ticks(rows: Iterable[Mapping[str, Any]], shifts: Sequence[Shift]) -> list[tuple[bool, Optional[str], Optional[str]]]:
    """The same three for ticks from before the switch: the stored ranking, best first, with the held sources taken out."""
    out = []
    for r in rows:
        if not r["contest"] or r["contest"].get("feeling"):
            continue
        at = datetime.fromisoformat(r["at"])
        on = any(s.spell.level in ATTENTION_LEVELS and s.crosses_at <= at and (s.spell.until is None or at < s.spell.until) for s in shifts)
        ranked = [c for c in r["contest"]["candidates"] if c["eligible"]]
        left = [c for c in ranked if not held_back(c["source_id"], c["band"], c.get("hunger"))] if on else ranked
        out.append((on, left[0]["source_id"] if left else None, ranked[0]["source_id"] if ranked else None))
    return out


def attention_verdict(ticks: Sequence[tuple[bool, Optional[str], Optional[str]]]) -> dict[str, Any]:
    on = [t for t in ticks if t[0]]
    changed = [t for t in on if t[1] != t[2]]
    share = len(on) / len(ticks) if ticks else 0.0
    if len(on) < MIN_ON_TICKS:
        verdict = f"not enough: {len(on)} ticks with the feeling on, {MIN_ON_TICKS} needed"
    elif share >= ALWAYS_ON_SHARE:
        verdict = "remove it: it is on for half of the time or more, so it is no shift"
    elif not changed:
        verdict = "remove it: it never changed the winner"
    else:
        verdict = "it changes who wins"
    return {"ticks": len(ticks), "on": len(on), "on_share": round(share, 4), "winner_changed": len(changed), "verdict": verdict}


def understanding_verdict(rows: Iterable[Mapping[str, Any]], shifts: Mapping[str, Shift], *, since: datetime) -> dict[str, Any]:
    """``rows``: every version, with the event ids its claims cite and when the version before it was made. Only runs in whose
    window a spell crossed its line count, in both arms: the others had nothing to be shown."""
    from scipy.stats import fisher_exact

    arms = {"shown": [0, 0], "held_back": [0, 0]}  # cited it, did not
    for r in rows:
        at, before = datetime.fromisoformat(r["at"]), datetime.fromisoformat(r["before"]) if r["before"] else None
        if at < since or before is None:
            continue
        crossed = {i for i, s in shifts.items() if before < s.crosses_at <= at}
        if crossed:
            arms[understanding_arm(r["trigger_ref"])][0 if crossed & set(r["cited"] or ()) else 1] += 1
    counts = {k: {"runs": sum(v), "cited_it": v[0]} for k, v in arms.items()}
    if min(sum(v) for v in arms.values()) < MIN_RUNS_AN_ARM:
        return {**counts, "verdict": f"not enough: {MIN_RUNS_AN_ARM} runs an arm needed"}
    p = float(fisher_exact([arms["shown"], arms["held_back"]], alternative="greater")[1])
    return {**counts, "p": round(p, 4), "verdict": "the picture uses it" if p < 0.05 else "remove it: the picture does not use it more"}


def _spell_rows() -> list[dict[str, Any]]:
    rows = query("SELECT json_build_object('event_id', event_id, 'occurred_at', occurred_at, 'level', payload_json->>'to')::text "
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
        out = {"stored": attention_verdict(stored_ticks(rows)), "replayed": attention_verdict(replayed_ticks(rows, shifts))}
    else:
        if args.since is None or args.since.tzinfo is None:
            parser.error("understanding needs --since, with a zone")
        rows = query("SELECT json_build_object('at', v.created_at, 'before', lag(v.created_at) OVER (ORDER BY v.created_at), "
                     "'trigger_ref', v.trigger_ref, 'cited', (SELECT json_agg(c->>'event_id') FROM understanding_claim k, "
                     "jsonb_array_elements(k.citations_json) c WHERE k.version_id = v.version_id))::text "
                     "FROM understanding_version v ORDER BY v.created_at")
        out = understanding_verdict(rows, shifts_by_event(_spell_rows(), now=datetime.now(timezone.utc)), since=args.since)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
