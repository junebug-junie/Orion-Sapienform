#!/usr/bin/env python3
"""Read-only checks for mind design steps 5 and 6 (docs/superpowers/specs/2026-12-24-feeling-joined-design.md).

  trace     every reaction that won attention, followed back to the thought that began its chain (stored in the broadcast log),
            and the same wins from substrate_attention_schema, which is written also when that log is not and is kept for 90 days
  reactions what the lane would find in the stored rows with its switch on: rows read from each source, the reactions, what was left
            out and why, which process held the thought they answer, and the stored contests replayed with reactions alone and with
            both attention switches together. With --since (when its switch was turned on) it also gives the removal verdict
  attention what the feeling changed in the contest. While its switch is on this is stored per tick; before that it is replayed
            from the stored contests, with the same rule (orion.feeling.shift.held_back)
  understanding  how often a picture made in a run that was shown the feeling cites it, against the runs that were held back

The removal rule for reactions: judged at the first WINS_JUDGED wins, or after DAYS_ON days on, whichever comes first. No win:
remove it. No use of any of them by anyone within USED_WITHIN: remove it, but only when some other winner of the same days was used. While
none was, the lane can not be judged by it; ``first_cite`` says since when anything cites a winner, so from when to judge again. A use is a stored cite (experience_use) of the
win's attention row or of its raised loop. ``other_winners`` gives the count for everything else that won up to the last win judged.

The removal rule for the feeling: a feeling that is on for half of the time or more is no shift, and one that never changes the winner, or that
the picture does not use, does nothing. Either way it goes. Each figure waits for enough separate spells or runs, because the
ticks of one spell are one event seen many times. ``understanding`` reads the first RUNS_AN_ARM runs of each half and no more, so
asking again gives the same answer. One exception: a spell that an outage cut later has no known end and leaves both halves alike
(3 of the 105 cut spells stored by 2026-12-25 were cut after their line at the earliest). Runs through scripts.orion_sql_read (orion_readonly, BEGIN READ ONLY). Attention needs an
unblinded contest, so run ``attention`` for a decision only while no attention winner test is open (the last one closed on 2026-12-24).

``attention`` reads a log that is kept for ORION_ATTENTION_BROADCAST_LOG_RETENTION_HOURS, 168 by default. A week held 9 spells, and a
decision needs MIN_SPELLS_ON, and ``reactions`` counts its days on from it. So set that key to 1080 (45 days) in the same step as either switch; ``oldest`` and ``newest`` say what it reads.
No row is written while the graph copy is old, and then neither switch acts (orion-substrate-runtime ``_mind_joins_may_act``).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.attention.reactions import (  # noqa: E402
    _REPLY, CITED_SQL, READ_BACK, REACTION_RATE_WINDOW, REACTION_SOURCE_ID, REPLICA_SQL, Reactions, build_reactions, cited_from_rows, reaction_candidate,
    replica_objections, replies_unread,
)
from orion.attention.world_first import YIELDS_TO_CHAT, judge_candidate  # noqa: E402
from orion.feeling.shift import ATTENTION_LEVELS, Shift, held_back, shifts_by_event, understanding_arm  # noqa: E402
from orion.schemas.attention_candidate import WORLD_CHAT_SOURCE_ID  # noqa: E402
from scripts import orion_sql_read  # noqa: E402

ALWAYS_ON_SHARE = 0.5
MIN_ON_TICKS = 100
MIN_SPELLS_ON = 10
# Fixed before the switch goes on. With 40 a half, a picture that cites it in 25 of 100 shown runs, and in none held back, is
# found 98 times in 100; 20 of 100 is found 92 times in 100 (tests/test_mind_reactions_and_feeling_analysis.py works it out).
RUNS_AN_ARM = 40
# Reactions, fixed before the switch goes on. About ten came in 16 days of stored rows, so ten wins take two to three weeks.
WINS_JUDGED = 10
DAYS_ON = 28
USED_WITHIN = timedelta(days=7)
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


# The handle in a reaction's label is the first 8 hex digits of its ref's sha256 (orion.attention.reactions.Reaction.short). An
# attention row carries the label of what won, so a win can be read back from this table alone.
ROW_WINS_SQL = r"""
SELECT json_build_object('at', a.created_at, 'entry_id', a.entry_id, 'reaction_ref', r.event_id, 'label', a.attended_label)::text
FROM substrate_attention_schema a
LEFT JOIN orion_scope.temporal_self_event r
  ON left(encode(sha256(convert_to(r.event_id, 'UTF8')), 'hex'), 8) = substring(a.attended_label from '\[reaction ([0-9a-f]{8})\]')
 AND r.ingested_at > a.created_at - interval '1 day' AND r.ingested_at <= a.created_at
WHERE a.process = 'substrate_attention' AND a.attended_label ~ '\[reaction [0-9a-f]{8}\]'
ORDER BY a.created_at"""


# Every subject that won the contest since a time, and which organs cited it (its attention rows, or the loop it raised) in the days
# after its first win.
USED_SQL = r"""
WITH w AS (
  SELECT max(attended_id) AS attended_id, min(created_at) AS won_at, array_agg(entry_id) AS entries, bool_or(attended_label ~ '\[reaction [0-9a-f]{8}\]') AS reaction
  FROM substrate_attention_schema
  WHERE process = 'substrate_attention' AND created_at >= :since
    AND (attended_id IS NOT NULL OR attended_label ~ '\[reaction [0-9a-f]{8}\]')  -- a win without an id must not read as no win
  GROUP BY coalesce(attended_id, attended_label))
SELECT w.won_at AS at, w.reaction, (
    SELECT array_agg(DISTINCT u.citing_organ) FROM experience_use u JOIN orion_scope.temporal_self_event p ON p.event_id = u.event_id
    WHERE u.cited_at >= w.won_at AND u.cited_at < w.won_at + interval 'USED_WITHIN'
      AND ((p.source_kind = 'attention_row' AND p.source_ref = ANY(w.entries))
        OR (p.source_kind = 'attention_loop_raised' AND p.subject_ref = w.attended_id))) AS used_by
FROM w ORDER BY w.won_at""".replace("USED_WITHIN", f"{USED_WITHIN.days} days")


# Since when does anything cite a winner of this contest: any of its rows, at any time after it.
FIRST_CITE_SQL = """
SELECT min(u.cited_at) AS at FROM experience_use u JOIN orion_scope.temporal_self_event p ON p.event_id = u.event_id
WHERE u.cited_at >= :since AND EXISTS (
  SELECT 1 FROM substrate_attention_schema s WHERE s.process = 'substrate_attention' AND s.created_at >= :since AND s.created_at <= u.cited_at
    AND ((p.source_kind = 'attention_row' AND s.entry_id = p.source_ref) OR (p.source_kind = 'attention_loop_raised' AND s.attended_id = p.subject_ref)))"""


def days_on(rows: Iterable[Mapping[str, Any]], since: datetime) -> list[date]:
    """Each day with a stored contest in which the lane stood and could be read. A dark log or a missing grant is no day on."""
    return sorted({at.date() for r in rows if (at := datetime.fromisoformat(r["at"])) >= since and any(
        c["source_id"] == REACTION_SOURCE_ID and not c.get("absent") for c in (r["contest"] or {}).get("candidates") or ())})


def reactions_verdict(winners: Iterable[Mapping[str, Any]], *, days: Sequence[date], now: datetime,
                      first_cite: Optional[datetime] = None) -> dict[str, Any]:
    """``winners``: USED_SQL's rows since the switch went on, oldest first. ``days``: days_on. The sample is the first WINS_JUDGED wins, and
    none after day DAYS_ON. It is judged when each win in it had its USED_WITHIN, so asking again gives the same answer (while the log
    still holds the first day)."""
    winners = list(winners)
    # Day DAYS_ON closes when it is over: a win later that day still belongs to the sample.
    last = days[DAYS_ON - 1] if len(days) >= DAYS_ON and days[DAYS_ON - 1] < now.astimezone(timezone.utc).date() else None
    won = [w for w in winners if w["reaction"]]
    sample = [w for w in won if last is None or w["at"].astimezone(timezone.utc).date() <= last][:WINS_JUDGED]
    judged = [w for w in sample if w["at"] + USED_WITHIN <= now]
    # Up to the last win judged, so that this does not move either.
    until = sample[-1]["at"] if sample and len(judged) == len(sample) else now
    others = [w for w in winners if not w["reaction"] and w["at"] <= until and w["at"] + USED_WITHIN <= now]
    others_used = sum(bool(w["used_by"]) for w in others)
    used = [w for w in judged if w["used_by"]]
    if len(sample) < WINS_JUDGED and last is None:
        verdict = f"not enough: {len(sample)} wins and {len(days)} days on, {WINS_JUDGED} wins or {DAYS_ON} days needed"
    elif not sample:
        verdict = f"remove it: no reaction won in {DAYS_ON} days on"
    elif len(judged) < len(sample):
        verdict = f"not enough: {len(sample) - len(judged)} of the {len(sample)} wins are not a week old yet"
    elif not used and not others_used:
        again = (f"Something does since {first_cite.isoformat()}: judge again with --since from then" if first_cite
                 else "Nothing cites one yet. Once something does, judge again with --since from that day")
        verdict = (f"can not be judged: no winner of this contest up to {until.isoformat()} was used, so the {len(judged)} reactions that won "
                   f"say nothing. {again}")
    elif not used:
        verdict = f"remove it: nobody used any of the first {len(judged)} reactions that won"
    else:
        verdict = "its wins are used"
    return {"days_on": len(days), "wins": len(won), "judged": len(judged), "used": len(used), "used_by": dict(Counter(o for w in used for o in w["used_by"])),
            "other_winners": {"judged": len(others), "used": others_used}, "first_cite": first_cite, "verdict": verdict}


def funnel(cited: Sequence[Mapping[str, Any]], replica: Sequence[Mapping[str, Any]], *, since: datetime) -> dict[str, Any]:
    """What the lane reads from each of its two sources and what becomes of it. For the replicants: how many of the thoughts are
    replies to Prime, and how many of those object. 12 rows with 6 replies that all support is not 0 rows."""
    cited, replica = [r for r in cited if r["at"] > since], [r for r in replica if r["at"] > since]
    links, objections = cited_from_rows(cited), replica_objections(replica)
    found = build_reactions([*links, *objections], unread=replies_unread(replica))
    return {"since": since, "cites": dict(Counter(c.organ for c in links)), "outputs_that_cite": len({c.reaction_ref for c in links}),
            "replica_thoughts": len(replica), "replica_replies": sum(bool(_REPLY.search(str(r["label"] or ""))) for r in replica),
            "replica_objections_delivered": len(objections), "found": dict(Counter(r.organ for r in found.found)), "left_out": found.left_out}


Tick = tuple[Optional[str], Optional[str], Optional[str]]  # the spell that was on, or None; the winner; the winner without it


def stored_ticks(rows: Iterable[Mapping[str, Any]]) -> list[Tick]:
    """Each tick that stored the comparison."""
    return [(r["contest"]["feeling"].get("event_id"), r["contest"]["winner"], r["contest"]["feeling"]["winner_without"])
            for r in rows if (r["contest"] or {}).get("feeling")]


def stored_levels(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    felt = [(r["contest"] or {}).get("feeling") or {} for r in rows]
    return {f["event_id"]: f["level"] for f in felt if f.get("on")}


def replayed_ticks(rows: Iterable[Mapping[str, Any]], shifts: Sequence[Shift]) -> list[Tick]:
    """The same for ticks from before the switch: the stored ranking, best first, with the held sources taken out."""
    out: list[Tick] = []
    for r in rows:
        if not r["contest"] or r["contest"].get("feeling"):
            continue
        at = datetime.fromisoformat(r["at"])
        on = _spell_on(at, shifts)
        ranked = [c for c in r["contest"]["candidates"] if c["eligible"]]
        left = [c for c in ranked if not held_back(c["source_id"], c["band"], c.get("hunger"))] if on else ranked
        out.append((on, left[0]["source_id"] if left else None, ranked[0]["source_id"] if ranked else None))
    return out


def _spell_on(at: datetime, shifts: Iterable[Shift]) -> Optional[str]:
    return next((s.spell.event_id for s in shifts if s.spell.level in ATTENTION_LEVELS and s.crosses_at <= at
                 and (s.spell.until is None or at < s.spell.until)), None)


def joint_replay(rows: Iterable[Mapping[str, Any]], shifts: Sequence[Shift], found: Reactions) -> dict[str, Any]:
    """The stored contests again, with the reaction as the live code would build and judge it: alone, and with the feeling on too.
    On a tie the stored source stays ahead (the live tie-break is not stored), so wins are not overstated."""
    won: dict[str, list[str]] = {"reactions_alone": [], "both": []}
    out = {"contests": 0, "left_out_feeling_was_on": 0, "nothing_to_bring": 0, "with_a_reaction": 0, "it_had_won_already": 0, "behind_chat": 0, "with_a_reaction_and_the_feeling_on": 0,
           "held_by_the_feeling": 0}
    over: Counter[str] = Counter()
    for r in rows:
        if not r["contest"]:
            continue
        if r["contest"].get("feeling"):  # stored with that switch on: the sources it held are out already, so "alone" can not be told
            out["left_out_feeling_was_on"] += 1
            continue
        out["contests"] += 1
        at = datetime.fromisoformat(r["at"])
        if not any(at - REACTION_RATE_WINDOW < x.at <= at for x in found.found):
            out["nothing_to_bring"] += 1
            continue
        out["with_a_reaction"] += 1
        on = _spell_on(at, shifts)
        out["with_a_reaction_and_the_feeling_on"] += bool(on)
        ranked = [c for c in r["contest"]["candidates"] if c["eligible"] and c["source_id"] != REACTION_SOURCE_ID]
        chat = REACTION_SOURCE_ID in YIELDS_TO_CHAT and any(c["source_id"] == WORLD_CHAT_SOURCE_ID for c in ranked)
        out["behind_chat"] += chat
        for mode, spent in won.items():
            v = judge_candidate(reaction_candidate(found, now=at, won=spent))
            felt = bool(on) and mode == "both"
            held = felt and v.eligible and held_back(REACTION_SOURCE_ID, v.band, v.candidate.hunger)
            out["held_by_the_feeling"] += held
            if mode == "reactions_alone":
                out["it_had_won_already"] += v.candidate.evidence is None
            left = [c for c in ranked if not (felt and held_back(c["source_id"], c["band"], c.get("hunger")))]
            if v.eligible and not chat and not held and all(c["rank_score"] < v.rank_score for c in left):
                spent.append(v.candidate.evidence["reaction_ref"])
                if mode == "both":
                    over[left[0]["source_id"] if left else "nobody"] += 1
    return {**out, "won_over": dict(over), "wins": {k: len(v) for k, v in won.items()}}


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
            "to_nobody": sum(t[1] is None for t in changed),
            "spells_changed": spells_changed, "verdict": verdict}


def by_level(ticks: Sequence[Tick], level: Mapping[str, str]) -> dict[str, Any]:
    """The verdict for each level by itself. "engaged" means that Juniper wrote in the last 45 minutes (orion/regulation/arousal.py), so
    no split by her chat can take that apart. "strained" does not, so the two must not carry each other over the line. ``level``: each spell's. A stored tick brings its own (stored_levels), because
    a spell that an outage cut later is in no list of shifts."""
    return {name: attention_verdict([t if t[0] and level.get(t[0]) == name else (None, *t[1:]) for t in ticks]) for name in sorted(ATTENTION_LEVELS)}


def understanding_verdict(runs: Iterable[Mapping[str, Any]], shifts: Mapping[str, Shift], *, since: datetime) -> dict[str, Any]:
    """``runs``: every run that read its window, oldest first, a miss too: whether a version forms at all can depend on what was
    shown. A run counts when a spell crossed its line in its window and no earlier run had that one. After a miss the window stays
    open, so without that rule one spell would count in both halves. A miss did not cite it. A shown run in which no arousal event
    had a seat was not shown it after all: it is left out and counted as ``not_seated``. ``other_events_cited`` is how many other events a
    run of that half cited, on average. The spell has a seat before all others, so it can take one from them. This number is printed and
    judges nothing: one seat of 24 is too little to find in 40 runs."""
    from scipy.stats import fisher_exact

    arms: dict[str, list[tuple[bool, int]]] = {"shown": [], "held_back": []}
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
                    cited = set(r["cited"] or ())
                    arms[arm].append((bool(crossed & cited), len(cited - crossed)))
        if r["version"]:
            before = at
    judged = {k: v[:RUNS_AN_ARM] for k, v in arms.items()}
    first = {k: [it for it, _ in v] for k, v in judged.items()}
    counts: dict[str, Any] = {k: {"runs": len(v), "cited_it": sum(first[k]), "other_events_cited": round(sum(n for _, n in v) / len(v), 2) if v else None}
                              for k, v in judged.items()}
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


CONTESTS_SQL = ("SELECT json_build_object('at', generated_at, 'contest', projection_json->'frame'->'debug'->'world_first')::text "
                "FROM substrate_attention_broadcast_log ORDER BY generated_at")


def _named(sql: str, since: datetime, now: datetime) -> list[dict[str, Any]]:
    """One of the lane's own statements, unchanged, through the read door."""
    for name, value in ((":since", since), (":now", now)):
        sql = sql.replace(name, f"'{value.isoformat()}'::timestamptz")
    return [{**r, "at": datetime.fromisoformat(r["at"])} for r in query(f"SELECT row_to_json(x)::text FROM ({sql.strip()}) x")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["trace", "reactions", "attention", "understanding"])
    parser.add_argument("--since", type=datetime.fromisoformat, help="reactions, understanding: when that switch was turned on, with a zone")
    args = parser.parse_args()
    if args.since is not None and args.since.tzinfo is None:
        parser.error("--since needs a zone")
    if args.what == "trace":
        rows = query("SELECT json_build_object('at', generated_at, 'evidence', l->'provenance'->'world_evidence')::text "
                     "FROM substrate_attention_broadcast_log, jsonb_array_elements(projection_json->'frame'->'open_loops') l "
                     "WHERE l->'provenance'->'world_evidence'->>'kind' = 'reaction' AND l->>'id' = projection_json->>'selected_open_loop_id' "
                     "ORDER BY generated_at")
        out: Any = {"broadcast_log": reaction_wins(rows), "attention_rows": query(ROW_WINS_SQL)}
    elif args.what == "reactions":
        rows = query(CONTESTS_SQL)
        now = datetime.now(timezone.utc)
        since = min([now, *(datetime.fromisoformat(r["at"]) for r in rows[:1])]) - READ_BACK
        cited, replica = _named(CITED_SQL, since, now), _named(REPLICA_SQL, since, now)
        found = build_reactions([*cited_from_rows(cited), *replica_objections(replica)], unread=replies_unread(replica))
        thoughts = sorted({r.thought for r in found.found if re.fullmatch(r"[\w:.-]+", r.thought)})
        held_by = {r["id"]: r["by"] for r in query(
            "SELECT json_build_object('id', attended_id, 'by', array_agg(DISTINCT process))::text FROM substrate_attention_schema "
            f"WHERE attended_id = ANY(ARRAY[{', '.join(map(repr, thoughts))}]::text[]) AND created_at > '{since.isoformat()}'::timestamptz GROUP BY attended_id")}
        used_since = args.since or now - DAYS_ON * timedelta(days=1)
        winners = _named(USED_SQL, used_since, now)
        first_cite = next((datetime.fromisoformat(r["at"]) for r in query(
            f"SELECT row_to_json(x)::text FROM ({FIRST_CITE_SQL.replace(':since', chr(39) + used_since.isoformat() + chr(39) + '::timestamptz')}) x") if r["at"]), None)
        judged = reactions_verdict(winners, days=days_on(rows, used_since), now=now, first_cite=first_cite)
        out = {"switch_verdict": judged if args.since else {**judged, "verdict": "none: give --since, when the switch was turned on"},
               "last_8_days": funnel(cited, replica, since=now - READ_BACK), "all_read": funnel(cited, replica, since=since),
               "found": [{"at": r.at, "organ": r.organ, "reaction_ref": r.reaction_ref, "parent_ref": r.parent_ref, "thought": r.thought,
                          "the_thought_was_held_by": held_by.get(r.thought)} for r in found.found],
               "contests_from": rows[0]["at"] if rows else None, "contests_to": rows[-1]["at"] if rows else None,
               "replay": joint_replay(rows, list(shifts_by_event(_spell_rows(), now=now).values()), found)}
    elif args.what == "attention":
        rows = query(CONTESTS_SQL)
        shifts = shifts_by_event(_spell_rows(), now=datetime.now(timezone.utc))
        stored, replayed = stored_ticks(rows), replayed_ticks(rows, list(shifts.values()))
        # A log that stopped reads like a quiet week. So say how far it goes.
        out = {"oldest": rows[0]["at"] if rows else None, "newest": rows[-1]["at"] if rows else None,
               "stored": {**attention_verdict(stored), "by_level": by_level(stored, stored_levels(rows))},
               "replayed": {**attention_verdict(replayed), "by_level": by_level(replayed, {i: s.spell.level for i, s in shifts.items()})}}
    else:
        if args.since is None:
            parser.error("understanding needs --since")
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
