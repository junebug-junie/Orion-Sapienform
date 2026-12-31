"""B0 replay (shared bet primitives, docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md, acceptance 4a):
how many surprise needs per week Prime's hunger would see once act surprise is -ln p(outcome) (Patch B), under the
B0 rule: outcome surprisals only, one bar s >= ln 10, at most HUNGER_SURPRISES_CAP per read, picked by
orion.prime.hunger.pick_surprises (each kind's top row first, then by s). Read-only.

Inputs (live pull, read-only SQL through ``docker exec orion-athena-sql-db``):

* every graded act close (grammar_acts: ``predicted`` stated at open, ``outcome_value`` 0 or 1, and an outcome row,
  ``outcome_row_id``, which close_act writes only for a graded close: void, unobservable and not_graded closes have
  none). Simulated surprise: s = -ln max(q(y), 0.01), q(1) = predicted, q(0) = 1 - predicted (Patch B's rule).
  Each close is the experience kinds it becomes in the now: always ``action_outcome`` (substrate_action_outcomes,
  act:<verb>), plus ``reading_turn`` (hub.world_pulse_read look) or ``intention_close`` (prime make intention:*).
  A close whose act could not run (ActOutcomeV1.ran False, #4125; old closes via the eval-only replay_ran) keeps its
  KL and is skipped, counted in ``not_run_kept_kl``.
  Prime's own kinds (prime_thought) are skipped, as the endpoint does (config/integration/organs.yaml), and so is
  Prime's own thought act's action_outcome row (orion.prime.hunger.is_own_thought_act).
* every ``prediction_surprise`` event with its stored surprise_nats (already an outcome surprisal).

Not modelled: cites. A cited row leaves hunger, so these counts are an upper bound. Live, 1 of 1,489
action_outcome events was cited in 7 days (spec, Orion round 2 question 3).

Hunger is read every READ_EVERY (the Prime loop reads it about that often) over the last 24 h. A row is a
**candidate** when some read picks it; it counts in the week it happened. Reported per ISO week (Monday 00:00Z): candidates by kind and by act
family (actor.verb), rows over the bar before the cap, and reads where the cap was full.

Check (structural, exit 1 on failure): every row over the bar is picked at some read within its 24 h lookback,
unless every read that saw it had a full cap (acceptance 4b's join, replayed). When a window holds at most the cap,
pick_surprises returns all of it, so this check can only fail on a full-cap read; the information is in the lifetime
counts printed beside it: over-bar rows that reached hunger at least once vs. rows that died unseen behind a full cap.
``wakes`` replays wakes, not reach (simulate_wakes): an upper bound on how many thoughts these surprises start a day.

Run: ``PYTHONPATH=. python orion/prime/evals/run_prime_hunger_surprisal_replay.py --weeks 5``
"""

from __future__ import annotations

import argparse
import bisect
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from orion.grammar.evals.act_replay_ran import RAN_JSON_SQL, replay_ran
from orion.prediction.surprisal import OUTCOME_Q_FLOOR, outcome_surprisal
from orion.prime.hunger import (
    DAILY_BUDGET,
    SURPRISE_BAR_FLOOR,
    SURPRISE_BAR_NATS,
    is_held_output_used_act,
    is_own_pursuit_act,
    is_own_thought_act,
    pick_surprises,
)
from orion.schemas.temporal_self import HUNGER_SURPRISES_CAP

Q_FLOOR = OUTCOME_Q_FLOOR  # Patch B: q floored at 0.01, so one miss is at most 4.6 nats
LOOKBACK = timedelta(hours=24)  # services/orion-durable-runs/app/main.py HUNGER_SURPRISE_LOOKBACK_HOURS
READ_EVERY = timedelta(minutes=5)
OWN_KINDS = frozenset({"prime_thought"})  # organs.yaml: prime's temporal_sources

ACTS_SQL = """
SELECT coalesce(json_agg(json_build_object('act_id', act_id, 'actor', actor, 'verb', verb, 'object_ref', object_ref,
  'at', closed_at, 'predicted', predicted, 'value', outcome_value, 'source', outcome_source, 'signal', signal_id,
  'note', outcome_note, %(ran_json)s) ORDER BY closed_at), '[]')
FROM grammar_acts
WHERE closed_at > %(lo)s AND closed_at <= %(hi)s AND predicted IS NOT NULL AND outcome_row_id IS NOT NULL
  AND outcome_value IN (0, 1)
  -- Patch B (Orion's review of #4103, question 6): an unreported close keeps its KL, so hunger never reads it
  -- (orion.grammar.act_ledger.outcome_unreported: expired on any signal but output_used).
  AND NOT (outcome_source = 'expired' AND signal_id IS DISTINCT FROM 'output_used')"""
FORECASTS_SQL = """
SELECT coalesce(json_agg(json_build_object('event_id', event_id, 'at', occurred_at, 's', surprise_nats)
  ORDER BY occurred_at), '[]')
FROM temporal_self_event
WHERE source_kind = 'prediction_surprise' AND surprise_nats IS NOT NULL
  AND occurred_at > %(lo)s AND occurred_at <= %(hi)s"""


def act_surprisal(predicted: float, value: float) -> float:
    """Patch B's act surprise: -ln q(y), q = the p the act stated at open, floored at Q_FLOOR."""
    return outcome_surprisal(predicted, float(value) >= 1.0, Q_FLOOR)


def act_kinds(actor: str, verb: str, object_ref: str) -> list[str]:
    """The now's experience kinds one graded act close becomes (orion/temporal_self/sources.py)."""
    kinds = ["action_outcome"]
    if actor == "hub.world_pulse_read" and verb == "look":
        kinds.append("reading_turn")
    elif actor == "prime" and verb == "make" and str(object_ref or "").startswith("intention:"):
        kinds.append("intention_close")
    elif actor == "prime" and verb == "infer":
        kinds.append("prime_thought")
    return kinds


def _t(s: Any) -> datetime:
    t = s if isinstance(s, datetime) else datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def could_not_run(a: dict) -> bool:
    """Patch B (#4125): a close whose act could not run keeps its KL, so hunger never reads it. Old closes get the
    value their producer would send today (orion.grammar.evals.act_replay_ran.replay_ran, eval-only). Orion's review
    of #4103, round 2, question 2: without this the replay counted the seat-burst rows hunger will skip."""
    return replay_ran(a) is False


def rows_from(acts: Iterable[dict], forecasts: Iterable[dict]) -> list[dict]:
    """Every experience row hunger could read, with s; own kinds and could-not-run closes dropped."""
    out = []
    for a in acts:
        if could_not_run(a):
            continue
        s = act_surprisal(a["predicted"], a["value"])
        for kind in act_kinds(a["actor"], a["verb"], a.get("object_ref") or ""):
            row = {"dispatch_kind": f"act:{a['verb']}", "target_id": a["actor"]}
            if kind in OWN_KINDS or is_own_thought_act(kind, row) or is_own_pursuit_act(kind, row):
                continue
            if is_held_output_used_act(kind, {"signal_id": a.get("signal")}):
                continue  # held out until Patch 3's citing-organ gate (orion/prime/hunger.py HUNGER_HELD_OUTPUT_USED)
            out.append({"event_id": f"{kind}:{a['act_id']}", "source_kind": kind, "occurred_at": _t(a["at"]),
                        "surprise_nats": s, "family": f"{a['actor']}.{a['verb']}"})
    for f in forecasts:
        out.append({"event_id": f["event_id"], "source_kind": "prediction_surprise", "occurred_at": _t(f["at"]),
                    "surprise_nats": float(f["s"]), "family": "prediction_surprise"})
    return sorted(out, key=lambda r: r["occurred_at"])


def simulate(rows: list[dict], start: datetime, end: datetime, *, cap: int = HUNGER_SURPRISES_CAP,
             every: timedelta = READ_EVERY) -> dict[str, Any]:
    """Hunger reads in [start, end]: per read, rows over the bar in (read - 24 h, read], picked by pick_surprises."""
    over = [r for r in rows if r["surprise_nats"] >= SURPRISE_BAR_FLOOR]
    times = [r["occurred_at"] for r in over]
    first_pick: dict[str, datetime] = {}
    seen_full_only: dict[str, bool] = {}
    full_reads = reads = 0
    # Orion's review of #4103, question 2: full-cap reads where one act family holds every place.
    one_family_full: Counter = Counter()
    now = start
    while now <= end:
        lo_i, hi_i = bisect.bisect_right(times, now - LOOKBACK), bisect.bisect_right(times, now)
        window = over[lo_i:hi_i]
        picked = pick_surprises(window, cap)
        full = len(window) > cap
        reads += 1
        full_reads += full
        fams = {r.get("family") for r in picked}
        if full and len(fams) == 1:
            one_family_full[next(iter(fams))] += 1
        ids = {r["event_id"] for r in picked}
        for r in window:
            if r["occurred_at"] <= start:
                continue  # before the window: only there so the first reads see a full 24 h
            if r["event_id"] in ids:
                first_pick.setdefault(r["event_id"], now)
            seen_full_only[r["event_id"]] = seen_full_only.get(r["event_id"], True) and full
        now += every
    in_range = [r for r in over if start < r["occurred_at"] <= end and r["event_id"] in seen_full_only]
    missed = [r["event_id"] for r in in_range if r["event_id"] not in first_pick and not seen_full_only[r["event_id"]]]
    # Lifetime reach (Orion's review of #4086, question 5): an over-bar row either reached hunger at some read in its
    # 24 h lookback, or died unseen (every read that saw it had a full cap and picked others).
    died_unseen = [r["event_id"] for r in in_range if r["event_id"] not in first_pick]
    return {"over": in_range, "first_pick": first_pick, "reads": reads, "full_reads": full_reads, "missed": missed,
            "died_unseen": died_unseen, "one_family_full": dict(one_family_full.most_common())}


def simulate_wakes(rows: list[dict], start: datetime, end: datetime, *, cap: int = HUNGER_SURPRISES_CAP,
                   every: timedelta = READ_EVERY, budget: int = DAILY_BUDGET) -> list[tuple[datetime, dict]]:
    """Wakes, not reach (Orion's review of #4086, question 4): at each read the strongest picked row that has not
    woken Prime yet wakes it (drive 1 - e^-s is 0.90-0.99 over the bar, so every candidate clears THRESHOLD on first
    sight; guard 5 lets each row wake once), while fewer than ``budget`` thoughts started in the last 24 h. One wake
    per read (the read interval equals PRIME_REFRACTORY_SEC, 300 s live). Upper bound: no other need competes for
    the budget, no cite removes a row, and guard 1's halving after a thought that changed nothing is not modelled."""
    over = [r for r in rows if r["surprise_nats"] >= SURPRISE_BAR_FLOOR]
    times = [r["occurred_at"] for r in over]
    woke: set[str] = set()
    wakes: list[tuple[datetime, dict]] = []
    now = start
    while now <= end:
        lo_i, hi_i = bisect.bisect_right(times, now - LOOKBACK), bisect.bisect_right(times, now)
        if sum(1 for t, _ in wakes if now - t < LOOKBACK) < budget:
            for r in pick_surprises(over[lo_i:hi_i], cap):
                if r["event_id"] not in woke and r["occurred_at"] > start:
                    woke.add(r["event_id"])
                    wakes.append((now, r))
                    break
        now += every
    return wakes


def wake_report(wakes: list[tuple[datetime, dict]], start: datetime, end: datetime,
                budget: int = DAILY_BUDGET) -> dict[str, Any]:
    """Wakes per UTC day: the mean, the share of the daily thought budget, the busiest days and their families."""
    days = max((end - start).days, 1)
    by_day: Counter = Counter(t.date().isoformat() for t, _ in wakes)
    fam_by_day: dict[str, Counter] = defaultdict(Counter)
    for t, r in wakes:
        fam_by_day[t.date().isoformat()][r["family"]] += 1
    return {"wakes": len(wakes), "per_day_mean": round(len(wakes) / days, 2),
            "share_of_budget": round(len(wakes) / (budget * days), 3),
            "days_with_a_wake": len(by_day), "days_at_half_budget_or_more": sum(1 for v in by_day.values()
                                                                               if v >= budget / 2),
            "busiest_days": [{"day": d, "wakes": n, "families": dict(fam_by_day[d].most_common(3))}
                             for d, n in by_day.most_common(3)]}


def week_of(t: datetime) -> str:
    monday = (t - timedelta(days=t.weekday())).date()
    return monday.isoformat()


def report(rows: list[dict], result: dict[str, Any]) -> dict[str, Any]:
    by_id = {r["event_id"]: r for r in rows}
    weeks: dict[str, dict[str, Any]] = defaultdict(lambda: {"candidates": 0, "by_kind": Counter(),
                                                            "by_family": Counter(), "over_bar": 0})
    for r in result["over"]:
        weeks[week_of(r["occurred_at"])]["over_bar"] += 1
    for eid in result["first_pick"]:
        r, w = by_id[eid], weeks[week_of(by_id[eid]["occurred_at"])]
        w["candidates"] += 1
        w["by_kind"][r["source_kind"]] += 1
        if r["source_kind"] != "prediction_surprise":
            w["by_family"][r["family"]] += 1
    return {k: {"candidates": v["candidates"], "over_bar": v["over_bar"], "by_kind": dict(v["by_kind"]),
                "by_family": dict(v["by_family"].most_common(8))} for k, v in sorted(weeks.items())}


def _psql(sql: str) -> Any:
    out = subprocess.run(["docker", "exec", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney",
                          "-Atc", f"SET default_transaction_read_only = on; {sql}"],
                         capture_output=True, text=True, check=True, timeout=300)
    text = out.stdout.strip()
    return json.loads(text[len("SET"):].strip() if text.startswith("SET") else text)


def pull(lo: datetime, hi: datetime) -> tuple[list[dict], list[dict]]:
    sub = lambda sql: (sql.replace("%(lo)s", f"'{lo.isoformat()}'").replace("%(hi)s", f"'{hi.isoformat()}'")
                       .replace("%(ran_json)s", RAN_JSON_SQL))
    return _psql(sub(ACTS_SQL)), _psql(sub(FORECASTS_SQL))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=5, help="whole ISO weeks before the current one")
    a = ap.parse_args(argv)
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    end = today - timedelta(days=today.weekday())  # this Monday 00:00Z: whole weeks only
    start = end - timedelta(weeks=a.weeks)
    acts, forecasts = pull(start - LOOKBACK, end)
    rows = rows_from(acts, forecasts)
    result = simulate(rows, start, end)
    weeks = report(rows, result)
    by_fam = {r["event_id"]: r["family"] for r in rows}
    wakes = wake_report(simulate_wakes(rows, start, end), start, end)
    counts = [w["candidates"] for w in weeks.values()]
    # Orion's review of #4103, question 9: act volume moves week to week (retro play alone went 5 -> 494 graded closes
    # between the weeks of 11-16 and 11-23), so the count is also given per 1,000 graded closes that week.
    closes = Counter(week_of(_t(a["at"])) for a in acts if start < _t(a["at"]) <= end)
    per_1000 = {k: round(1000.0 * w["candidates"] / closes[k], 2) if closes.get(k) else None for k, w in weeks.items()}
    print(json.dumps({"window": [start.isoformat(), end.isoformat()], "bar_nats": round(SURPRISE_BAR_NATS, 4),
                      "cap": HUNGER_SURPRISES_CAP, "graded_act_closes": len(acts),
                      "not_run_kept_kl": sum(1 for a in acts if start < _t(a["at"]) <= end and could_not_run(a)),
                      "forecast_rows": len(forecasts), "reads": result["reads"], "reads_cap_full": result["full_reads"],
                      "over_bar_rows": len(result["over"]), "reached_hunger_once": len(result["first_pick"]),
                      "died_unseen": len(result["died_unseen"]),
                      "died_unseen_by_family": dict(Counter(by_fam[e] for e in result["died_unseen"]).most_common()),
                      "reads_cap_full_one_family": result["one_family_full"],
                      "candidates_per_week": counts, "graded_closes_per_week": dict(sorted(closes.items())),
                      "candidates_per_1000_closes": per_1000, "weeks": weeks, "wakes": wakes}, indent=1))
    ok = not result["missed"]
    print(f"{'PASS' if ok else 'FAIL'} every_over_bar_row_reaches_hunger: missed={len(result['missed'])} "
          f"(reads with a full cap: {result['full_reads']} of {result['reads']}; lifetime: "
          f"{len(result['first_pick'])} of {len(result['over'])} over-bar rows reached hunger at least once, "
          f"{len(result['died_unseen'])} died unseen behind a full cap)")
    print(f"wakes: {wakes['per_day_mean']}/day, {wakes['share_of_budget']:.1%} of the {DAILY_BUDGET}/day budget; "
          f"busiest day {wakes['busiest_days'][0] if wakes['busiest_days'] else None}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
