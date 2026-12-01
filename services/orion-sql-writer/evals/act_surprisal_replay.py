"""Act surprisal replay (shared bet primitives Patch B, docs/superpowers/specs/2026-11-25-shared-bet-primitives-design.md
Primitive 3, acceptance 3 and 4).

Question: once close_act writes surprise_nats = -ln q(y) (q = the p the act stated at open, floored at 0.01) instead
of the posterior KL, what does act surprise look like? Replays every graded act close of the last N days through the
same function close_act uses (orion.grammar.act_ledger.act_surprise_nats with ACT_SURPRISE = "surprisal") and reports:

  over_ln10    closes at or above Prime hunger's bar s >= ln 10 (stated chance of what happened <= 10 %), split
               into misses and hits; Prime's own thought act (prime.infer) is listed apart, hunger never reads it
  over_ln2     closes with s >= ln 2 and the families they come from (acceptance 3a: >= 1 % from >= 3 families)
  families     per actor.verb: n, hits, mean surprisal, mean old KL, and for n >= 30 the mean excess (s - H) with its
               standard error (acceptance 3b: within 2 SE of 0 reads calibrated, above reads stale or wrong)

A graded close is one with an outcome row (close_act writes substrate_action_outcomes only for a graded close: void,
unobservable and not_graded closes have none), a stated p and a 0/1 outcome. An unreported close (the clock closed it
because nobody reported an outcome: orion.grammar.act_ledger.outcome_unreported) keeps its KL in close_act, so it is
counted in ``expired_kept_kl`` and in its family's calibration, never over a bar. A close whose producer said the act
could not run (ActOutcomeV1.ran False, #4125) keeps its KL the same way and is counted in ``not_run_kept_kl``. Rows
closed before producers sent ``ran`` are given the value the producer would send today (``replay_ran``): that
reconstruction reads the producer's own fixed note shape and lives only in this eval, never in a producer. Read-only.

Run:
  PYTHONPATH=. python services/orion-sql-writer/evals/act_surprisal_replay.py            # bundled fixture
  PYTHONPATH=. python services/orion-sql-writer/evals/act_surprisal_replay.py --live --days 7
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.grammar.act_ledger import ACT_SURPRISE_Q_FLOOR, outcome_unreported  # noqa: E402
from orion.prediction.surprisal import bernoulli_entropy, bet_terms, outcome_surprisal  # noqa: E402

LN10 = math.log(10.0)
LN2 = math.log(2.0)
MIN_FAMILY_N = 30

LIVE_SQL = """
SELECT coalesce(json_agg(json_build_object('actor', actor, 'verb', verb, 'predicted', predicted,
  'value', outcome_value, 'kl', surprise_nats, 'kind', to_jsonb(grammar_acts) ->> 'surprise_kind',
  'source', outcome_source, 'signal', signal_id, 'note', outcome_note,
  'ran', (SELECT ge.event_json -> 'act' -> 'outcome' -> 'ran' FROM grammar_events ge
          WHERE ge.event_id = grammar_acts.close_event_id LIMIT 1))), '[]')
FROM grammar_acts
WHERE closed_at > now() - make_interval(days => {days}) AND outcome_row_id IS NOT NULL
  AND predicted IS NOT NULL AND outcome_value IN (0, 1)"""


# What the producers send as ran=False today (#4125), restated for rows closed before they sent it. Each producer
# writes its note from the same structured state it now reads (services/orion-hub/scripts/retro_watch.py _seated's
# no-seat branch; services/orion-durable-runs/app/run_acts.py run_could_not_run on status, last_error and attempt).
# Old rows say HarnessStepFailed where the producer now raises HarnessTurnNotRun; that subclass is picked when the
# runner's turn error code (TURN_NOT_RUN_ERRORS in harness_step.py) ends the message. A "workflow_deadline" row is
# left unsaid: the producer needs the run's attempt count, which the old close does not carry.
_DURABLE_NOT_RUN_CLASSES = ("HarnessTurnNotRun", "RpcNoListener", "RpcPublishedToNobody", "LeaseUnavailable")
_TURN_NOT_RUN_CODES = (":no_bus", ":rpc:RpcNoListener", ":rpc:RpcPublishedToNobody")
_RETRY_SKIPPED = "retry_skipped_insufficient_time: "


def replay_ran(row: dict[str, Any]) -> bool | None:
    """The row's ran: what the close event said, else what its producer would say today; None = not said."""
    if row.get("ran") is not None:
        return bool(row["ran"])
    if str(row.get("source") or "") != "producer":
        return None
    note = str(row.get("note") or "")
    if row.get("actor") == "hub.retro_watch" and note.startswith("look no_seat:"):
        return False
    if str(row.get("actor") or "").startswith("durable."):
        status, _, error = note.partition(": ")
        if status == "cancelled" and not error:
            return False
        if status == "failed":
            error = error[len(_RETRY_SKIPPED):] if error.startswith(_RETRY_SKIPPED) else error
            cls, _, rest = error.partition(": ")
            if cls in _DURABLE_NOT_RUN_CLASSES:
                return False
            if (cls == "HarnessStepFailed" and rest.startswith("harness_step_failed:")
                    and rest.endswith(_TURN_NOT_RUN_CODES)):
                return False
    return None


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    fam: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "hits": 0, "s": [], "kl": [], "excess": [], "var": []})
    over10 = {"misses": 0, "hits": 0, "own_thought": 0, "families": defaultdict(int)}
    expired_kl = 0  # unreported closes (outcome_unreported): close_act keeps their KL, so no surprisal, no bar
    not_run_kl = 0  # closes whose act could not run (ran False, #4125): KL too
    not_run_fams: dict[str, int] = defaultdict(int)
    over2_n = 0
    over2_fams: set[str] = set()
    n = 0
    for r in rows:
        hit = float(r["value"]) >= 1.0
        p = float(r["predicted"])
        s = outcome_surprisal(p, hit, ACT_SURPRISE_Q_FLOOR)
        key = f"{r['actor']}.{r['verb']}"
        f = fam[key]
        f["n"] += 1
        f["hits"] += int(hit)
        f["s"].append(s)
        # surprise_nats is the old KL only on a row written before Patch B (surprise_kind absent or 'kl').
        if r.get("kl") is not None and r.get("kind") != "surprisal":
            f["kl"].append(float(r["kl"]))
        f["excess"].append(s - bernoulli_entropy(min(1.0, max(0.0, p))))
        # calm_var clips p to [0.01, 0.99] (logit is infinite at 0 / 1); s uses the one-sided floor. They differ only
        # for p outside that range, where the calm variance is near 0 either way.
        f["var"].append(bet_terms(p, hit, ACT_SURPRISE_Q_FLOOR).calm_var)
        n += 1
        if outcome_unreported(str(r.get("source") or ""), r.get("signal")):
            expired_kl += 1
            continue
        if replay_ran(r) is False:
            not_run_kl += 1
            not_run_fams[key] += 1
            continue
        if s >= LN2:
            over2_n += 1
            over2_fams.add(key)
        if s >= LN10:
            if key == "prime.infer":
                over10["own_thought"] += 1
            elif hit:
                over10["hits"] += 1
            else:
                over10["misses"] += 1
            over10["families"][key] += 1
    families = {}
    for key, f in sorted(fam.items(), key=lambda kv: -kv[1]["n"]):
        out = {"n": f["n"], "hits": f["hits"], "mean_s": round(sum(f["s"]) / f["n"], 4),
               "mean_kl": round(sum(f["kl"]) / len(f["kl"]), 4) if f["kl"] else None}
        if f["n"] >= MIN_FAMILY_N:
            # The SE is the calm one: under calibration each bet's excess has mean 0 and variance q(1-q)logit(q)^2
            # (orion.prediction.surprisal.bet_terms), so mean excess / SE is the fold's z. A sample SE would read an
            # all-hit family as wildly miscalibrated just because its excess never varies.
            m = sum(f["excess"]) / f["n"]
            se = math.sqrt(sum(f["var"])) / f["n"]
            out["mean_excess"] = round(m, 4)
            out["excess_se"] = round(se, 4)
            out["reads"] = "calibrated" if abs(m) <= max(2 * se, 1e-9) else ("stale_or_wrong" if m > 0 else "underconfident")
        families[key] = out
    return {
        "graded": n,
        "expired_kept_kl": expired_kl,
        "not_run_kept_kl": {"n": not_run_kl, "families": dict(not_run_fams)},
        "over_ln10": {**over10, "families": dict(over10["families"])},
        "over_ln2": {"n": over2_n, "share": round(over2_n / n, 4) if n else None, "families": len(over2_fams)},
        "families": families,
    }


def live_rows(days: int) -> list[dict[str, Any]]:
    sql = LIVE_SQL.format(days=int(days))
    raw = subprocess.run(
        ["docker", "exec", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney", "-Atc",
         "SET default_transaction_read_only = on; " + sql],
        check=True, capture_output=True, text=True).stdout
    return json.loads(raw.strip().splitlines()[-1])


FIXTURE = [
    {"actor": "actions.journal", "verb": "make", "predicted": 0.7, "value": 1, "kl": 0.001},
    {"actor": "hub.retro_watch", "verb": "look", "predicted": 0.95, "value": 0, "kl": 0.02},
    {"actor": "prime", "verb": "predict", "predicted": 0.12, "value": 1, "kl": 0.05},
    {"actor": "prime", "verb": "infer", "predicted": 0.97, "value": 0, "kl": 0.01},
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args(argv)
    rows = live_rows(args.days) if args.live else FIXTURE
    print(json.dumps(summarize(rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
