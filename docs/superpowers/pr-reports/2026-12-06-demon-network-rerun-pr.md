## Summary

- Re-ran the trained-network field demon preview on ~11 days of `heartbeat_seat_rollup_5m`.
- Written forecast gate (vs linear) PASSES; skill half-life vs best(clock, persistence) holds through k=6 only.
- MIP-vs-null gate FAILS (null means also negative). Still PREVIEW; no live wiring.
- Report corrected after Orion review: skill vs bits labels, n beside claims, per-organ bus-dominated win.

## Outcome moved

Compared with the 39 h Nov-25 preview (network lost to linear), the durable rollup flips the
vs-linear forecast result. Vs persistence the edge is smaller and dies by 60 min. Partition/Φ
readout is still not above chance.

## Current architecture

`born_machine.py` + `demon_network_replay.py` already on main (#3888/#3896).

## Architecture touched

None (evidence only).

## Files changed

- `docs/superpowers/evidence/2026-12-06-demon-network-rerun/{results.json,report.md,run.log}`
- `docs/superpowers/pr-reports/2026-12-06-demon-network-rerun-pr.md`

## Schema / bus / API changes

- none

## Env/config changes

- none

## Tests run

```text
.venv/bin/python scripts/demon_network_replay.py --out /tmp/demon-network-replay-2026-12-06 --seed 3296
exit 0 in 115 s
```

## Evals run

```text
The live read-only replay above.
```

## Docker/build/smoke checks

```text
None; docs only.
```

## Review findings fixed

- Finding: report called +0.051 “bits/row”; that number is the skill ratio. Fix: print skill and `bits_per_row` (+0.395 at k=1) separately.
- Finding: “beats linear everywhere” overstated the useful horizon. Fix: add vs best(clock, persistence); last P≥0.9 lag is k=6.
- Finding: n missing beside claims. Fix: scored_rows=585, lattice 895/436, n_null=20 stated next to gates.
- Finding: negative MIP and negative null. Fix: call the gate uninformative / FAIL, not a metaphysics “no integration”; 14d still required.
- Finding: possible low-entropy artifact. Fix: per-organ table — win is almost all bus (+0.43 bits); biometrics residual bins are not collapsed.
- Finding: holes vs scored span / 11d wording. Fix: scored 1790 is all rollup; dirty buckets outside; ~6.2d continuous inside ~11d table.
- Finding (r2): per-organ / k=12 claims not in results.json. Fix: add `per_organ_bits` for all four lags (+ `per_organ_bits.json`).
- Finding (r2): tangling in results but missing from report. Fix: report Tangling section summarizing `results.json.tangling`.
- Finding (r3): count_cv column mismatched load vs per_organ vs report. Fix: canonical = `load.count_cv` (full load span); regenerate report + per_organ from it.

## Restart required

```text
No restart required.
```

## Risks / concerns

- **Severity:** medium. **Concern:** scored span is ~6 days of continuous rollup inside an 11-day table; MIP still fails null. **Mitigation:** stay preview; re-run at 14+ days (#3886); no live consumer.
- **Issues opened:** none.
- **Issues updated:** #3296, #3886.

## PR link

(filled after open)
