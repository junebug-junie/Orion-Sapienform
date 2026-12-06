## Summary

- Re-ran the trained-network field demon preview on ~11 days of `heartbeat_seat_rollup_5m`.
- Forecast gate PASSES (network beats linear at every lag, P(real)=1.00 at k=1).
- MIP-vs-null gate FAILS. Still PREVIEW; no live wiring.

## Outcome moved

Compared with the 39 h Nov-25 preview (network lost to linear), the durable rollup flips the
forecast result. Partition/Φ readout is still not above chance.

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

- none (evidence)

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
