## Summary

- Proposal-mode design for a real organ discriminator (cadence residual + stability/min + half-span + leave-one-out).
- Rank 1 remains NOT an organ; Φ keeps heartbeat seats until the gate passes.

## Outcome moved

Design artifact only. No runtime change.

## Current architecture

Mode stability + min clause already in `whole_body_structure.py` / replay; still insufficient alone (cadence base rate ~85%).

## Architecture touched

None (docs).

## Files changed

- `docs/superpowers/specs/2026-12-06-organ-discriminator-design.md`
- `docs/superpowers/pr-reports/2026-12-06-organ-discriminator-design-pr.md`

## Schema / bus / API changes

- none (proposed offline helpers only; no live schema in O1)

## Env/config changes

- none

## Tests run

```text
docs only

Evidence commands for the rev 3 facts (2026-12-09, read role orion_readonly):

python3 scripts/orion_sql_read.py "SELECT count(*) AS buckets, count(*) FILTER (WHERE n_active > 0) AS buckets_any_active, min(n_active) AS min_active, percentile_cont(0.05) WITHIN GROUP (ORDER BY n_active) AS p05, percentile_cont(0.5) WITHIN GROUP (ORDER BY n_active) AS p50, max(n_active) AS max_active FROM (SELECT (SELECT count(*) FROM jsonb_each_text(channel_counts::jsonb) e WHERE e.value::numeric > 0) AS n_active FROM bus_traffic_rollup_5m WHERE NOT partial AND bucket_start >= '2026-11-16T04:00:00Z' AND bucket_start < '2026-12-06T09:00:00Z') s"
-> 5711|5711|46|61|96|147

python3 scripts/orion_sql_read.py "SELECT min(bucket_start) AS first, max(bucket_start) AS last, count(*) AS n, count(*) FILTER (WHERE NOT partial) AS n_full, round(extract(epoch from max(bucket_start)-min(bucket_start))/86400.0,1) AS span_days FROM bus_traffic_rollup_5m"
-> 2026-11-13 04:00:00+00|2026-12-09 20:30:00+00|7636|7508|26.7

Stored r3 numbers: docs/superpowers/evidence/2026-12-06-mode-stability-rerun/stability.json
(whole_body.by_block_length, body_only.by_block_length, merged_copies, half_span_merge_rank1).
Publisher of three rank-1 channels: services/orion-equilibrium-service/app/service.py:905-906, :958.
```

## Evals run

```text
none
```

## Docker/build/smoke checks

```text
none
```

## Review findings fixed

- Finding: Check C said A′ **or** energy, while calling A′ the hard gate. Fix: A′ only; energy report-only.
- Finding: Acceptance 2 “can pass” was vacuous. Fix: hard assert `organ=True` on injected mode.
- Finding: Check D “rank r” ambiguous. Fix: same mode by loading match, not numerical rank.
- Finding: Check B k and intersection strength unset. Fix: top-4 names, intersection size ≥ 2.

Orion's second review (2026-12-09), fixed in rev 3 of the spec:

- Finding: the tick was a yes/no "any survivor published" flag. It is constant on live data, so check C did nothing. Fix: the tick is the shared level of all columns (missing question 5). Evidence: 5,711 of 5,711 buckets active.
- Finding: C could not show an effect, because nothing real passes A. Fix: planted clock and planted organ on the real r3 matrix, as hard assertions (acceptance check 3).
- Finding: after tick removal a mostly-tick channel would be rescaled to full strength. Fix: a column that keeps less than half its variance is dropped from the A′ fit; two dropped top-4 columns fail C.
- Finding: "residualize before PCA" would change every other replay number. Fix: the residualized fit is separate and lives only inside `organ_gate` (missing question 2).
- Finding: no way to say "could not measure". Fix: each check and each mode has three states; A, A′ and D are pinned to the 2d lane with 5 or more pairs.
- Finding: check D read numerical rank 1 and dropped one channel of a publisher family. Fix: anchored match to the reference mode, and the whole publisher family is dropped (missing question 6). Evidence: three of rank 1's top-4 channels come from `orion-equilibrium-service`.
- Finding: acceptance check 4 waited for 14 days that r3 already had (20.2). Fix: span rule stated, O1 runs both windows on its first day.
- Finding: missing question 1 allowed a Hub "candidate modes" label; acceptance said no consumer. Fix: no partial label anywhere; the verdict lives in committed evidence JSON keyed per rank.

## Restart required

```text
No restart required.
```

## Risks / concerns

- **Severity:** low. **Concern:** defaults on the six missing questions need Juniper OK before O1 code. **Mitigation:** proposal PR; no implementation until sign-off.
- **Severity:** low. **Concern:** what check C does to the real rank 1 is UNVERIFIED until O1 runs; the spec makes an inert result read "not measurable". **Mitigation:** acceptance checks 3 and 4.
- **Issues opened:** issue #4927 (Juniper's yes on the six defaults, needs-juniper); issue #4926 (leave-one-out never drops a merged column, bug).
- **Issues updated:** issue #4021 (Hub attached the first commit's spec text on a later round).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4519
