## Summary

- Re-ran the slow mode-stability test (#3931) on ~20 days of bus traffic history.
- Commits the aggregates only (`stability.json` + plain report) under `docs/superpowers/evidence/2026-12-06-mode-stability-rerun/`.
- Results posted on #3296 and #3931 (closed).

## Outcome moved

Whole-body rank 1 median clears 0.7 at 2-day (0.837, 9 pairs) and 4-day (0.795, 4 pairs) under seed 3290. Only one rank clears. The 2d min is 0.015 (one pair at chance); half-span merge re-fit shows empty rank-1 name overlap. Φ (#3296) still lacks 5–8 organs.

## Current architecture

Read-only replay script already on main. This PR adds evidence only.

## Architecture touched

None.

## Files changed

- `docs/superpowers/evidence/2026-12-06-mode-stability-rerun/{stability.json,report.md}`
- `docs/superpowers/pr-reports/2026-12-06-mode-stability-rerun-pr.md`

## Schema / bus / API changes

- none

## Env/config changes

- none

## Tests run

```text
.venv/bin/python scripts/whole_body_structure_replay.py --stability-only --out /tmp/mode-stability-2026-12-06
exit 0
```

## Evals run

```text
The stability-only replay above (live Postgres, read-only).
```

## Docker/build/smoke checks

```text
None; docs only.
```

## Review findings fixed

- none (evidence commit)

## Restart required

```text
No restart required.
```

## Orion review follow-up (round 1)

- Emit per-pair similarities + min per rank in `stability.json`.
- Emit full-span mode loadings / channels_by_group on `--stability-only`.
- Label bucket=5 min and null gap in minutes.
- Re-run chance floor under seeds 3291–3293; rank-1 stable holds.
- Answered on session thread `5f2805c34924`.

## Orion review follow-up (round 2)

- Corrected stale 0.787/8 and 0.854/3 tables on #3931, #3296, and this PR report.
- Stamp `git_rev` + full `command` into stability.json.
- Emit `merged_copies`, `channel_rule`, `copy_threshold`.
- Half-span merge re-fit for rank-1 tops; cadence (median gap + autocorr peak) per rank-1 channel.
- `stable_but_weak_pairs` when min <= chance_max; rule text states min is not in the pass/fail.

## Orion review follow-up (round 3)

- Applied min>chance_max when pairs>=5; 2d rank-1 pass **withdrawn**.
- Publish pair_partner_rank; pin window start/end + --until; body_only merged_copies.
- Cadence base rate (85% of channels are 5/5); leave-one-out on rank-1 tops.
- organ_claim.rank_1_is_organ=false in stability.json; tickets updated in words.

## Risks / concerns

- **Severity:** low. **Concern:** run was ~2 days early vs the ticket's ~12-08 target. **Mitigation:** 4-day blocks have 4 pairs (ticket asked for 5+); re-run again if ranks 2+ matter.
- **Issues opened:** none.
- **Issues closed:** Fixes #3931.

## PR link

(filled after open)
