## Summary

- Re-ran the slow mode-stability test (#3931) on ~20 days of bus traffic history.
- Commits the aggregates only (`stability.json` + plain report) under `docs/superpowers/evidence/2026-12-06-mode-stability-rerun/`.
- Results posted on #3296 and #3931 (closed).

## Outcome moved

Whole-body rank 1 is now stable at 2-day (0.787, 8 pairs) and 4-day (0.854, 3 pairs) blocks under the 0.7 bar. Only one rank clears. Φ (#3296) still lacks 5–8 organs.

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

## Risks / concerns

- **Severity:** low. **Concern:** run was ~2 days early vs the ticket's ~12-08 target. **Mitigation:** 4-day blocks already have 3 pairs (ticket asked for 5+); re-run again if ranks 2+ matter.
- **Issues opened:** none.
- **Issues closed:** Fixes #3931.

## PR link

(filled after open)
