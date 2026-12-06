# Mode-stability re-run — Orion round-2 enrichment (2026-12-06)

`git_rev` at run: `9cb5fd32d8a7bd1f131e4b6f3f0a5d741e7afdc8`
`command`: `scripts/whole_body_structure_replay.py --stability-only --out /tmp/mode-stability-r2b --seed 3290`

## Corrected headline (replaces 0.787/8 and 0.854/3)

| Block | Pairs | Rank1 median | Rank1 min | Chance max r1 | Stable | Weak pairs |
|---|---|---|---|---|---|---|
| 2d | 9 | 0.837 | 0.015 | 0.401 | [1] | [{'rank': 1, 'min': 0.015, 'chance_max': 0.401, 'note': "weakest pair at or below this rank's chance ceiling"}] |
| 4d | 4 | 0.795 | 0.684 | 0.464 | [1] | [] |

4d still below the ticket's 5+ pair ask.

## Rank 1 composition + cadence

{'rank': 1, 'share': 0.1434, 'top_channels': ['bus:orion:spark:signal(+0.33)', 'bus:orion:system:health(+0.33)', 'bus:orion:metacognition:tick(+0.32)', 'bus:orion:equilibrium:snapshot(+0.31)']}

Cadence (all four top channels): median gap 5 min, autocorr peak 5 min — same clock. Live check asked for: this JSON field `rank1_channel_cadence`. Reading: one cadence counted four times is still open; do not treat as coupled organs without a further gate.

## Half-span merge re-fit

Overlap of rank-1 top names: (empty)
- first half: ['bus:orion:system:health(+0.32)', 'bus:orion:metacognition:tick(+0.32)', 'bus:orion:equilibrium:snapshot(+0.31)', 'bus:orion:biometrics:cluster(+1 copies)(+0.31)']
- second half: ['bus:orion:gpu_pool:event(+1 copies)(+0.39)', 'bus:orion:embedding:generate(+2 copies)(+0.38)', 'bus:orion:spark:introspect:candidate(+0.36)', 'bus:orion:gpu_pool:lease:request(+1 copies)(+0.30)']

Full-span merge identity does **not** survive a half-span re-fit.

## Merge provenance

`merged_copies` / `channel_rule` / `copy_threshold=0.95` are in stability.json (10 merged groups).

## Pass rule

`stable_ranks` still uses median only. At 2d, rank 1 is stable=[1] while min=0.015 ≤ chance_max=0.401 (`stable_but_weak_pairs`). Recommendation: once pairs ≥ 5, add a minimum clause (e.g. min > chance_max, or min ≥ 0.5) before calling an organ settled. Not applied in this PR without Juniper.
