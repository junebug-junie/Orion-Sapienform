# Mode-stability canonical run r3 (Orion PR #4470 round 3)

**Claim in words: rank 1 is NOT an organ.**

Canonical: `2026-12-06-mode-stability-r3`
- `window.start`=2026-11-16T04:00:00+00:00
- `window.end`=2026-12-06T08:55:00+00:00
- `--until`=2026-12-06T09:00:00+00:00 `--days`=30 `--seed`=3290
- `git_rev`=9261b0c4d804f59a3da65e47b76c510c92215516
- `command`=scripts/whole_body_structure_replay.py --stability-only --out /tmp/mode-stability-r3 --seed 3290 --until 2026-12-06T09:00:00+00:00

## Headline (min clause applied)

| Block | Pairs | Rank1 median | Rank1 min | Chance max | stable_ranks | withdrawn |
|---|---|---|---|---|---|---|
| 2d | 9 | 0.838 | 0.016 | 0.36 | [] | [{'rank': 1, 'median': 0.838, 'min': 0.016, 'chance_max': 0.36, 'reason': 'min_clause_pairs_ge_5'}] |
| 4d | 4 | 0.795 | 0.684 | 0.464 | [1] | [] |

2d pass **withdrawn** by min clause (pairs≥5, min 0.016 ≤ chance_max 0.36).
4d still prints stable=[1] but only 4 pairs (below ticket 5+); not treated as an organ given half-span/cadence.

Rank-1 pair partner ranks at 2d (which cur rank matched ref rank 1): [8, 1, 1, 2, 4, 1, 1, 1, 1]

## Cadence base rate

47/55 channels (0.855) have median_gap=5 min. So 5/5 on rank 1 is normal for survivors, not a rare discriminator.

## Leave-one-out

See `leave_one_out_rank1` in JSON. Dropping any one rank-1 channel: 2d stays withdrawn; 4d still median-stable with 4 pairs.

## Organ claim

Rank 1 is NOT an organ. Median can clear 0.7, but with pairs>=5 the min clause withdraws the 2d pass; half-span merge re-fit has empty rank-1 name overlap; top loadings share a 5-minute cadence that is common across channels. Φ (#3296) keeps using the 5 heartbeat seats as preview organs, not this mode.
