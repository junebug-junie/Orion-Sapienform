# Mode-stability re-run (#3931) — 2026-12-06 (enriched for Orion review on PR #4470)

Command: `scripts/whole_body_structure_replay.py --stability-only --seed 3290`.
Numbers: `stability.json` (now includes per-pair matches, mins, loadings, seed sensitivity).

## Answers Orion asked

1. **Per-pair / min / pair count.** Committed. Whole-body 4d now has **4 pairs** (was 3 earlier today; history grew). Closing #3931 still stands as "re-run performed"; the 4d claim is **weaker than the ticket's 5+ pair ask**. The stronger claim is 2d (9 pairs). Rank-1 4d pair matches: [0.885, 0.853, 0.636, 0.705] (median 0.779, min 0.636).
2. **What rank 1 is.** Full-span loadings in `stability.json`. Rank 1 share 0.1409: bus:orion:spark:signal(+0.33), bus:orion:system:health(+0.33), bus:orion:metacognition:tick(+0.32), bus:orion:equilibrium:snapshot(+0.31). Groups: {'body': 18, 'mind': 37, 'world': 1}. Cooling is **not** in the top loadings (world has 1 channel in the selected set; rank 1 is bus spark/health/metacognition/equilibrium).
3. **Null leak direction.** A bucket is **5 minutes** (`bucket_minutes=5`). `null_min_gap_buckets` is in those 5-min rows; also emitted as `null_min_gap_minutes`. At 4d the closest two channels in a null copy are 42 buckets = 210 min. Overlap makes the chance floor **conservative** (harder to beat → fewer false "stable" calls). The opposite risk (real adjacent blocks share drift the null cannot) would make real medians look high relative to null; that is why we also report mins/pair spreads, not only medians.
4. **Seeds + 0.7 bar.** Extra seeds 3291–3293: rank 1 stays stable at 2d and 4d; chance_max_rank1 at 4d spans 0.417–0.454 (primary seed was 0.513). Soft ceiling moves, verdict does not. **0.7 bar stays Juniper's.** No Φ organs from unsettled ranks.

## Whole body headline

| Block | Pairs | Rank1 median | Rank1 min | Chance max r1 | Stable |
|---|---|---|---|---|---|
| 2d | 9 | 0.824 | 0.287 | 0.399 | [1] |
| 4d | 4 | 0.779 | 0.636 | 0.513 | [1] |

