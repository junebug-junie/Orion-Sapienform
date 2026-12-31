# Trained-network field demon re-run (2026-12-06)

**Label: PREVIEW** (5 heartbeat seats, not stable data-derived modes).
Spec: `docs/superpowers/specs/2026-11-24-heartbeat-seats-field-demon-design.md` rev 3.
Script: `scripts/demon_network_replay.py --seed 3296`. Numbers: `results.json`.

Prior preview (39 h, 11-25): network lost to linear at every lag. This re-run uses the durable
seat rollup (#3896).

## Short answer

**Forecast vs linear: PASS on the written gate** (network beats linear at every lag, P(real)=1.00).
That gate is weak here: linear itself loses to persistence at every lag
(`linear_vs_best_of_clock_persistence` skill negative, P(real) ≤ 0.01).

**Skill half-life vs the best cheap baseline** (clock or persistence, whichever wins):
network still beats that best baseline with P(real) ≥ 0.9 through **k=6 (30 min)**.
At k=12 (60 min) it does not (P(real)=0.57 vs best; p10 of skill crosses below 0).

At k=1 the skill *ratio* vs linear is +0.051 [p10 +0.036, p90 +0.072] (dimensionless,
`1 − network/linear`). The matching **bits/row** gain is **+0.395**
(`linear − network`; from `skill.network_vs.linear.bits_per_row`). Do not attach “bits/row”
to the ratio.

**MIP-vs-null gate: FAIL.** Network MIP cut costs are negative at every k, and so are the
shifted-null means at the same partitions. That is a property of this score on smooth seat
rollups, not a clean “integration above chance” readout. P(real vs null MIPs)=0.00.

**Do not go live.** Do not read this as “Orion has no integration” — read it as “this MIP
score does not beat its null on this preview.”

## Sample sizes (next to the claims)

| Stage | n |
|---|---|
| Table span (rollup rows / distinct buckets) | 15,870 rows / 3,170 complete `rollup` buckets (~11 calendar days) |
| Longest clean scored stretch | **1,790** buckets, all `rollup` (~149 h / ~6.2 days) |
| Skill held-out origins | **585** (`skill.scored_rows`) |
| Lattice train / test | **895 / 436** |
| Null draws | **20** time-shifts (`n_null`). Bounds sampling noise of the null mean; does **not** bound systematic bias from smooth series or capacity. |

## What was read

- **Organs:** hub, biometrics, cortex-exec, bus, harness-governor (heartbeat seats).
- **Source:** `heartbeat_seat_rollup_5m`, routing_version `95931cd5f497` only.
- **Scored run:** 2026-11-26T03:00Z → 2026-12-02T08:05Z, **1790 rows**, `rows_by_source={rollup:1790}`.
- Hygiene gate: passed on that scored stretch.
- Full-table audit also saw 2 `grammar_events`, 4 `rollup_partial`, 3 `none`, and
  `holes_inside_span=6`. Those dirty/hole buckets sit on the table edges and in the
  post-scored gap (see `load.source_spans`); **none fall inside the scored 1790**.
- A 14-day re-run (#3886) adds calendar span. Whether scored *continuous* rows grow depends
  on holes; each bucket still contributes 5 seat rows to the table count.

## Forecast skill (held-out, n=585)

Log-loss bits/row summed over 5 organs (lower better). Uniform guess ≈ 7.93 bits.

| k | network | linear | clock | persistence | vs linear: skill [p10,p90] / bits | P(real) vs linear | vs best(clock,pers): skill / bits | P(real) vs best |
|---|---|---|---|---|---|---|---|---|
| 1 (5m) | **7.317** | 7.712 | 7.926 | 7.465 | +0.051 [+0.036,+0.072] / **+0.395** | 1.00 | +0.020 / +0.148 | 0.97 |
| 3 (15m) | **7.309** | 7.837 | 7.926 | 7.545 | +0.067 [+0.056,+0.084] / **+0.528** | 1.00 | +0.031 / +0.236 | 1.00 |
| 6 (30m) | **7.559** | 8.013 | 7.926 | 7.750 | +0.057 [+0.041,+0.074] / **+0.455** | 1.00 | +0.025 / +0.192 | 1.00 |
| 12 (60m) | **7.838** | 8.213 | 7.926 | 7.849 | +0.046 [+0.030,+0.064] / **+0.375** | 1.00 | +0.001 / +0.011 | **0.57** |

vs Nov 25 preview: network then *lost* to linear at every lag on 39 h of data.

### Per-organ bits (all lags)

Backed by `results.json` → `per_organ_bits` (also `per_organ_bits.json`). Same fit as the
skill section (**585** origins, lags 1/3/6/12). Values are mean −log2 p(observed level) per
organ; positive `net−lin` means the network beats linear on that organ.

The +0.395 bits/row at k=1 is **not** a uniform win: almost all of it is **bus**. Biometrics
and cortex-exec lose slightly to linear at k=1. Low raw `count_cv` on biometrics (0.037) does
not collapse the 3-level residual bins (k=1 biometrics `p_mode`=0.446).

`count_cv` = coefficient of variation of per-bucket atom counts over the **full load span**
(`results.json.load.count_cv`), not over the 585 held-out skill origins. An earlier
`per_organ_bits` rewrite had recomputed CV on a later load and drifted; artifacts now copy
`load.count_cv` so report and JSON agree.

| organ | k=1 net−lin | k=3 | k=6 | k=12 | count_cv (full load) |
|---|---|---|---|---|---|
| hub | +0.013 | +0.045 | +0.017 | **−0.032** | 1.003 |
| biometrics | **−0.008** | +0.015 | **−0.021** | **−0.025** | 0.037 |
| cortex-exec | **−0.060** | **−0.013** | +0.004 | **−0.017** | 1.094 |
| bus | **+0.427** | **+0.443** | **+0.458** | **+0.443** | 0.200 |
| harness-governor | +0.022 | +0.038 | −0.003 | +0.005 | 1.137 |

At k=12 the network is within +0.011 bits of persistence overall; bus still carries a large
linear miss (+0.443), while hub/biometrics/cortex lose to linear (see `per_organ_bits.by_k["12"]`).

## Tangling (entanglement vs mutual information)

Spec acceptance asks for entanglement against MI per contiguous cut of each trained chain.
Numbers live in `results.json` → `tangling` (not omitted from the artifact — only from the
first report draft). Summary:

| k | bond_dim | mean ent (bits) | mean MI (bits) | mean gap | weakest MI cut |
|---|---|---|---|---|---|
| 1 | 8 | 0.822 | 0.389 | 0.433 | hub:now (MI 0.215) |
| 3 | 4 | 0.866 | 0.417 | 0.450 | harness-governor:now (0.236) |
| 6 | 4 | 0.833 | 0.406 | 0.427 | harness-governor:now (0.213) |
| 12 | 2 | 0.381 | 0.205 | 0.176 | harness-governor:now (0.097) |

Entanglement stays above classical MI at every cut (gap > 0). Bond dimension falls with lag
(D=8→2), and both ent and MI shrink at k=12 — consistent with the skill half-life dying by
60 min. This is **not** a MIP/Φ pass; it is the chain’s internal cut census the spec asked to
record.

## Lattice / MIP (train 895, test 436, n_null=20)

At every k the network MIP is `hub | biometrics+cortex-exec+bus+harness-governor` with
**negative** bits (−0.10 to −0.06). Shifted-null means at that partition are also slightly
negative (≈ −0.008 … −0.001), not ~0. So “cheaper than the whole” appears under the null too:
cutting can look helpful when the trained chain is capacity-limited / regularized on a smooth
rollup, independent of true cross-organ coupling. P(real vs null MIPs)=0.00. Linear MIPs differ;
agree=False.

Pipeline block (hub+exec+bus+harness | biometrics): mixed; not a clean lead above null across lags.

Until a labelled run shows MIP above null with a null mean near 0 (or a documented reason it
should not be), treat Φ/MIP as **uninformative on this seat preview**, including at 11 days.
The 14-day re-run (#3886) is still required; it is not promised to clear this gate.

## Gate checklist (spec)

| Check | Result |
|---|---|
| Network beats linear at k=1, P(real) ≥ 0.9 | **PASS** (1.00) — note linear ≺ persistence |
| Network beats best(clock, persistence), P≥0.9 | **PASS through k=6; FAIL at k=12** |
| MIP beats time-shift null | **FAIL** (0.00); null mean also negative |
| Stable-mode organs (not seats) | not this run |
| Live wiring | blocked |

## Next

1. Keep accumulating seat rollup to 14+ days (#3886); re-run once more for the full planned span.
2. Do **not** retire the random-gate heartbeat or publish live Φ until MIP clears null.
3. When more whole-body ranks stabilize (#3931 follow-up), re-run on data-derived modes.
