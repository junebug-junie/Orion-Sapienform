# Organ discriminator: when a whole-body mode is an organ

Status: PROPOSAL (Juniper sign-off before build: issue #4927).
Date: 2026-12-06. Rev 3, 2026-12-09: tightened after Orion's second review on PR #4519 (tick
defined, three-state verdict, 2d lane pinned, family drop, planted controls, raw path kept).
Rev 4, 2026-12-10: Orion's third review on PR #4519. Per-service drop for multi-producer channels,
`spark:signal` has two producers in code (not one), tick null defined, planted controls pinned
(including a broad one), A′ matching on a shared column set, every run commits its evidence.
Depends on: Patch 2 replay (#3796), mode-stability re-run (#3931 / PR #4470), Φ design (#3296).
Does **not** claim sentience. An “organ” here means a **stable, functionally distinct
data-derived mode** that Φ is allowed to cut between — not a consciousness label.

## Arsonist summary

Φ needs things to cut between. The redesign hoped whole-body PCA modes would become those
organs. Mode-stability re-run r3 settled the opposite for today’s top mode: **rank 1 is not an
organ**. Median similarity can look fine while the weakest day-pair collapses, half-span merge
loses the name, and ~85% of surviving channels share the same 5-minute publish cadence — so
“everyone ticks together” can pose as structure.

This design adds a **real organ gate** before any data-derived mode feeds Φ’s partition lattice.
Heartbeat’s five seats stay the PREVIEW organs until that gate passes. No keyword map of
feelings or services. No live consumer until the gate is green on a labelled replay.

## Current architecture

| Piece | What it does | Live state 2026-12-06 |
|---|---|---|
| Whole-body modes | PCA on surprise residuals of bus+body+cognition+world | Replay-only (`whole_body_structure.py`, `whole_body_structure_replay.py`) |
| Mode stability | Match top-k loadings across back-to-back 2d/4d blocks; chance from time-shift null; min clause when pairs ≥ 5 | Evidence: `docs/superpowers/evidence/2026-12-06-mode-stability-rerun/` — rank 1 **not** an organ |
| Cadence census | Median gap between active buckets per channel | 47/55 survivors have median_gap=5 min — weak discriminator alone |
| Half-span merge | Split window, re-fit, require rank-1 name overlap | Empty overlap on r3 |
| Leave-one-out | Drop each top loading, re-check stability | 2d stays withdrawn. Reads numerical rank 1 only, and cannot drop a merged column (issue #4926) |
| Φ preview organs | 5 heartbeat seats (hub, biometrics, cortex-exec, bus, harness-governor) | Seat rollup ~11 days; network forecast vs linear PASS; MIP vs null FAIL (#4473) |
| Causal geometry Patch 3 | Layer 1 V2 leads table | Draft PR #4518 — separate from organ identity |

Settled claims (do not reopen):

- Rank 1 is **not** an organ (PR #4470).
- Do not wire live Φ while MIP fails null.
- Do not invent organs by renaming bus topics.

Facts checked 2026-12-09 (Orion's second review on PR #4519; commands in the PR report):

- **A yes/no tick is constant.** In the r3 window every full bus bucket had activity: 5,711 of
  5,711, with at least 46 active channels in each (`bus_traffic_rollup_5m`). An indicator "any
  survivor published this bucket" is 1 everywhere. Subtracting it changes nothing.
- **Nothing passes A today.** With pairs ≥ 5: whole body 2d `stable_ranks` = [] (rank 1
  withdrawn), body only 2d = [] (rank 2 withdrawn). The only passes have 4 or 2 pairs.
- **Rank 1 is mostly one publisher.** Three of its top-4 channels (`equilibrium:snapshot`,
  `spark:signal`, `metacognition:tick`) are published by `orion-equilibrium-service`
  (`app/service.py:905-906`, `:958`).
- **Rank 1 explains most of its own top channels.** Its share 0.143 of 55 columns is an
  eigenvalue of 7.9. A loading of 0.33 then gives 7.9 × 0.33² ≈ 0.86 of that column's variance.
- **Span.** r3 scored 20.2 days (9 pairs at 2d). The bus rollup starts 2026-11-13 04:00Z.
- **Columns.** The full-span merge leaves 55 columns of 69. The first-half re-fit leaves 54.

Facts checked 2026-12-10 (Orion's third review; script and commands in the PR report):

- **Producers of each rank's top-4 (r3, `channels.yaml` as of today).** Columns whose members
  all resolve to exactly one family (one listed service, or a level column), per rank 1 to 8:
  2, 1, 4, 3, 4, 2, 4, 3. Only ranks 1 and 2 touch a `*` entry (`spark:signal`,
  `system:health`; `embedding:generate` lists `*` beside three services). Ranks 3 to 8 have
  no unknown producer, so D can be measured on them today.
- **`spark:signal` has two producers in code**, not one: `orion-equilibrium-service`
  (`settings.py:45`, `app/service.py`) and `orion-biometrics` (`app/main.py:598`). Rev 3 was
  wrong to call it single-producer.
- **The bus rollup is not pruned.** First row 2026-11-13 04:00Z, the day its writer landed
  (commit 7b7410c8fe, 01:37Z). On 2026-12-10 01:40Z the first row is unchanged (7,698 rows).
  No code deletes from `bus_traffic_rollup_5m`. The floor is the service start, not a retention
  window. No retention is pinned either (issue #4940).

## Missing questions

1. **Must a mode clear all four checks below?** Default: **all four**. There is no partial
   label: no “candidate organ” wording anywhere and no Hub surface. (Rev 3: the old default let
   a scored subset label Hub “candidate modes”. That contradicted acceptance check 8.)
2. **Where does the tick removal run?** Default: as a **second, separate fit** used only inside
   `organ_gate` for A′. The raw matrix stays the default path for every existing number: the
   feature table, the Spearman table, the #3296 organ series, the demon reads and the mode
   names. (Rev 3: was “before PCA”. That would have re-stamped the r3 baseline against a
   different matrix.)
3. **Minimum span before the gate may pass?** Default: the scored channel matrix (rows after
   the time-of-day warm-up) spans **14+ days** and the 2d lane has **5+ pairs**. This is span,
   not per-channel presence. **Already met:** r3 scored 20.2 days and 9 pairs. O1 gives a real
   verdict on its first run.
4. **If no mode ever passes: keep heartbeat seats forever as the only Φ organs?** Default:
   **yes**, and publish that negative on #3296 (same rule as null Φ: publish and stop).
5. **What is the tick?** (New in rev 3.) Default: the **shared level**. For each bucket, take
   the mean across surviving columns of each column's standardized surprise residual. Each
   column is then replaced by the part a straight-line fit on that shared level does not
   explain. This is global signal regression, as used on fMRI data. Known side effect (Murphy
   et al. 2009): it pushes the average correlation toward zero and creates negative ones, so a
   residualized mode is only ever matched to its raw reference, never read alone.
   **Known bias (rev 4):** the tick is the uniform direction across columns. A mode whose
   loadings are broad and same-sign lies close to it, and C removes it by construction. The
   gate cannot tell a broad same-sign organ from the clock. It can only pass broad modes whose
   loadings cancel in sum. The report prints each raw mode's |cos| with the uniform direction,
   and a broad planted control (acceptance check 3) proves a broad mixed-sign mode can pass.
   The tick is computed over the matrix the gate receives, planted values included: the gate
   code never knows which columns are planted.
   Alternative: the bus-wide message total per bucket. Ruled out: a yes/no “anything
   published” flag (constant on live data, see above).
6. **What does check D drop?** (New in rev 3.) Default: the **publisher family**. For a bus
   count column that is every column with the same producer service (`producer_services` in
   `orion/bus/channels.yaml`; O1 corrects a `*` entry where code shows one producer, as for
   `orion:spark:signal`). A level column (`body:*`, `world:cooling_watts`) is its own family:
   it carries a measured value, not a publish count. Consequence: a mode that lives on one
   service's publish loop can never be an organ.
   **Rev 4, multi-producer channels:** the drop unit is one **service**, not one channel. For
   each service that is a listed producer of any top-4 column, drop every column (of all 55)
   whose producer list contains that service. A five-producer channel is dropped five times,
   once per service, and each drop also takes that service's other columns. That is strict on
   purpose: a mode must survive losing any one publisher it touches. D fails `one_family`
   when one service is a producer of 3 or more of the top-4. A `*` entry is unknown: D reads
   `not_measurable` with reason `unknown_producer:<channel>` printed in the table, so an
   unknown is never mistaken for a fail. **Authority:** `channels.yaml` stays the one producer
   map. Each entry O1 corrects gets a code-derived catalog test (the pattern of
   `tests/test_grammar_event_producer_catalog.py`), so a later drift fails CI instead of
   silently turning a fail into `not_measurable`. The report prints, per rank, how many of
   the top-4 resolve to one family.

## Proposed schema / API changes

No live bus schema in the first patch. Offline first.

1. **Pure functions** in `orion/substrate/whole_body_structure.py` (or a thin sibling
   `organ_gate.py` imported by the replay):
   - `cadence_residualize(x) -> (x_resid, kept_share)`. `x` is the merged surprise matrix. The
     tick is the row mean of the column z-scores (missing values ignored). Each column loses its
     least-squares fit on the tick. `kept_share[j]` is the share of column j's variance that is
     left. The input matrix is not changed.
   - `organ_gate(...) -> OrganGateVerdict` for ranks 1 to 8. Each check reads `pass`, `fail`
     or `not_measurable`, with effect size, null spread and P(real) where they apply (no alpha
     line). Each mode reads `organ`, `not_organ` or `not_measurable`.
2. **Replay extension** of `scripts/whole_body_structure_replay.py --stability-only`:
   emit an `organ_gate` block next to `organ_claim`. No existing key changes value.
3. **Later (only if gate passes on a labelled run):** optional `WholeBodyOrganSetV1` on a
   debug/Hub-read channel — **not** a prompt or attention consumer. Separate proposal.

### Organ gate (four checks)

A mode at rank `r` (on the unresidualized fit used for naming) is an **organ** only when
**all four** hold on the same labelled window. Locked answers after Orion's two reviews on
PR #4519:

- **Verdict.** `organ`: all four checks pass. `not_organ`: at least one check fails.
  `not_measurable`: no check fails and at least one could not be measured.
- **All four checks run for every rank**, also when A fails. The report then names every
  failed check, and A and A′ sit side by side on real data.
- **The report prints three counts** (organ, not organ, not measurable). It may say “no
  organs” only when all eight ranks read `not_organ`.
- **The mode's top-4** are columns of the merged matrix. A merged column stands for all its
  member channels, and names are compared as member sets.

| # | Check | Plain meaning | Pass rule |
|---|---|---|---|
| A | **Stability with min clause** | Day-to-day the mode is the same thing | The `stable_ranks` rule on the **2d lane only**, with pairs ≥ 5: median ≥ 0.7, median above the chance maximum, weakest pair above the chance maximum. Fewer than 5 pairs, or no chance floor (`chance_max_by_rank is None`), reads `not_measurable`. The 4d and other lanes are printed and never decide the verdict. |
| B | **Half-span name lock** | First and second half of the window agree on who the mode is | The merge is re-fit on each half. Take rank `r`'s **top-4** columns in each half (`mode_names` default, not `TOP_MODES=8`). At least **2** columns must share a member channel across the halves. One shared name is not enough. Empty intersection (r3) fails. B stays on the numerical rank within each half, as r3 measured it. |
| C | **Cadence residual** | Not just the shared clock | **Hard gate = A′ only:** A's rule on the residualized matrix, for the mode matched to the raw reference by loading. A column with `kept_share` < 0.5 is **dropped** from the A′ fit, not rescaled to unit variance. The raw reference is then restricted to the kept columns and renormalized, and each block's A′ partner is the best `match_modes_detail` match among the A′ top 8 on that same column set: A′'s own rank order is never used. If 2 or more of the mode's top-4 are dropped, C fails (`mostly_tick`). **Tick null:** explained share = mean over columns of R² on the tick. Null draw = circularly shift each column by its own random offset of at least `null_min_gap_buckets`, recompute the tick and its share; `null_draws` (20) draws. If the observed share is not above the null maximum, C reads `not_measurable` (`no_tick`): an inert residualizer is never a pass. Reported only: `kept_share` per column and the drop set, the same verdict at floors 0.3 and 0.7, \|cos\| between each raw and residualized mode, each raw mode's \|cos\| with the uniform direction, both top-8 spectra, and the tick's explained share against its null. |
| D | **Leave one family out** | Not a single channel or one publisher family | B, C's reference and D all take the top-4 from the **raw** full-span fit. Drop the **publisher family** of each of the mode's top-4 columns in turn (missing question 6: one drop per listed service; a merged column goes with all its members). The reference is the mode's full-span loading vector without the dropped columns, renormalized. In each 2d block the partner is the block mode that best matches the reference (`match_modes_detail`, top 8). A's rule applies to the back-to-back similarity of those partners. Every drop must pass. If a drop leaves fewer than 2 of the top-4, D fails (`one_family`). A `*` producer reads `not_measurable` (`unknown_producer:<channel>`). This is new code: today's `leave_one_out_rank1` reads numerical rank 1 (issue #4926). Reported only: the same check on 15-minute buckets. |

Report effect, null spread, and P(real) for A and A′. No BH alpha cutoff for the published
verdict list.

Shape of the block (values come from the run):

```json
"organ_gate": {
  "lane": "2d", "pairs": 9,
  "tick": {"explained_share": 0.0, "null_max": 0.0, "present": true},
  "spectrum_raw": [], "spectrum_residualized": [],
  "counts": {"organ": 0, "not_organ": 0, "not_measurable": 0},
  "ranks": {
    "1": {"top4": [["member", "channels"]], "verdict": "not_organ",
          "failed": ["A", "B"], "not_measurable": [],
          "checks": {"A": {"state": "fail", "median": 0.838, "min": 0.016, "chance_max": 0.36}}}
  },
  "planted_controls": {"clock": {}, "organ": {}}
}
```

### Metric quality gate (before wiring)

1. **Provenance:** loadings from `top_modes(correlation(tod_residuals(...)))`; cadence residual
   from an explicit function with a unit test on a synthetic co-ticking matrix.
2. **Independence:** organ-ness is not a monotone copy of `coupling_excess` or raw variance
   share (|Spearman| ≤ 0.9 on the replay window, else flag redundant).
3. **Theory:** an organ is a **stable partition block for predictive cuts** (Φ / MIP), not a
   cluster label. Stability + clock-resistance is the theory anchor (same charter as Layer 2
   modes in the causal-geometry redesign).
4. **Live-data sanity:** must be able to read “no organs” (today’s state) and “could not
   measure”. Must not pin `n_organs` above 0 when modes are cadence clones. Must not read a
   check that did nothing as a pass.
5. **Existing mechanism:** extends `BlockStability` / replay; does not invent a new ontology.
6. **Reversibility:** offline verdict first; easy to delete `organ_gate` block without schema
   migration.

## Files likely to touch

- `docs/superpowers/specs/2026-12-06-organ-discriminator-design.md` (this file)
- `orion/substrate/whole_body_structure.py` — residualize + gate helpers
- `orion/substrate/tests/test_whole_body_structure.py` (or new `test_organ_gate.py`)
- `scripts/whole_body_structure_replay.py` — emit `organ_gate`; anchored leave-one-family-out (issue #4926)
- `orion/bus/channels.yaml` — replace `*` with the producers code shows (`orion:spark:signal`: `orion-equilibrium-service`, `orion-biometrics`)
- `tests/test_spark_signal_producer_catalog.py` (new) — code-derived producer check for each corrected entry
- Evidence dir under `docs/superpowers/evidence/` on the first labelled run
- Issue comments on #3296 / #3931 (no new keyword cathedral)

## Non-goals

- No sentience / consciousness wording in Hub, prompts, or schema descriptions.
- No hand-named organs (“thinking”, “vision”) as inputs — names stay top-loading channels.
- No replacing heartbeat seats until the gate passes on 14+ days.
- No Hub panel, label or “candidate organ” wording from a partial or not-measurable result.
- No change to any existing replay number: the residualized fit lives only inside `organ_gate`.
- No live Φ cutover, no random-gate retirement, no attention/prompt feed.
- No keyword detectors on user text or emotional routers.
- No declaring rank 1 an organ by relaxing the min clause.

## Acceptance checks

1. Juniper approves the six missing-question defaults (issue #4927).
2. Synthetic test (hard assertions): five co-ticking constant-cadence series → every rank reads
   `not_organ`; after injecting one stable cross-channel pattern orthogonal to the tick → that
   mode reads **`organ`**. A gate that never returns organ for anything must fail this test.
   A window with fewer than 5 pairs at 2d reads `not_measurable`, never `not_organ`.
3. Planted controls on the **real** r3 matrix (hard assertions, written to the evidence JSON).
   Nothing real passes A today, so no real mode can show C at work.
   Pinned (rev 4). Columns are z-scored first, so amplitude is in column standard deviations.
   Targets are picked by seed 3290 from columns with no `*` producer.
   - **Planted clock:** the standardized tick of the unplanted matrix, times 1.73, added to
     four columns from four families (about 0.75 of each column's variance). C must fail it
     with `mostly_tick`.
   - **Planted organ (sparse):** one latent series, an AR(1) with a one-hour correlation time
     (seed 3290), with its fit on the tick removed. Added times 1.0 to four columns from four
     families, signs +,+,−,−. It must pass all four checks.
   - **Planted organ (broad):** the same latent, times 0.7, added to 28 of the 55 columns, half
     with sign + and half −, so its sum over columns is 0. It must pass all four checks.
   - **Broad same-sign (report only):** the latent, times 0.7, on the same 28 columns, all +.
     Expected to fail C. It documents the bias in missing question 5 and decides nothing.
   If the clock is not killed or either planted organ does not pass, O1 fails.
4. Inert check: the evidence prints the tick's explained share against its null, `kept_share`
   per column, |cos| raw against residualized for ranks 1 to 8, and both top-8 spectra. A
   residualizer that does nothing on the window reads `not_measurable` for C and the report
   says so in words.
5. Re-run on the r3 window (`--until 2026-12-06T09:00:00Z`, seed 3290): rank 1 reads
   `not_organ` (regression) and the report prints which of A–D failed. Known from r3: A and B
   fail. Expected from the producer check: D fails (`one_family`). C on rank 1: UNVERIFIED
   until the run.
6. Same day, re-run on the newest window. Publish the gate table for both windows on #3296.
   That table answers “keep heartbeat seats?”. A swap needs a **separate** proposal.
7. **Every** run of the gate, O1's and later ones, commits the evidence for its windows under
   `docs/superpowers/evidence/<date>-organ-gate/`: `organ_gate.json` per window and one
   `report.md`. The block is keyed per rank 1 to 8 with each rank's failed and not-measurable
   check ids, so the verdict can be read without a Postgres re-run. The JSON names each
   window's first and last bucket and scored days, so a short window reads as `not_measurable`
   (`short_span`) and never as a negative.
8. No consumer reads `organ_gate` or a future `WholeBodyOrganSetV1` until that proposal.

## Recommended next patch

**Patch O1 (offline only):** implement `cadence_residualize` + `organ_gate` + synthetic tests +
planted controls + replay JSON field. Run the r3 window (expect rank 1 `not_organ`) and the
newest window on the same day, and commit both evidence files. Fix issue #4926 on the way.
No bus publish. No Hub panel.

Then stop for Juniper: either “still no organs — keep seats” or “mode k passed — open Φ organ
swap proposal.”
