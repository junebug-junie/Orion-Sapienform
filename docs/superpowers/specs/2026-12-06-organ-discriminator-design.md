# Organ discriminator: when a whole-body mode is an organ

Status: PROPOSAL (Juniper sign-off before build).
Date: 2026-12-06.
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
| Leave-one-out | Drop each top loading, re-check stability | 2d stays withdrawn |
| Φ preview organs | 5 heartbeat seats (hub, biometrics, cortex-exec, bus, harness-governor) | Seat rollup ~11 days; network forecast vs linear PASS; MIP vs null FAIL (#4473) |
| Causal geometry Patch 3 | Layer 1 V2 leads table | Draft PR #4518 — separate from organ identity |

Settled claims (do not reopen):

- Rank 1 is **not** an organ (PR #4470).
- Do not wire live Φ while MIP fails null.
- Do not invent organs by renaming bus topics.

## Missing questions

1. **Must a mode clear all four gates below, or is a scored subset enough for PREVIEW organs?**
   Default: all four for any mode that enters the Φ lattice; a scored subset may label Hub
   “candidate modes” only.
2. **Cadence residual: residualize each channel against a shared 5-minute tick before PCA, or
   only after?** Default: **before** PCA, so the first principal component cannot be the
   snapshot clock.
3. **Minimum calendar span before the organ gate may pass?** Default: same as #3886 — **14+
   days** of the channel matrix used for modes (not just seat rollup).
4. **If no mode ever passes: keep heartbeat seats forever as the only Φ organs?** Default:
   **yes**, and publish that negative on #3296 (same rule as null Φ: publish and stop).

## Proposed schema / API changes

No live bus schema in the first patch. Offline first.

1. **Pure functions** in `orion/substrate/whole_body_structure.py` (or a thin sibling
   `organ_gate.py` imported by the replay):
   - `cadence_residualize(values, bucket_index) -> values` — subtract per-channel share of
     activity explained by “any survivor published this bucket” (or a global activity
     indicator), so co-ticking is not the mode.
   - `organ_gate(report) -> OrganGateVerdict` with four booleans + effect sizes + P(real)
     where applicable (no alpha line).
2. **Replay extension** of `scripts/whole_body_structure_replay.py --stability-only`:
   emit `organ_gate` block next to `organ_claim`.
3. **Later (only if gate passes on a labelled run):** optional `WholeBodyOrganSetV1` on a
   debug/Hub-read channel — **not** a prompt or attention consumer. Separate proposal.

### Organ gate (four checks)

A mode at rank `r` (on the unresidualized fit used for naming) is an **organ** only when
**all four** hold on the same labelled window. Locked answers after Orion review on PR #4519:

| # | Check | Plain meaning | Pass rule |
|---|---|---|---|
| A | **Stability with min clause** | Day-to-day the mode is the same thing | Existing `stable_ranks` after min clause; need pairs ≥ 5; 2d block preferred |
| B | **Half-span name lock** | First and second half of the window agree on who the mode is | Intersection of **top-4** loading channel names (`mode_names` default, not `TOP_MODES=8`) has size **≥ 2**. One shared name is not enough. Empty intersection (r3) fails. |
| C | **Cadence residual** | Not just the 5-minute clock | **Hard gate = A′ only:** after `cadence_residualize`, the matched mode must still pass A. Cadence-residual energy vs the global tick is **reported only** — it never grants a pass by itself. (The earlier “A′ or energy” wording was wrong; a cadence clone that is not tick-dominated must not slip through.) |
| D | **Leave-one-out / block merge** | Not a single channel or one publisher family | Drop each of the mode’s top-4 channels in turn; the **same mode by loading match** (cosine / name overlap with the reference vector), not the same numerical rank index, must still pass A. A rank shuffle that keeps the mode is OK. Optional: also merge adjacent 5-min buckets to 15-min and require the matched mode to survive. |

Report effect, null spread, and P(real) for A and A′. No BH alpha cutoff for the published
verdict list.

### Metric quality gate (before wiring)

1. **Provenance:** loadings from `top_modes(correlation(tod_residuals(...)))`; cadence residual
   from an explicit function with a unit test on a synthetic co-ticking matrix.
2. **Independence:** organ-ness is not a monotone copy of `coupling_excess` or raw variance
   share (|Spearman| ≤ 0.9 on the replay window, else flag redundant).
3. **Theory:** an organ is a **stable partition block for predictive cuts** (Φ / MIP), not a
   cluster label. Stability + clock-resistance is the theory anchor (same charter as Layer 2
   modes in the causal-geometry redesign).
4. **Live-data sanity:** must be able to read “no organs” (today’s state). Must not pin
   `n_organs` above 0 when modes are cadence clones.
5. **Existing mechanism:** extends `BlockStability` / replay; does not invent a new ontology.
6. **Reversibility:** offline verdict first; easy to delete `organ_gate` block without schema
   migration.

## Files likely to touch

- `docs/superpowers/specs/2026-12-06-organ-discriminator-design.md` (this file)
- `orion/substrate/whole_body_structure.py` — residualize + gate helpers
- `orion/substrate/tests/test_whole_body_structure.py` (or new `test_organ_gate.py`)
- `scripts/whole_body_structure_replay.py` — emit `organ_gate`
- Evidence dir under `docs/superpowers/evidence/` on the first labelled run
- Issue comments on #3296 / #3931 (no new keyword cathedral)

## Non-goals

- No sentience / consciousness wording in Hub, prompts, or schema descriptions.
- No hand-named organs (“thinking”, “vision”) as inputs — names stay top-loading channels.
- No replacing heartbeat seats until the gate passes on 14+ days.
- No live Φ cutover, no random-gate retirement, no attention/prompt feed.
- No keyword detectors on user text or emotional routers.
- No declaring rank 1 an organ by relaxing the min clause.

## Acceptance checks

1. Design approved (or defaults accepted) by Juniper on the four missing questions.
2. Synthetic test (hard assertions): five co-ticking constant-cadence series → organ gate
   returns **no organs** (`organ=False` for every rank); after injecting one stable
   cross-channel pattern orthogonal to the tick → that mode asserts **`organ=True`**.
   A gate that never returns organ for anything must fail this test.
3. Re-run on the r3 window (`--until 2026-12-06T09:00:00Z`, seed 3290): rank 1 still fails
   (regression); report prints which of A–D failed.
4. Re-run when channel matrix ≥ 14 days: publish gate table on #3296; only then consider
   replacing seat PREVIEW organs in a **separate** proposal.
5. No consumer reads `organ_gate` or a future `WholeBodyOrganSetV1` until that proposal.

## Recommended next patch

**Patch O1 (offline only):** implement `cadence_residualize` + `organ_gate` + synthetic tests +
replay JSON field; re-stamp evidence on the r3 window (expect fail) and on the newest 14d
window when available. No bus publish. No Hub panel required.

Then stop for Juniper: either “still no organs — keep seats” or “mode k passed — open Φ organ
swap proposal.”
