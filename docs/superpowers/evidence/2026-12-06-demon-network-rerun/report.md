# Trained-network field demon re-run (2026-12-06)

**Label: PREVIEW** (5 heartbeat seats, not stable data-derived modes).
Spec: `docs/superpowers/specs/2026-11-24-heartbeat-seats-field-demon-design.md` rev 3.
Script: `scripts/demon_network_replay.py --seed 3296`. Numbers: `results.json`.

Prior preview (39 h, 11-25): network lost to linear at every lag. This re-run uses the durable
seat rollup (#3896).

## Short answer

**Forecast gate: PASS.** The network beats the linear model at every lag, with P(real) = 1.00.
At 5 minutes the skill is +0.051 bits/row [+0.036, +0.072].

**MIP-vs-null gate: FAIL.** At every lag the network's cheapest cut is slightly *negative*
(cheaper than the whole), and that cost does not beat the shifted null (P(real) = 0.00). Linear
and network also disagree on the weakest cut at every lag.

**Do not go live.** Forecast skill is real on this seat preview; the partition/Φ readout is not
above chance yet.

## What was read

- **Organs:** hub, biometrics, cortex-exec, bus, harness-governor (heartbeat seats).
- **Source:** `heartbeat_seat_rollup_5m`, routing_version `95931cd5f497` only.
  Rollup span ~11 days (2026-11-25 → 2026-12-06), 3170 complete rollup buckets.
- **Scored run:** longest complete stretch used by the script —
  2026-11-26T03:00Z → 2026-12-02T08:05Z, **1790 rows (~149 h)**, all from rollup.
- Hygiene gate: passed. Runtime 115 s.

## Forecast skill (held-out)

Log-loss bits/row (lower better). Uniform guess ≈ 7.93 bits.

| k | network | linear | clock | persistence | vs linear skill [p10,p90] | P(real) |
|---|---|---|---|---|---|---|
| 1 (5m) | **7.317** | 7.712 | 7.926 | 7.465 | +0.051 [+0.036,+0.072] | 1.00 |
| 3 (15m) | **7.309** | 7.837 | 7.926 | 7.545 | +0.067 [+0.056,+0.084] | 1.00 |
| 6 (30m) | **7.559** | 8.013 | 7.926 | 7.750 | +0.057 [+0.041,+0.074] | 1.00 |
| 12 (60m) | **7.838** | 8.213 | 7.926 | 7.849 | +0.046 [+0.030,+0.064] | 1.00 |

vs Nov 25 preview: network then *lost* to linear at every lag on 39 h of data.

## Lattice / MIP

At every k the network MIP is `hub | biometrics+cortex-exec+bus+harness-governor` with negative
bits (−0.10 to −0.06) and P(real vs null) = 0.00. Linear MIPs differ; agree=False.

Pipeline block (hub+exec+bus+harness | biometrics): mixed; not a clean lead above null across lags.

## Gate checklist (spec)

| Check | Result |
|---|---|
| Network beats linear at k=1, P(real) ≥ 0.9 | **PASS** (1.00) |
| MIP beats time-shift null | **FAIL** (0.00) |
| Stable-mode organs (not seats) | not this run |
| Live wiring | blocked |

## Next

1. Keep accumulating seat rollup to 14+ days (#3886); re-run once more for the full planned span.
2. Do **not** retire the random-gate heartbeat or publish live Φ until MIP clears null.
3. When more whole-body ranks stabilize (#3931 follow-up), re-run on data-derived modes.
