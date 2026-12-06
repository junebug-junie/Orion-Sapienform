# Mode-stability re-run (#3931) — 2026-12-06

Command: `scripts/whole_body_structure_replay.py --stability-only` (seed 3290).
Numbers: `stability.json`. Prior run: `docs/superpowers/evidence/2026-11-24-whole-body-structure-replay/slow/`.

## Span

- Bus history used for whole body: **20.0 days** (first block 2026-11-16T04:00Z). Was 8.2 days on 11-24.
- Body only: **27.0 days** (same window length as before; first block 2026-11-09T04:00Z).
- Rollup table still starts 2026-11-13; by calendar this is ~2 days early vs the ticket's "around 12-08", but 4-day blocks now have **3 pairs** (was 1).

## Whole body (55 channels)

| Block | Pairs | Rank 1 | Rank 2 | Rank 3 | Rank 4 | Chance max (r1) | Stable ranks |
|---|---|---|---|---|---|---|---|
| 1 day | 18 | 0.697 | 0.596 | 0.494 | 0.526 | 0.314 | none |
| 2 days | 8 | **0.787** | 0.577 | 0.482 | 0.566 | 0.412 | **1** |
| 4 days | 3 | **0.854** | 0.577 | 0.609 | 0.499 | 0.577 | **1** |

Prior (11-24): 1d r1=0.56 (7 pairs); 2d r1=0.69 (3 pairs); 4d r1=0.87 (1 pair).

## Body only (16 channels)

| Block | Pairs | Rank 1 | Rank 2 | Stable ranks |
|---|---|---|---|---|
| 1 day | 26 | 0.614 | 0.669 | none |
| 2 days | 12 | 0.628 | 0.616 | none |
| 3 days | 8 | 0.595 | 0.612 | none |
| 5 days | 4 | **0.706** | 0.440 | **1** |
| 7 days | 2 | **0.831** | 0.347 | **1** |

## Verdict

- Modes stay **real vs chance** (rank 1 well above every chance draw at 1–4 day blocks).
- Under the **0.7 bar**, whole-body **rank 1 is now stable** at 2-day (8 pairs) and 4-day (3 pairs). Day-to-day rank 1 is 0.697 — just under the bar.
- **Only one rank** clears the bar. Ranks 2–8 do not. Φ still needs **5–8** stable organs; it does not have them yet.
- Body-only still does not give a second stable organ at short blocks; only rank 1 at 5–7 day blocks.

## Implication for #3296

Do **not** start the Φ replay build yet for a multi-organ partition lattice. Options that stay consistent with the signed-off design:

1. Keep waiting / re-check when more history exists (ranks 2+ may settle).
2. Lower the similarity bar (the 11-24 report noted 0.65 would pass more ranks — Juniper held 0.7).
3. Use the one stable leading mode only as a **preview** input, not as a full organ cut.

Recommendation: hold the 0.7 bar; treat rank 1 at 2–4 day blocks as a single confirmed slow mode; do not invent 5–8 organs from unstable ranks.
