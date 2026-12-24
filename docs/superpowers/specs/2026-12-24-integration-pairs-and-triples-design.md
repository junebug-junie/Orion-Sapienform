# Which of Orion's parts are linked, in twos and threes

Design, 2026-12-24. Issue #3296, epic issue #5159. Nothing here is built, except one script that runs on made-up data. It adds to
`docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md` and changes nothing in it.

## Arsonist summary

The live test asks one question: do prime, inquiry, imagining and seeing move as one? A strong link between only two of them reads as
"none seen". This design asks the smaller question, for all six pairs and all four triples, and names the ones it finds.

The obvious way does not work. Running the live test on two parts at a time names a link that is not there in about 36% of made-up windows.
Correcting for ten chances still leaves 14%. The reason: the live test compares the real order with whole-day shifts, and a pair has
only twelve different ones.

What works is to give each part's days an order of its own, a thousand times, and to measure on made-up windows how high the bar must be. That
names a false link in at most 5% of windows. It finds a link of 1.5 times in 44% to 100% of windows, depending on the pair.

**Recommendation:** build it, and score it for the first time on the window 2026-12-22 to 2027-01-18. That is the first weekly window that shares no
day with the one the method was built on. Expect "none seen": the published result already hints at it.

## Current architecture

- `orion/substrate/integration_rung.py` scores the four parts. It is live once a week as `integration.measure` (PR #5852) and writes one
  `integration_measure` row.
- The size is the weakest cut, so one part that stands alone brings the whole result to nothing. That is right for "as one" and blind to pairs.
- `docs/superpowers/evidence/2026-12-23-integration-rung-limits/` says a linked pair is found in 71% to 100% of windows when scored alone.
  **That was too good.** It used the whole-day shifts, whose false alarms for a pair were not measured. This design replaces those numbers.
- The live four-part test does not have this fault. Its no-link windows read as a link in 0 of 100, because every cut must cost something.

### What the published result already hints

The one real run printed the cost of all fourteen ways to split the four parts. All are below zero; the highest is -0.0139. On made-up
windows that happens in 77% with no link, and with a pair linked both ways at 1.5 times in:

| Pair | All fourteen below zero | If half of each spread lasts a day |
|---|---|---|
| prime + inquiry | 1.5% | 10.5% |
| prime + seeing | 0.5% | 11% |
| inquiry + seeing | 0% | 3.5% |
| imagining + seeing | 10.5% | 16% |
| prime + imagining | 23.5% | 37% |
| inquiry + imagining | 43.5% | 46.5% |

So a strong hourly link between two of prime, inquiry and seeing was unlikely in that window. This was found after looking. It is a hint,
not a result. It is also why that window cannot be used again.

## How it scores

1. **Same start.** Same four parts, same rows, one-hour steps, and the same shared causes taken out (Juniper's turns and other jobs' waits:
   the headline pass).
2. **One cost per group.** For a pair: how much worse each part's next hour is forecast without the other. For a triple: its weakest split.
   Always on held-out days, and only that group's own rows.
3. **What it is compared with.** 1,000 copies, each part's days in an order of its own. Hours across midnight are not scored, in the real order
   either. After the move, the shared causes are taken out of every copy again. Without that the false alarms rise, because taking the
   same causes out of two parts leaves the same small error in both (a side check on 200 windows with no link and a bar of 0.975, not saved: 10.5% without, 7% with).
4. **One chance for all ten.** Each group must beat the copies' best group, not its own copies.
5. **A measured bar.** Made-up windows with no link, built from that window's own habits, set the bar so that at most 5% name anything in the worst case.
   Here it came out at 0.99. It is measured in every window, before anything real is scored.
6. **A second label for a pair that passed:** "adds something the other two parts do not already say". It is a label, never a second chance to pass.

### What it can see

Bar taken from 500 windows of each no-link case. The numbers below come from others. Script: `scripts/integration_pairs_probe.py`. Results:
`docs/superpowers/evidence/2026-12-24-integration-pairs-probe/`. No real window was scored.

| No link planted | Names a link anyway |
|---|---|
| Parts on their own | 2.4% |
| Half of each spread lasts a day | 1.8% |
| Half of each spread lasts for days | 4.8% |
| All parts answer Juniper's turns (three ways) | 1.6% to 3.0% |

| Link planted, 1.5 times | Found | If half of each spread lasts a day |
|---|---|---|
| prime + inquiry | 99.5% | 89.5% |
| prime + seeing | 100% | 86.5% |
| inquiry + seeing | 100% | 98.5% |
| imagining + seeing | 90% | 63% |
| prime + imagining | 52.5% | 33% |
| inquiry + imagining | 44% | 30% |
| Triples, all three linked | 75% to 100% | not measured |

### What it cannot see

- **Imagining pushing another part.** Found in at most 0.5% of windows. Imagining's count of rows does not show when it is busy, so nothing can be seen to
  follow from it. A "none seen" says nothing about that direction, and the row must say so.
- **Whether a link is direct.** When one part strongly drives the other three, pairs that only share that driver are named too, in 85% to 100% of
  windows for prime, inquiry and seeing. The second label helps when prime or seeing drives (12% and 16%). It does not when inquiry does (92.5%).
  So the wording is always "linked, directly or through another part".
- **Links slower or faster than an hour,** and parts outside the four. Same as the live test.

## Missing questions

One for Juniper: build it, with the January window as its first? My recommendation is yes to both.

Decided here: ten groups and no others; the four-part answer stays the headline and is never replaced by a pair; a linked pair is not called
integration.

Not known yet: how the bar behaves when hours are missing. The probe had none. Patch 1 must show it before anything real is scored.

## Proposed schema / API changes

Additive, on the same weekly row. No new table, verb, workflow or clock.

- `integration_measure.groups` (jsonb, may be null): per group its size, how sure, whether it passed, the second label for pairs, and how often this window's own
  controls find a link of 1.5 times there.
- `groups_bar` (number), `groups_outcome` (`some_linked`, `none_seen`, `could_not_measure`, `not_scored`), `groups_sentence` (text).
- The four-part fields, sentence and outcome do not change. Weeks before 2027-01-18 say `not_scored` and why.
- Every reader of `IntegrationMeasureV1` learns the fields before the writer sends them.

The sentences, fixed now:

| Finding | Sentence |
|---|---|
| One or more pass | "These parts are linked, directly or through another part: [groups, sizes]." For a pair with the second label: "[pair] also holds beyond what the other two parts say." |
| None pass | "No link seen between any two or three of the parts. This window could find a link of 1.5 times in [lowest]% to [highest]% of cases, depending on the pair. It cannot see imagining pushing another part." |
| The controls fail | "Could not measure." |

### Metric gate

1. **Provenance:** `temporal_self_event` rows through `integration_rung_load.py`, the same as the live test.
2. **Independence:** not independent of the four-part score. Same rows, smaller question. They must never be added up or counted as two findings.
3. **Theory:** for straight-line forecasts this is Granger causality, which equals transfer entropy for Gaussian data (Barnett, Barrett and Seth 2009). Triples use the
   minimum-information cut. The one-chance rule is Westfall and Young's max-T. Taking causes out again is Freedman and Lane's.
4. **Can it rest?** Yes. With no link it names nothing in at least 95% of made-up windows. Real data is not looked at until the rules are frozen.
5. **Already exists?** `orion/substrate/causal_geometry_engine.py` finds pairwise links between services from bus traffic. This is between Orion's experiences. Neither replaces the other.
6. **Reversible?** Yes. Four columns nothing else reads. Same shadow as the live measure while an attention test is open.

## Files likely to touch

- `orion/substrate/integration_pairs.py` (new: the score, from the probe) and its tests
- `orion/substrate/integration_measure.py`, `orion/schemas/integration_measure.py`
- a migration and both grants for the four columns
- `services/orion-durable-runs` README and tests, `orion/sentience_striving_program/instruments.yaml`

## Non-goals

- No rescoring of 2026-11-25 to 2026-12-22, and no change to its result.
- No new parts, steps or passes. No choosing of pairs after looking.
- No reward, goal, gate or attention weight reads it. Not evidence of sentience.

## Acceptance checks

1. The frozen rules (ten groups, 1,000 orders, 5%, first window) are held by a test before any real window is scored.
2. On made-up windows, with missing hours too: at most 5% name a link when there is none, in the worst case, on windows the bar was not taken from.
3. The bar and the found-rates are measured again in each real window, and stored in the row.
4. A week whose controls fail says `could_not_measure` for the groups and leaves the four-part answer alone.
5. No row before the window ending 2027-01-18 holds a group result.
6. The extra cost is measured. From the probe I expect about one CPU-hour a week on top of the live run, at lowest priority. UNVERIFIED.

## Recommended next patch

**Patch 1,** offline only: move the score out of the probe into its own module, add missing hours, freeze the rules with a test, and repeat the tables above.
Stop there if check 2 fails.
**Patch 2:** the four columns, the wording and the weekly run, live before Monday 2027-01-18, 09:00 UTC.
