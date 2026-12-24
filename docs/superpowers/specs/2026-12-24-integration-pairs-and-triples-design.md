# Which of Orion's parts are linked, in twos and threes

Design, 2026-12-24. Issue #3296, epic issue #5159. Nothing here is built, except one script that runs on made-up data. It adds to
`docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md` and changes nothing in it.

## Arsonist summary

The live test asks one question: do prime, inquiry, imagining and seeing move as one? A strong link between only two of them reads as
"none seen". This design asks the smaller question, for all six pairs and all four triples, and names the ones it finds.

The obvious way does not work. Running the live test on two or three parts at a time names a link that is not there in 34% to 41% of ordinary made-up
windows. Correcting for ten chances still leaves about 13% to 17%. The live test compares the real order with whole-day shifts, and a pair
has only twelve different ones.

What works: take each part's own level of each day out, then give each part's days an order of its own, a thousand times. That names a false link in 2% to
4.3% of made-up windows, in every case tried but one. The one is a run of days when only everybody's daytime changes: 13.7%. Holidays look like that.

**Recommendation:** build it. Score it first on the window 2027-01-05 to 2027-02-01, after the holidays. Say a link is found only when a second window that shares
no day with the first shows it too: 2027-02-02 to 2027-03-01.

The price: it sees only links that work from hour to hour inside a day, and some pairs hardly at all.

## Current architecture

- `orion/substrate/integration_rung.py` scores the four parts. It is live once a week as `integration.measure` (PR #5852) and writes one
  `integration_measure` row.
- The size is the weakest cut, so one part that stands alone brings the whole result to nothing. That is right for "as one" and blind to pairs.
- `docs/superpowers/evidence/2026-12-23-integration-rung-limits/` says a linked pair is found in 71% to 100% of windows when scored alone.
  **That was too good.** It used the whole-day shifts, and nobody had measured their false alarms for a pair. This design replaces those numbers.
- The live four-part test reads no link as a link in 0 of 100 windows. When only some of the parts are linked it says "above" in 0% to 10% (same file).

### What the published result already hints

The one real run printed the cost of all fourteen ways to split the four parts. All are below zero. On made-up windows that happens in
79% with no link, and in only 0% to 1.5% when two of prime, inquiry and seeing are linked both ways at 1.5 times.
So a strong two-way link among those three was unlikely in that window. One-way links are much less ruled out: 2.5% to 47.5%.
This was found after looking. It is a hint, not a result, and it is why that window cannot be used again.

## How it scores

1. **Same start.** Same four parts, same rows, one-hour steps, and the same shared causes taken out (Juniper's turns and other jobs' waits: the headline pass).
2. **Each part's level of each day is taken out.** Then a quiet holiday or a busy week that all parts share cannot pass for a link. Weekends also get a time of day of
   their own.
3. **One cost per group.** For a pair: how much worse each part's next hour is forecast without the other. For a triple: its weakest split.
   Always on held-out days, and only on that group's own rows.
4. **What it is compared with.** 1,000 copies, each part's days in an order of its own. Steps across midnight are not scored, in the real order either.
   The shared causes are taken out of every copy again after the move, because taking the same causes out of two parts leaves the same small error in both.
5. **One chance for all ten.** A group must cost something and beat 97.5% of the copies' best group, not of its own copies.
6. **A second label for a pair that passed:** "adds something the other two parts do not already say". It is a label, never a second chance to pass.

### How often it is wrong

Made-up windows with no link, 300 each. A cell is how often any of the ten groups is named. "Shifts" is the live test's comparison with one chance for all ten.
"Days" is step 4 without step 2. Script: `scripts/integration_pairs_probe.py`. Results: `docs/superpowers/evidence/2026-12-24-integration-pairs-probe/`. No real window was scored.

| No link planted | Shifts | Days | **This design** |
|---|---|---|---|
| Parts on their own | 17.3% | 6% | 2% |
| Half of each spread lasts a day | 15.7% | 3.7% | 2.3% |
| Half of each spread lasts for days | 14% | 8.7% | 4.3% |
| All answer Juniper in the same hour | 16.3% | 4.7% | 2.7% |
| All answer her one after another | 13.3% | 3% | 4.3% |
| All answer her hours apart | 15.7% | 5.7% | 4.3% |
| All quieter at weekends | 60.3% | 72.7% | 3.3% |
| All quieter at weekends, by day only | 21.7% | 20.3% | 3% |
| All quieter from the middle on | 53.3% | 98.3% | 2.7% |
| All quieter for ten days | 56.3% | 88.7% | 2.7% |
| **All quieter for ten days, by day only** | 28% | 31.3% | 13.7% |

With 300 windows, 4.3% could be anything from about 2.5% to 7%.

The script also measures a bar that covers the last case. It is 0.999, and it cuts what the test finds by about half. Waiting until after the holidays costs less.

### What it can see

120 windows each, a link of 1.5 times.

| Pair | Linked both ways | One way only |
|---|---|---|
| prime + inquiry | 95% | prime to inquiry 93.3%; inquiry to prime 0% |
| prime + imagining | 45% | prime to imagining 53.3%; imagining to prime 100% |
| prime + seeing | 100% | prime to seeing 100%; seeing to prime 40.8% |
| inquiry + imagining | 2.5% | inquiry to imagining 4.2%; imagining to inquiry 100% |
| inquiry + seeing | 98.3% | inquiry to seeing 16.7%; seeing to inquiry 93.3% |
| imagining + seeing | 36.7% | imagining to seeing 100%; seeing to imagining 59.2% |

All three of a triple linked: prime + inquiry + imagining 44.2%; prime + inquiry + seeing 100%; prime + imagining + seeing 66.7%; inquiry + imagining + seeing 43.3%.

### What it cannot see

- **Links in which inquiry leads.** Its busy spells last for many hours, so most of them go out with the daily level. Inquiry pushing prime was never found.
- **A hidden state of imagining.** Its count of rows does not show when it is busy beyond chance. A push that follows its rows is found (last column). A push from a
  busyness its rows do not show cannot be.
- **Links slower than a day or faster than an hour,** and parts outside the four.
- **Whether a link is direct.** When one part strongly drives the other three (2.2 times), pairs that only share that driver are named in 86% to 96% of windows for prime,
  inquiry and seeing. The second label helps, but not always. So the wording is always "linked, directly or through another part".
- **A run of days when only everybody's daytime changes,** for a reason that is not in the shared causes. Juniper being away for a week could do it. That reads as a link in about 14% of windows.

A real link also raises the odds of naming a wrong group beside it: up to 11% at 1.5 times.

## Missing questions

One for Juniper: build it like this, with the first window after the holidays? I recommend yes.

Decided here, and hers to change:

- Ten groups and no others. The four-part answer stays the headline and is never replaced by a pair. A linked pair is not called integration.
- **One week is never a finding.** A weekly test that is wrong 4% of the time would name about two false links a year, and neighbouring weeks share 20 of 27 days, so
  one false link can last for weeks. A week says "seen in this window". Only the same group in two windows with no shared day is "found".

Not known yet: how the false alarms behave when hours are missing. The made-up windows had none missing. Patch 1 must show it before anything real is scored.

## Proposed schema / API changes

Additive, on the same weekly row. No new table, verb, workflow or clock.

- `integration_measure.groups` (jsonb, may be null): per group its size, how sure, whether it passed, the second label for pairs, and how often this window's own
  controls find a link of 1.5 times there.
- `groups_outcome` (`some_seen`, `none_seen`, `could_not_measure`, `not_scored`) and `groups_sentence` (text).
- The four-part fields, sentence and outcome do not change. Weeks before 2027-02-01 say `not_scored` and why.
- Every reader of `IntegrationMeasureV1` learns the fields before the writer sends them.

The sentences, fixed now:

| Finding | Sentence |
|---|---|
| One or more pass | "Seen in this window: [groups, sizes] linked from hour to hour, directly or through another part." For a pair with the second label: "[pair] also holds beyond what the other two parts say." |
| The same group also passed in a window that shares no day | adds "Found: it was also seen in [window]." |
| None pass | "No hourly link seen between any two or three of the parts. This window would find a link of 1.5 times in [lowest]% to [highest]% of cases, depending on the pair and on which part leads." |
| The controls fail | "Could not measure." |

### Metric gate

1. **Provenance:** `temporal_self_event` rows through `integration_rung_load.py`, the same as the live test.
2. **Independence:** not independent of the four-part score. Same rows, smaller question. They must never be added up or counted as two findings.
3. **Theory:** for straight-line forecasts this is Granger causality, which equals transfer entropy for Gaussian data (Barnett, Barrett and Seth 2009). Triples use the
   minimum-information cut. The one-chance rule is Westfall and Young's max-T. Taking the causes out again is Freedman and Lane's.
4. **Can it rest?** Yes. With no link it names nothing in about 96% of made-up windows or more, outside the daytime case. Real data is not looked at until the rules are frozen.
5. **Already exists?** `orion/substrate/causal_geometry_engine.py` finds pairwise links between services from bus traffic. This is between Orion's experiences. Neither replaces the other.
6. **Reversible?** Yes. Three columns nothing else reads. Same shadow as the live measure while an attention test is open.

## Files likely to touch

- `orion/substrate/integration_pairs.py` (new: the score, from the probe) and its tests
- `orion/substrate/integration_measure.py`, `orion/schemas/integration_measure.py`
- a migration and both grants for the three columns
- `services/orion-durable-runs` README and tests, `orion/sentience_striving_program/instruments.yaml`

## Non-goals

- No rescoring of 2026-11-25 to 2026-12-22, and no change to its result.
- No new parts, steps or passes. No choosing of pairs after looking.
- No reward, goal, gate or attention weight reads it. Not evidence of sentience.

## Acceptance checks

1. The frozen rules (ten groups, 1,000 orders, 97.5%, daily level out, first window) are held by a test before any real window is scored.
2. On at least 1,000 made-up windows a case, with missing hours too, no case but the daytime one names a link in more than 6% when there is none.
3. Every real window measures its own false alarms and found-rates first and stores them. Over 6%, the groups say `could_not_measure` and the four-part answer stands alone.
4. No row before the window ending 2027-02-01 holds a group result.
5. "Found" appears only with a second window that shares no day.
6. The extra cost is measured. I expect about half an hour of CPU a week, at lowest priority. UNVERIFIED.

## Recommended next patch

**Patch 1,** offline only: move the score out of the probe into its own module, add missing hours, freeze the rules with a test, and repeat the tables above.
Stop there if check 2 fails.
**Patch 2:** the three columns, the wording and the weekly run, live before Monday 2027-02-01, 09:00 UTC.

## Review

An independent review of the first draft found that a slow change all parts share read as a link in up to 98% of windows, and that the draft's first window held Christmas.
It also found that a blind spot for imagining was partly made by the simulator. This version answers both. The rewrite itself had no second review.
