# Notes on the timing test that was tried and dropped

These are the working notes of the first version. The design that replaced it is `docs/superpowers/specs/2026-12-24-integration-pairs-and-triples-design.md`. Kept for the measurements, and for the weakness it found in the live weekly test.

**Read with care, after Orion's review of 2026-12-24:**

- The first table of false links uses days that start at midnight UTC. Do not quote it as what the design does. With days that start at midnight in Denver the plain case is 4%, and "all answer Juniper one after another" is 6%.
- How far each part's days really differ is now measured (`real_daily_swings.json`, 26 Denver days, each part alone): 0.27 prime, 0.19 inquiry, 0.19 imagining, 0.35 seeing. The sizes 0.4 and 0.7 below are larger than that. With the real sizes fully shared, the live
  four-part test reads "one system" in 1.5% of windows (all day) and 0.3% (daytime). It is a rough measure from one window, and Thanksgiving is in it.
- "One way only" says how well this simulator's planted link is found. It says nothing about which of Orion's parts leads another.
- The "ten quieter days" were chosen to look like a holiday. They were not fitted to a real dip.
- `inputs.json` holds a hash of the habits the made-up windows were built from, and the numpy version. A rerun writes it again, so a changed past shows.

**Status: not ready to build.** Design, 2026-12-24. Issue #3296, epic issue #5159. Nothing here is built, except one script that runs on made-up data. It adds to
`docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md` and changes nothing in it.

## Arsonist summary

The live test asks one question: do prime, inquiry, imagining and seeing move as one? A strong link between only two of them reads as
"none seen". This design asks the smaller question, for all six pairs and all four triples, and names the ones it finds.

The obvious way does not work. Running the live test on two or three parts at a time names a link that is not there in 34% to 41% of ordinary made-up
windows. Correcting for ten chances still leaves about 13% to 17%. The live test compares the real order with whole-day shifts, and a pair
has only twelve different ones.

Taking each part's own level of each day out, and giving each part's days an order of its own a thousand times, does much better: 2% to
4.3% in ten of the eleven no-link cases first tried. **But it is not safe enough to use on Orion.** A second review found what those cases missed. When
all parts share a daytime that is busier on some days than on others, it names a link that is not there in 31% of windows at a middling swing
and 84% at a large one. That is what an ordinary week can look like.

That can be repaired by taking slower movement inside the day out too. The repair costs most of what the test can see: only prime + seeing is
still found more often than not.

**Recommendation: do not build this yet.** First find out, on made-up windows only, whether a longer window gives the lost sight back. If it does not,
drop the pairs idea or keep it to prime + seeing.

**The live four-part test has a weakness of the same kind.** When its parts only share busy and quiet days, and nothing links them, it says "one system" in 25.5% of made-up
windows at a middling swing and 83.5% at a large one. It already checks for shared weekends and lasting changes, not for this. The weakness can only make a false yes, so the published "none
seen" stands. A yes from any week must not be believed until this is ruled out. Nothing in this change alters the live test.

## Current architecture

- `orion/substrate/integration_rung.py` scores the four parts. It is live once a week as `integration.measure` (PR #5852) and writes one
  `integration_measure` row.
- The size is the weakest cut, so one part that stands alone brings the whole result to nothing. That is right for "as one" and blind to pairs.
- `docs/superpowers/evidence/2026-12-23-integration-rung-limits/` says a linked pair is found in 71% to 100% of windows when scored alone.
  **That was too good.** It used the whole-day shifts, and nobody had measured their false alarms for a pair. This design replaces those numbers.
- The live four-part test reads no link as a link in 0 of 100 windows. When only some of the parts are linked it says "above" in 0% to 10% (same file).

### What the published result already hints

The one real run (`docs/superpowers/evidence/2026-12-23-integration-rung/results.json`, main pass `3a_others_waits`) printed the cost of all fourteen ways to split the four parts. All are below zero in that pass. The strict pass `3b_all_waits` has one just above. On made-up windows that happens in
79% with no link, and in only 0% to 1.5% when two of prime, inquiry and seeing are linked both ways at 1.5 times.
So a strong two-way link among those three was less likely in that window. If half of each part's spread lasts a whole day it is weaker
evidence: all fourteen are below zero in 8% to 23.5% of such windows. One-way links are much less ruled out: 2.5% to 47.5%.
This was found after looking. It is a hint, not a result, and it is why that window cannot be used again.

## How it scores

1. **Same start.** Same four parts, same rows, one-hour steps, and the same shared causes taken out (Juniper's turns and other jobs' waits: the headline pass).
2. **Each part's level of each day is taken out.** A quiet holiday or a busy week that all parts share then goes out,
   but only if the days start where the change does. They must start at midnight in Denver, not midnight UTC. A shared daytime level does not go out (see below). Weekends also get a time of day of
   their own.
3. **One cost per group.** For a pair: how much worse each part's next hour is forecast without the other. For a triple: its weakest split.
   Always on held-out days, and only on that group's own rows.
   This is not a strict forecast: a day's level is worked out from all its hours, later ones too. The copies are treated the same way.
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

The script also measures a bar that covers the last case. It is 0.999. Strong pairs barely change (prime + seeing 100% to 99.2%), weak ones mostly go (prime + imagining 45% to 15%).

### What those cases missed

In the table above every shared change starts exactly at midnight UTC, where the test's days start too. That flatters it. These are 200 windows a case with days that start at midnight
in Denver, and a shared level drawn afresh each day (`--swings`, `swings.json`). "Slow waves" are half-waves taken out of every day beside its level.

| No link planted: any group named | Daily level only | and 2 slow waves | and 3 | and 4 | and 6 |
|---|---|---|---|---|---|
| Parts on their own | 4% | 4% | 3.5% | 3.5% | 2% |
| Shared level, all day, 0.4 | 3.5% | 4% | 3% | 3.5% | 4% |
| Shared level, all day, 0.7 | 2% | 4% | 3.5% | 3% | 2.5% |
| Shared level, daytime, 0.2 | 5% | 4.5% | 3% | 3.5% | 3.5% |
| Shared level, daytime, 0.4 | 31% | 2% | 1% | 2.5% | 3.5% |
| Shared level, daytime, 0.7 | 83.5% | 7.5% | 6% | 6.5% | 3.5% |
| Shared level, daytime, edges move, 0.2 | 3.5% | 3% | 3.5% | 2.5% | 3.5% |
| Shared level, daytime, edges move, 0.4 | 20% | 5.5% | 1.5% | 3.5% | 2% |
| Shared level, daytime, edges move, 0.7 | 78.5% | 16.5% | 5% | 6% | 4% |
| Shared level, ten quieter daytimes, 0.8 | 11% | 6.5% | 3% | 4.5% | 3.5% |
| All answer Juniper one after another | 6% | 3% | 3.5% | 2.5% | 3.5% |

| Linked both ways: the pair is found | Daily level only | and 2 slow waves | and 3 | and 4 | and 6 |
|---|---|---|---|---|---|
| prime + inquiry | 54.5% | 33.5% | 23% | 15% | 8.5% |
| prime + imagining | 14% | 10% | 3% | 2% | 1.5% |
| prime + seeing | 88% | 80.5% | 59% | 46.5% | 26.5% |
| inquiry + imagining | 2% | 0.5% | 0.5% | 0.5% | 0.5% |
| inquiry + seeing | 70% | 20.5% | 4.5% | 3% | 1% |
| imagining + seeing | 13% | 1.5% | 0.5% | 0% | 1% |

- With days that start at midnight in Denver, a shared level that lasts the whole day is harmless. With days that start at midnight UTC it is not: the reviewer's own, simpler
  simulation named a link in 52% of windows at 0.4.
- A shared daytime level needs about three slow waves out. The sizes are how far the level moves from day to day, on a log scale: at 0.4 a busy day has about 1.5 times the rows of an ordinary one.
- How large this swing is in Orion's real weeks is not known. Nobody has measured it, and Juniper's turns and other jobs' waits, already taken out, may cover part of it.
- With three slow waves out, only prime + seeing is found in more than half of windows. In these rows half of each part's own spread lasts a day, which is the harder case.

### The live four-part test, on the same shared levels

400 windows a case, its own whole-day shifts, no link planted (`--live-swings`, `live_swings.json`).

| Shared level | Reads as one system |
|---|---|
| None | 0% |
| All day, 0.2 / 0.4 / 0.7 | 1.3% / 25.5% / 83.5% |
| Daytime, 0.4 / 0.7 | 3% / 37.5% |
| Daytime, edges move, 0.7 | 42.2% |

The likely repair is a control for it, or taking each day's level out there too. That is a change to a live measure, so it is a separate decision.

### What it can see

**These are the rates before the repair above, so they are too good.** 120 windows each, a link of 1.5 times. The three cells marked * use a different made-up push, one that
follows imagining's rows. With the same hidden push as every other cell they are 1.7%, 0% and 0%.

| Pair | Linked both ways | Both ways, half of each spread lasts a day | One way only |
|---|---|---|---|
| prime + inquiry | 95% | 73.3% | prime to inquiry 93.3%; inquiry to prime 0% |
| prime + imagining | 45% | 19.2% | prime to imagining 53.3%; imagining to prime 100%* |
| prime + seeing | 100% | 100% | prime to seeing 100%; seeing to prime 40.8% |
| inquiry + imagining | 2.5% | 0.8% | inquiry to imagining 4.2%; imagining to inquiry 100%* |
| inquiry + seeing | 98.3% | 94.2% | inquiry to seeing 16.7%; seeing to inquiry 93.3% |
| imagining + seeing | 36.7% | 26.7% | imagining to seeing 100%*; seeing to imagining 59.2% |

All three of a triple linked: prime + inquiry + imagining 44.2%; prime + inquiry + seeing 100%; prime + imagining + seeing 66.7%; inquiry + imagining + seeing 43.3%.

### What it cannot see

- **Links in which inquiry leads.** Its busy spells last for many hours, so most of them go out with the daily level. Inquiry pushing prime was never found.
- **A hidden state of imagining.** Its count of rows does not show when it is busy beyond chance. A push that follows its rows is found (last column). A push from a
  busyness its rows do not show cannot be.
- **Links slower than a day or faster than an hour,** and parts outside the four.
- **Whether a link is direct.** When one part strongly drives the other three (2.2 times), pairs that only share that driver are named in 86% to 94% of windows for prime,
  inquiry and seeing. The second label still names such a pair in 39%, 74% and 33% of them, so it is weak. So the wording is always "linked, directly or through another part".
- **A shared daytime that differs from day to day,** for a reason that is not in the shared causes. Juniper being home or away could do it. It reads as a link, as above.

A real link also raises the odds of naming a wrong group beside it: up to 11% at 1.5 times.

## Missing questions

One for Juniper: spend one more offline check on a longer window (eight weeks instead of four), or stop here? I recommend the check. It scores nothing real.

Decided here for any later version, and hers to change:

- Ten groups and no others. The four-part answer stays the headline and is never replaced by a pair. A linked pair is not called integration.
- **One week is never a finding.** A weekly test that is wrong 4% of the time would name about two false links a year, and neighbouring weeks share 20 of 27 days, so
  one false link can last for weeks. A week says "seen in this window". Only the same group again in the first later window that shares no day is "found".
  One try: a miss is written down and the group starts over, or the chances would grow every week.

Not known yet: how the false alarms behave when hours are missing. The made-up windows had none missing. Any later version must show it before anything real is scored.

## Proposed schema / API changes

Additive, on the same weekly row. No new table, verb, workflow or clock.

- `integration_measure.groups` (jsonb, may be null): per group its size, how sure, whether it passed, the second label for pairs, and how often this window's own
  controls find a link of 1.5 times there.
- `groups_outcome` (`some_seen`, `none_seen`, `could_not_measure`, `not_scored`) and `groups_sentence` (text).
- The four-part fields, sentence and outcome do not change. Weeks before it goes live say `not_scored` and why.
- Every reader of `IntegrationMeasureV1` learns the fields before the writer sends them.

The sentences, fixed now:

| Finding | Sentence |
|---|---|
| One or more pass | "Seen in this window: [groups, sizes] linked from hour to hour, directly or through another part." For a pair with the second label: "[pair] still shows after what the other two parts say is taken into account, which does not rule out a shared driver." |
| The same group passed again in the first later window that shares no day | adds "Found: it was also seen in [window]." |
| None pass | "No hourly link seen between any two or three of the parts. This window would find a link of 1.5 times in [lowest]% to [highest]% of cases, depending on the pair and on which part leads." |
| The controls fail | "Could not measure." |

### Metric gate

1. **Provenance:** `temporal_self_event` rows through `integration_rung_load.py`, the same as the live test.
2. **Independence:** not independent of the four-part score. Same rows, smaller question. They must never be added up or counted as two findings.
3. **Theory:** close to Granger causality, but not equal to it, because the day's level uses later hours. Granger causality equals transfer entropy for Gaussian data (Barnett, Barrett and Seth 2009). Triples use the
   minimum-information cut. The one-chance rule is Westfall and Young's max-T. Taking the causes out again is Freedman and Lane's.
4. **Can it rest?** Only partly. A shared daytime that differs from day to day keeps it lit. **This is the gate it fails today.** Real data is not looked at until the rules are frozen.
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

For any later version:

1. The frozen rules (ten groups, 1,000 orders, 97.5%, days from midnight in Denver, what is taken out of each day, first window) are held by a test before any real window is scored.
2. On at least 1,000 made-up windows a case, with missing hours too, no case names a link in more than 6% when there is none. That includes every
   shared-daytime case above.
3. Every real window measures its own false alarms and found-rates first and stores them, on at least 1,000 made-up windows a case, all cases of check 2. If even the low end of the
   likely range is over 6%, the groups say `could_not_measure` and the four-part answer stands alone.
4. No window that began before the rules were frozen is scored.
5. "Found" appears only when the first later window that shares no day shows the same group.
6. The extra cost is measured. The review measured 0.6 to 0.8 CPU seconds a made-up window, so check 3 would cost a few hours of CPU a week.
7. At least three of the six pairs are found in 80% of windows at 1.5 times. Otherwise it is not worth its place.

## Recommended next patch

**One offline check, no patch to anything live:** repeat the swings table with windows of eight weeks. If checks 2 and 7 can both hold, write the frozen module next.
If not, stop, and say so here.

## Review

Two independent reviews. The first, of the first draft, found that a slow change all parts share read as a link in up to 98% of windows, that the draft's first window held Christmas,
and that a blind spot for imagining was partly made by the simulator. The second, of the rewrite, found the midnight and daytime problem above, a "found" rule that allowed endless
tries, numbers shown without their worse neighbours, and six ways to break the script that no test caught. I repeated the daytime case with the four parts' real habits, and it held. It is why the
recommendation changed from "build it" to "do not build this yet".
