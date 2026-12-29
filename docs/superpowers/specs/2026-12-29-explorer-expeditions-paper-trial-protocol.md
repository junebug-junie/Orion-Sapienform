# Expeditions, step 0: the paper trial's protocol

Written and committed before any scored model call. The job and the decision rules are in the design, `2026-12-25-explorer-expeditions-design.md`, "Step 0". This file fixes everything the design leaves open. A change after the first scored call ends the trial.

Reviewed 2026-12-29 by a separate agent, which found no outcome leak and no sign error. Its other findings changed this file and the code.

Status: Phase A. No scored call has been made. The scored run needs its own go from the coordinator, and a choice of cards (below).

## The question

Orion's curiosity runs end in bets on a number in the database. Can two rival workers guess how those bets came out better than one checker, on the same records, with the same number of model calls? Can either beat Orion's own stated chance?

## Sample

- Table `curiosity_finding_bet`, graded in `prediction_turn_self_bet` (`bet_id` = `curiosity.finding:<run_id>`) by orion-prediction, with code.
- Frozen 2026-12-29 03:15Z in `services/orion-explorer/evals/expeditions_trial_freeze.json`: ids, results, stated chances, clusters, and a hash of each bet's records.

| | Bets | True | Not | Clusters | Clusters with a miss | Orion's stated chance | Constant, sees itself | Constant, leave one out |
|---|---|---|---|---|---|---|---|---|
| **Main: every clear bet at the freeze** | 95 | 79 | 16 | 65 | 12 | 0.393 | 0.453 | 0.464 |
| Second: the design's 77 | 77 | 61 | 16 | 51 | 12 | 0.429 | 0.511 | 0.524 |

The design's numbers are reproduced (77 / 61 / 16 / 0.428 / 0.511). Its 6 void bets are left out in both. **This is a change from the design,** which says "the same 77". The change was set in the task for this trial, before any scored call, but after the 18 new results were known. All 18 bets graded since then came true, so the main sample has more bets and no more misses.

## What each way may see

| | Orion's stated chance | One checker | Red and Blue |
|---|---|---|---|
| The query, the number rule, the time of the bet, the deadline | yes | yes | yes |
| Everything else Orion had in that run | yes | no | no |
| Records dated before the bet (below) | what Orion looked at | yes | yes, the same ones |
| Orion's stated chance, the "why", the finding, the run id | its own | **no** | **no** |
| How often bets come true | no | **no** | **no** |

The last two rows are choices. The stated chance and the why would make ways 2 and 3 a copy of way 1. The base rate would give both a prior that neither earned. The price: way 1 knows more than ways 2 and 3, so losing to it does not show that checking is useless.

The run reads only the stored library. The library has six fields, none of them the result, the stated chance or the why, and the loader refuses a seventh.

## Records

Code builds them, with no model, before the run, and stores them once (`expeditions_records.py`). At most 12 a bet, in a fixed order:

1. The bet's own query over up to six earlier windows, each one bet-length further back. The newest ends when the bet was placed. Every time in the query is moved back.
2. Rows a day in each table the query reads, for the 14 days before the bet.
3. The five newest rows of each of those tables before the bet, 240 characters each. If a newer row was changed after the bet, the list is left out, because it would make the table look quiet.

95 bets have 462 records: 354 numbers, 59 day lists, 49 row lists. 19 bets have none, 5 of them misses. They stay in the sample: both ways answer from the question alone.

### Leaks looked for, and what was done

| Leak | Finding | Rule |
|---|---|---|
| Rows changed after the bet | 14 of the usable tables have updates | A row counts only if every time stamped on it is at or before the bet. A window that loses more than 2% of its rows this way is left out |
| Rows changed with no stamp | `vision_motion_story`, `vision_events`, `vision_individual`, `cognition_traces`, `chat_history_log` | Never read |
| No time on a row | `dream_replay_item`, `world_pulse_read_seed` | Never read |
| Things that only have a present (grants, live row counts, views) | 6 bets | No record |
| Tables taken as never changed or never pruned | Checked against the database's own update and delete counts, which start 2026-11-24, before the first bet | The library is not built if one disagrees |
| Old rows deleted since | 10 tables | A window older than the oldest row is left out |
| A record that quotes the bet | Searched every record for the run id and for 8 words in a row of the why. One hit, a run id | That record was removed |
| Is the moved query right? | With no move, it gives the stored result for 69 of the 81 bets it can be built for. The other 12 differ in tables with deleted or changed rows, which the rules above leave out | |
| Bets that share a cause | One run never has two bets. But three misses are the same table in the same three days, and six bets are on `want_ledger` in overlapping windows | Clusters |

What is left: whether a bet has records at all depends on what was deleted since, and misses have fewer (11 of 16 against 65 of 79). Ways 2 and 3 share this, so it can not favour one over the other. It can cost both against way 1.

**Clusters.** Two bets are in one cluster when they have the same query (numbers and times aside), share a belief link, or read a shared table in overlapping windows. Links chain.

## The three ways

Each answer is a chance that the number will be as the bet says, held between 0.02 and 0.98, as Orion's own are.

1. **Orion's stated chance**, as stored.
2. **One checker, as investigations work.** The loop, the limits and the readers of `orion/exploration/investigation.py`: say the claim and what would break it, open up to 3 records, at most 3 rounds, then answer. The options show the record's own words, as they do there. It differs in four things: the question is a bet and not a thread, the answer holds a chance, nothing is opened before the first claim, because the finding's own records are held back, and an opened record is shown whole, not cut to 280 characters. One checker makes 4 calls, so to spend way 3's calls it is run again from the start, blind to the runs before. The answer is the mean in log odds. Its runs take turns on the two cards. The first run has 4 calls whenever there are records, and 2 when there are none.
3. **Red and Blue.** The first says which answer it thinks right. The second must hold the other. Each also gives its honest chance: the mean of the two is the starting weight. Each proposes up to 4 tests from labels alone. Code mixes them, so nobody can tell whose a test is. Each says what every test would show if it were right, and how sure it is. Both are stored. Only then is a place opened. Code picks the test with the most worth for its cost (a number costs 1, a text costs 2). Code grades numbers. A reader sees one record and one question, and not the bet, the sides or the chances. Its quote must be in the record, and not only in the title. One test a place.
   Chances are held between 5% and 95%. It stops when one side holds 90% after 3 graded tests, when no test left is worth 0.02 nats, or after 6 texts.

A coin fixed by the bet's id says which card goes first, which reads and which starts way 2, so no model is always Red.

**Calls.** Way 3 makes 2 calls without records, and 6 to 12 with. Way 2 gets the same number, bet by bet. If its last run stops early, one call can be left that no run can use. The bets where that happens are counted. A second try after an unusable answer is on top, for both.

## Models and cards

| | Lane | Model |
|---|---|---|
| Card A | `fast` (gpu3) | Qwen3.5-9B |
| Card B, preferred | `agent-deep` (hecate) | Tinfield-1. Needs Juniper to lend the card |
| Card B, if not lent | `agent` (gpu1) | Qwen3.8-Flash-Next |

Cards for the scored run: `fast` and `agent-deep`.

The pair is written on that line and committed before the first scored call, for all bets. The run reads the line and refuses any other pair. First, 3 bets that will not be scored must go through on that exact pair. So far every dry run used one model on both sides.

Temperature 0.3, thinking off, 1200 tokens (300 for a reading), a fixed seed for each call. Prompts are the code in `run_expeditions_paper_trial.py` at the commit of this file. They were changed three times after dry runs on bets that will not be scored, because the small model copied example numbers, read "chance" as the chance of its own answer, and thought that no rows would be stored after "now".

**Manners.** Priority background, class `operator_*`, last in the pool's line. Never chat's card, never route `prime`. Before each call the pool is read, and the trial waits while any work of anybody's is queued for that card, while the card is full, or while it is not lent. One call at a time in all. `~/.orion/expeditions-trial/STOP` ends the run, and the same command goes on from there.

## Unusable answers, ties, broken calls

- An answer that breaks a rule is asked for once more, with the reason. This includes "no" with a chance over one half.
- A checker with no usable end counts as 0.5. A side with no usable opening counts as 0.5. No usable tests or guesses: the starting weight stands. No usable reading: "unclear", which moves nothing. **No bet is dropped.**
- No reply at all (a busy or broken card) is not an answer. The run stops and goes on later.
- An empty reply, a lane that changes its model, or two lanes with one model stops the run.
- A card with more than 15% unusable steps, after 20 steps, ends the run unscored.
- Nothing is scored until every bet is done, with the same code, list and records as at the start.
- Equal losses are not a win.

## Score and test

Log loss in nats, mean over bets. **Beats** means: a lower mean loss, and p < 0.05 in a two-sided paired permutation test that turns the sign of a whole cluster at once (100,000 draws, seed `expeditions-paper-trial-1`).

From the design, not to be changed:

1. Rivals beat the one checker on the main sample: they earn their place. If not, the rivalry is dropped.
2. Neither beats Orion's stated chance: stop, and bring that to Juniper before anything is built.

**A win can be hollow.** The checker often answers at the extremes, and a wrong 0.02 costs 3.9 nats. In the reviewer's simulation, a copy of its answers with half the log odds "beat" it in 67% of tries when it was right 80% of the time. So if the rivals win, but lose to the leave-one-out constant, or do not lead once both are rescaled the same way (a shift and a stretch in log odds, fitted on the other clusters), the result is written "less sure of itself, not shown to be better". The design's rule is still reported as it stands, beside that line.

The main sample decides. Also reported, deciding nothing: the design's 77, only the bets with records, the first checker alone (4 calls, exactly as built), the rivals before anything was opened, the rivals from an even start, rivals and checker against the leave-one-out base rate, how often a true bet got a higher chance than a false one (AUC), how the endings fall, and one line with no model in it: how often the earlier windows kept the rule, plus one yes and one no.

## What it can show

Simulated from the frozen list. The one checker is taken to be as good as Orion's stated chances. The rivals are the same, moved toward the truth, with noise of their own. "Noise" is how far two honest ways differ on one bet, in log odds.

| Noise | Gain seen about half the time | Gain seen nearly always (95%) |
|---|---|---|
| 0.5 | 0.035 nats | 0.08 nats |
| 1.0 | about 0.06 nats | 0.12 nats |
| 2.0 | 0.10 nats | 0.20 nats |
| 3.0 | 0.13 nats | 0.24 nats |
| 4.0 | 0.14 nats | 0.27 nats |

In the last dry runs the two ways were 0, 1.9 and 4.0 apart in log odds. So the last three lines are the likely ones. Orion leads the leave-one-out constant by only 0.07. **The trial will probably miss any gain under about 0.15 to 0.2 nats, which is two to three times Orion's own lead.** "Not shown" will not mean "no better". The 16 misses sit in 12 clusters, and 5 of them have no records.

In 2 of the 3 last dry runs the small model still argued that no rows can exist because the deadline is in the future. A bad result may say more about that model than about rivals.

It tests the betting, on these models. It does not test travel, the web, or stronger models.
