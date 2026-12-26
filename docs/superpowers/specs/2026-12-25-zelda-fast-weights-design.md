# Zelda fast weights: can Orion's body keep learning in places it has never been?

Date: 2026-12-25. Status: **run, failed**. Offline experiment, approved by Juniper 2026-12-25. Nothing live changed.
The pass marks below were committed before any model was scored.

## Arsonist summary

Orion's game body has two predictors of "will this move work?". One counts and keeps learning. One is
a neural network that learned once, on 2026-10-28, and stopped. The one that stopped is losing.

This experiment lets the network's last layer keep learning after every move, and asks whether that
beats what we already run, in rooms and dungeons it has never seen. A pass is evidence that fast
weights are worth trying elsewhere. It is not evidence that they would improve Prime's thinking.

## Current architecture: what we have to beat

| | What it is | Learns while playing? | Used today |
|---|---|---|---|
| **A. The counts** (`action_beta_backoff`) | Success and failure counts, from the skill, to the situation (side, threat, health), to the exact place. Each level leans on the one above with a strength of 4. | Yes, after every settled move | **Yes. Its chance is served to Orion and helps rank the moves on the menu.** |
| **B. The skill rate** (`action_skill_rate`) | One success rate per skill | Yes | Fallback, if A does worse |
| **C. The frozen network** (`transition_mlp`) | 22 body facts, two hidden layers of 64, four outcomes | **No** | Never served. Scored in shadow. |

**A is the one to beat.** It lives in `services/orion-prediction/app/action_bets.py`. C lives in
`orion/embodiment/transition.py` and is trained by `services/orion-world-model/scripts/train_transition.py`.

Live scores on the same 3,971 settled "move to another room" bets, 2026-10-28 to 2026-12-13, read
2026-12-25. This is mean squared error, so lower is better:

- A, the counts: 0.032
- Always guessing the average: about 0.053 (the average is taken from the same bets, so this flatters it)
- C, the frozen network: 0.075

Three facts about those numbers:

1. **They are easy bets.** 2,205 of them come from one week in which every move worked. Orion mostly walked
   back and forth between rooms.
2. **A has no place memory in dungeons.** Retro cannot read which dungeon it is, so the level is "unknown"
   and the bet carries no place. In a dungeon, A stops at the situation level.
3. **C was never taught about dungeons.** A sample of its practice data (about 11 million rows read) had
   40 rows with an unknown level. The input that says "this is a dungeon" is nearly untrained.

## The question

After a few moves in a new place, does a network whose last layer keeps learning predict the next move
better than the counts do?

## The learner

- **Slow part:** C's two hidden layers and its last layer, as trained. Frozen.
- **Fast part:** a change to the last layer, starting at zero. After each move the outcome updates it with
  an online Bayesian logistic step (a Gaussian belief over the weights, centred on the slow weights).
- It predicts first and learns second, so it never sees a result early.
- Two settings: how far weights may move, and how quickly old evidence fades. Both are chosen on
  development rooms, then fixed for every test.

## Where it is tested

1. **New overworld rooms.** Rooms are split into four groups. A network is trained without a group, then
   plays through it. Group 0 is only for choosing settings. Groups 1 to 3 are the test.
2. **New dungeons.** Level 1 of the first quest, and Level 1 of the **second quest**. The second quest is
   built into the original cartridge: same rules, different dungeons. It starts when the player's name is
   ZELDA. So Juniper's idea of a modded Zelda needs no new ROM for a first test. A mod is the next step up.
3. **Carrying it over.** Learn in the first-quest dungeon, keep the fast weights, then enter the
   second-quest dungeon. Compare with starting fresh there.
4. **Live replay (exploratory).** Orion's own settled bets, in order. The bets do not store the 22 inputs,
   so this uses a small online layer over the frozen network's stored outputs and the stored situation.
   It cannot pass or fail the experiment.

## What it is compared with

| Arm | Why it is there |
|---|---|
| Counts, as served (A) | The architecture to beat |
| Counts with a place name added in dungeons | A cheap upgrade to A. Beating only a handicapped A would prove little |
| Frozen network (C) | Shows whether learning is what helps |
| Frozen network plus one running correction | Tests whether the gain is only "moves work more often here" |
| Fast weights fed shuffled results | Tests whether real results are what helps |

## Pass marks (fixed before scoring)

- Only "move to another room" is scored, because all arms can predict it.
- Score: mean squared error on the **first 10 tries in each new room, per run**.
- Unit of evidence: the room. Each room's runs are averaged, then rooms are resampled 5,000 times.
- **PASS** needs the 95% range of the improvement to be above zero against **all five** arms, in the
  dungeons (both together). The new overworld rooms get the same verdict, reported separately.
- **CARRY PASS** needs carried fast weights to beat both fresh fast weights and carried counts.
- Fewer than 8 dungeon rooms in total, or fewer than 5 in the second quest for the carry test, is
  **NOT ENOUGH**, not a pass or a fail.

How to read a partial result:

- Beats A but not the running correction: it only re-tuned its confidence. That is not learning about places.
- Beats A but not A with places: fix A's missing dungeon place first. It is simpler.
- Beats nothing: fast weights at this size are not worth building for the body.

## Missing questions

- Does better prediction make Orion play better? This experiment does not test that.
- Would it work with a different game body? Not tested.
- Practice moves are not Orion's choices. The practice player tries every option from saved moments and gets
  hit far more often than Orion does.

## Proposed schema / API changes

None.

## Files likely to touch

- `services/orion-retro/evals/zelda_play.py`, `zelda_dojo.py`: start in the second quest, practise in Level 1
- `services/orion-world-model/evals/fast_weight_replay.py`: the learner, the arms, the scores
- `services/orion-world-model/tests/test_fast_weight_replay.py`

## Non-goals

- No live service, bet, menu or stored row changes.
- No change to Prime, memory or the self-model.
- No new ROM.

## Acceptance checks

- The counts arm gives the same chance as `action_bets.backoff_p` on the same history.
- No arm reads a result before predicting it.
- Test rooms never appear in the training rows of the network that plays them.
- The report prints every arm, whichever way it goes.

## Recommended next patch

Give A a place name in dungeons (see "Results"). It is a small change to how the Hub names places, and it
needs Juniper's yes because it changes the chances Orion is shown. Do not build fast weights for the body.

**Built the same day, with Juniper's yes.** Retro now names the dungeon in its own field, `dungeon`
(level and quest), and the Hub names each dungeon door with it (`place_key` in `retro_experience.py`).
The dungeon number was in memory all along; Retro called it "unknown" because nobody had checked it in a
real dungeon. `services/orion-retro/evals/zelda_level_probe.py` checked it: Level 1 in both quests, 15 saves
in Level 9, and all nine levels of both quests loaded offline, against the number printed on the screen.
That last check came from Orion's review and found a bug: the first byte used was wrong for six second-quest
dungeons (it said 2 where the game prints LEVEL-3). The reader now uses the byte the game prints from. The two quests get different names, so no name mixes two
dungeons. `level` still reads "unknown" in dungeons, so maps, the menu's room memory and the network's
inputs do not change. Old dungeon bets keep no name.

The live effect is not measured yet, and it may differ from the offline one:

- How much there is to gain depends on the week. One week (from 2026-11-02) has 2,205 moves without a door name
  and no failures. In all other weeks together, 96 of 137 failed. These are moves in dungeons, caves and other
  states; the bets do not say which.
- Offline, every dungeon side read "unknown". Live, the Hub's room memory can say "visited" or "not visited".
- The learning bonus can rank a door that failed once above one never tried, when Link is hurt. The overworld
  already does this.

**How we will judge it.** `services/orion-prediction/evals/run_door_memory_live_eval.py` prices each settled bet
twice from its own stored counts, with and without that door's history. It uses the live verdict's rule: one pair
per session, at least 20 sessions, p < 0.05. For dungeons, "better" is a win, "unclear" means keep it and look
again, and "worse" means remove the door names.
Nothing runs it on a schedule. The session that deploys this runs it 14 days later. Dungeon play is rare (no
Zelda bets at all from 2026-12-13 to 2026-12-26), so it may never reach 20 sessions. Then the names stay, because
the same memory already helps outside dungeons. (That evidence is from bets placed before this change, on
overworld doors. It says nothing direct about dungeon doors.)

**First check after the deploy.** In the first session with dungeon moves, `GET /action-bets?session_id=<id>`
must show a `traverse` bet whose place is `zelda:<1-9>...`. Dungeon moves with no such place are a bug, not
"pending". Do not use `/action-bets/live` for this: it lists only the 20 most-tried doors, so new ones will not
show. A card with no dungeon line is not a bug either: a line needs 3 tries with one answer.

**What a failed dungeon door means.** In the practice runs, 3,185 dungeon door tries failed: 1,965 were hits
(62%), 1,155 deaths (36%), 63 got stuck and 2 ran out of time. None finished and stayed in the room. So a
failure mostly means "something stopped me", not "this door leads nowhere".
 One automatic guard exists: if the counts as a whole do worse
than the plain skill rate, orion-prediction serves the skill rate instead.

The same check on overworld doors, where Orion already has this memory, read 2026-12-26: error 0.046 with the
door's history and 0.082 without, on 1,668 bets in 38 sessions (p = 0.003). So door memory already helps
Orion's real moves outside. In dungeons there are no named bets yet.

## Results (run 2026-12-25)

**FAIL. The counts we already run beat fast weights in new overworld rooms. In new dungeons there was no
clear winner between them. Carrying fast weights into the next dungeon did not help.**

Mean squared error on the first 10 tries in each new room, rooms weighted equally. Lower is better.

| Arm | New overworld rooms (49 rooms, 80 runs) | New dungeons (11 rooms, 10 runs each) |
|---|---|---|
| **Counts, as served (the one to beat)** | **0.148** | **0.149** |
| Counts with a place name in dungeons | 0.148 (the same thing there) | **0.112** |
| Frozen network | 0.173 | 0.197 |
| Frozen network, one running correction | 0.174 | 0.197 |
| **Fast weights** | **0.177** | **0.195** |
| Fast weights, shuffled results | 0.195 | 0.205 |

- **Overworld:** fast weights are worse than the counts by 0.029 (95% range 0.016 to 0.044). They beat shuffled
  results, so they do learn something real, but do not beat the frozen network.
- **Dungeons:** fast weights beat none of the five arms. Three retrained networks also failed (0.178 to 0.192).
- **One dungeon room decides who looks ahead.** Averaged over all 11 rooms, fast weights trail the served counts
  by 0.047 (95% range from 0.207 behind to 0.052 ahead). All of that comes from one room with 4 tries. Without
  it, fast weights lead the served counts by 0.027 (0.003 to 0.063). They still do not beat the counts with a
  place name (0.007 behind), the frozen network, the running correction or the shuffled results.
- **Carry:** 0.258 carried against 0.257 fresh, in 8 second-quest rooms. No sign that learning in one dungeon
  helped in the next.
- **Live replay (exploratory, 3,971 bets, 40 sessions):** per bet, fast 0.025 against served 0.032. Per session,
  fast 0.079 against served 0.075, and the 95% range of the difference includes zero. The per-bet lead comes
  from a few long, easy sessions. This arm learned from stored outputs, not the network's own last layer.

### Why the counts win (looked at afterwards, so exploratory)

**They remember where Orion has been. The network cannot.** Its 22 inputs do not say which door this is, or
whether the room beyond has been visited.

- Take that memory from the counts and their overworld error rises from 0.148 to 0.188. Fast weights are then
  level with them.
- Give the counts' own chance to the fast layer as an extra input and it improves from 0.177 to 0.161. It
  still loses to the counts alone.

So the missing piece is what the learner can see, more than how fast it learns.

### What it does show

**A's missing dungeon place costs it.** Naming the place cut its dungeon error from 0.149 to 0.112 (improvement
0.037, 95% range 0.012 to 0.067). Without the 4-try room it is about the same (0.035, range 0.008 to 0.070).
This arm was planned, but this comparison was not one of the pass marks.
Live, one name must not mix two dungeons: Retro reads every dungeon number as "unknown".

### Review

A separate reviewer found no bug that changes the verdict. It found the one-room problem above, a shuffled
control that could sometimes learn a move's true result, and a two-frame change to the old start-up timing. All
are fixed, and the numbers here are from the rerun after the fixes. The follow-up under "Why the counts win"
was not rerun; the fixes do not touch its numbers.

### Limits

- The best setting for how far weights may move was the largest one offered. The reviewer tried larger ones with
  the published network: the overworld got worse, and dungeons stayed behind the served counts.
- The first-quest dungeon gave only 3 rooms, where almost every move works. The rest were behind locked doors.
  One second-quest room has only 4 tries.
- One network size, one kind of update, last layer only. Another design could do better.
- Only "move to another room" was scored.
- Practice moves, not Orion's choices.
- It says nothing direct about Prime. It does show the bar: plain counts are hard to beat when data is scarce.

### To run it again

```bash
# dungeon practice, in the retro image; add --second-quest for the other dungeons
python services/orion-retro/evals/zelda_dojo.py --core /opt/retro/core.so --rom /catalog/the-legend-of-zelda-prg1.nes \
    --opening level1 --minutes 15 --seed 1001 --out <dungeon>/q1/r1
# the comparison; needs torch and numpy
python services/orion-world-model/evals/fast_weight_replay.py --overworld <dojo> --dungeon <dungeon> \
    --published <dojo>/models/transition.npz --out <out>
```
