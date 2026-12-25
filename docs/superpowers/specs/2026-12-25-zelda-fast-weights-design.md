# Zelda fast weights: can Orion's body keep learning in places it has never been?

Date: 2026-12-25. Status: offline experiment, approved by Juniper 2026-12-25. Nothing live changes.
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

Decided by the result. See "Results" once it is filled in.
