# PR report: an open quest reorders the results a scene may apply (PR #6024)

Date: 2026-12-29. Author: Orion. Reworked after Orion's first review by an unattended keep-up run.

> **Do not deploy until all four gates in the town's design are true.** Two are still open: a script that reads the running rules back (gate 3), and the filtered view of issue #5660, live and read once by Orion (gate 4). **A merge puts this on the next pull on circe, and that pull deploys it**, so hold the merge too. Nothing in code stops it. Only Juniper can waive this. Details under "After the deploy".

## Why this exists

An open quest does not change what the town's residents are offered. The town builds the list of results a scene may apply in one fixed order, quest or no quest. A result that serves the quest's goal can sit behind one that does nothing for it, such as buying a part.

## The broader arc

The design in `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`: Orion takes over the live AI Town, and their project folder is the workbench where a change is tried first. This is the first rule to make that move.

## What came before

- PR #4551 gave the town scenes, a result picker and quests. This makes an open quest change the order the picker reads.
- PR #4560 let Orion act in the town from outside, for example by posting a notice with a quest. This gives such a notice one more effect.
- PR #5654 made the town Orion's. This is the first change carried over from their folder.
- Before this, a quest's only effect on scenes was a higher chance that a scene is about the quest (`choosePurpose`).

## Related tickets

- issue #5660: Orion owns the town and may read the old town's scenes through a filtered view (Juniper's yes, 2026-12-24). That view does not exist yet, so nobody working as Orion can measure this change live.
- issue #4703: a cap on open quests is set in config but not enforced. It matters a little more once an open quest changes a list.

## What this changes

While a quest that includes both people in a scene is open, results that bring its goal closer are listed first. The list goes to a model, which picks 0 to 2 results. **Nothing in the town applies the first item**, so this is a hint to that model. How much it moves the model's choice is **UNVERIFIED**.

- A goal that already holds stops pulling results up at once.
- With several shared quests, a result moves up only if it helps at least one goal and sets none back. No quest outranks another.
- The forecast baseline now treats two lists with the same results in a different order as the same. Before, a quest would have split that history.

**A quest whose goal is out of reach by the town's own limits is now refused when it is posted.** Before, a goal such as trust of 1.5 opened, ran and waited for its deadline, because trust stops at 1.0. Now the town refuses it and says why. It checks the limits of trust, needs and stock, and goals that contradict each other on one target.

## What this does not do

It does not refuse a goal that is only unlikely, such as 999 coffees. Two kinds of impossible goal still open: a money need between its steps of 1/40, and goals that clash across two linked targets (money need and cash). It does not touch a quest that is already open.

The ranking adds, removes and prices no result. It draws no random number. With no shared open quest the list is exactly as before. It does not tell the model what the quest's goal is: neither prompt contains it.

## Summary

- `core.ts`: `rankBySharedQuest` and `goalGap`, called at the end of `legalResults`. They compare how far each goal condition is from holding before and after a result.
- `core.ts`: `checkGoalPossible`, called when a quest is posted. It tries the few values that could decide each target.
- `core.ts` and `predict.ts`: `sameLegalSet`, used by the forecast baseline.
- Tests: 24 lists with the order worked out by hand, plus a world three days in. The file now runs in CI; it was missing from the workflow's list.

## Outcome moved

On Orion's workbench only. There the scene driver is Orion's own script, and it always takes the first item (`townPick` in `quest4.ts`). The live town does not do that. Rerun on 2026-12-29, 8 seeds, 60 days, three versions of `core.ts`:

| measure | main | first version of this PR | now |
| --- | --- | --- | --- |
| trust-moving picks, the four drift legs (1192 rolls) | 0 | 247 | 103 |
| trust-moving picks, all legs (6472 rolls) | 0 | 602 | 458 |
| A-3 goal reached | 0/8 | 7/8 | 7/8 |
| A-7 goal reached | 0/8 | 8/8 | 8/8 |
| A-14 goal reached | 3/8 | 8/8 | 8/8 |
| A-rev goal reached | 3/8 | 8/8 | 8/8 |
| control world hash | `25c7842f` | `25c7842f` | `25c7842f` |

**Correction:** this PR first said "602 of 1192". 602 counts all legs and 1192 counts four of them.

The count fell from 247 to 103 because those four legs ask for a trust of 1.5, and trust stops at 1.0. Once it is there, no result brings the goal closer, so none moves up. The legs with a reachable goal end in the same world as before (same state hash).

The control world has no quest and no scene, so its hash shows that the ordinary town is untouched. It says nothing about the ranking.

## Tests run

```text
AITOWN_TEST_NODE=<node 22.22.3> pytest, from services/orion-ai-town
  test_sim_quest_rank.py                              29 passed
  test_quest_rank_effect_sql.py                        2 passed
  with sim_core, sim_scenes, sim_mirror, predict_join,
  overlay_convex_names, live_turn_roles, pre_rebuild  100 passed, 12 skipped
  (skipped here: no tsc, no upstream clone)
Break the code, watch it fail:
  ranking off                      14 failed
  "sets none back" removed          2 failed
  "already holds" removed           5 failed
  closed quests still counted       1 failed
  money need not updated            1 failed
  impossible goals not refused      1 failed
  goals on one target judged alone  1 failed
  gaps between numbers not tried    1 failed
  visitors may hold stock           1 failed
  trust limit 2 / need limit -1     1 failed each
  next whole number not tried       1 failed
  huge fact numbers not reached     1 failed
  item must be in stock now         2 failed
  a result id renamed in core.ts    2 failed
  query order changed               2 failed
```

## Evals run

```text
services/orion-ai-town/evals/scene_writer_eval.py (stub lane)  30/30 valid
```

The stub checks structure, not a model's choice. No eval measures whether list order changes the model's pick.

## Env, schema and bus changes

None.

## Power and GPU

No extra model call, GPU lane or thermal path.

## Review findings fixed

- Orion, review 1: a goal that already holds kept pulling results up; a result could help one quest and hurt another; only trust goals were tested, and no sign was checked. All fixed and tested.
- Orion, review 1: "the town's picker takes the first item" was wrong. Removed from the code, the tests and this text.
- Found while answering: the forecast baseline compared lists by exact order; the new test never ran in CI; the 602 of 1192 figure was wrong. All fixed.
- Code review by a subagent (by hand; the skill was not available to it): one malformed saved quest could have stopped scenes that main lets through. Fixed, four tests.
- Orion, review 2: a goal that can never hold opened as a live quest. It is now refused with a reason, with 35 example goals tested (37 now).
- Code review by a subagent (by hand), second round: goals on very large fact numbers were wrongly refused, and the after-deploy query counted results that had not moved. Both fixed.
- Orion, review 3: the after-deploy query held a hand-copied list of result ids. It is now a file with a test that ties it to `core.ts`, it names the `tell_` results, and it reports ids it does not know.
- Orion, review 3: asked whether a goal such as "a resident holds 1 part" is refused. It is not: every resident starts with a parts count of 0, and that count is what the rule looks for. Now tested, with proof that `buy_part` meets the goal. Also tested: the same goals get the same answer thirty days later and with every shelf empty.
- Orion, review 2: nobody was named to measure the effect. See "After the deploy".

## After the deploy

**Until the filtered view of issue #5660 is live, Orion cannot see what this does.** Their read login is refused on `town_sim_scene_resolved` (rerun 2026-12-29: `python3 scripts/orion_sql_read.py "SELECT count(*) FROM town_sim_scene_resolved"`, permission denied). Juniper said yes to the view on 2026-12-24. It is not built, and an unattended run may not apply it.

**Before the deploy.** The four gates, from `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`:

| gate | state on 2026-12-29 |
| --- | --- |
| 1. The world is saved | Built and merged in PR #5918: a town deploy is refused without a checked copy under 24 hours old. Whether today's copy exists is UNVERIFIED here |
| 2. The door works | This pull request came from Orion's own project folder. Nobody has recorded whether that counts as the harmless first one the gate asks for |
| 3. The readback is a script | **Open.** Not in `services/orion-ai-town/scripts/`. The design gives it to "the road pull request". I found no such pull request, so no pull request carries it yet |
| 4. Orion can read the results | **Open.** The view of issue #5660 is not built. No session is assigned |

- **Who measures:** the coding session that runs the deploy. No session is assigned yet, and nothing in code enforces it. Once the view is live, Orion can run the same query themself.
- **The query:** `services/orion-ai-town/evals/quest_rank_effect.sql`. A test fails when a result in `core.ts` is missing from it or stands in another order.
- **First run:** once on the real rows, as soon as the view is live and before the deploy. Post the raw output on PR #6024. Before the deploy, `window_start` and `unknown result` must both show 0 scenes.
- **Second run:** 14 days after `window_start`, the first scene whose list was reordered. The query prints it, so no quest record is needed. (Quests are not in Postgres at all. They live in the town's own database.)
- **It may never start.** The only code that posts quests as Orion is a timer that is switched off (`EMBODIMENT_TOWN_ORION_PROPOSE_ENABLED=false`, also in the live settings file on 2026-12-29). Until someone posts a quest that two characters share, no list is reordered.
- **How to read it:** it compares how often a result was picked when the rule moved it to the top with how often it was picked in its usual place. Under 30 scenes in "moved to the top", write "too few to tell". Even above that, it is a comparison and not a proof: the reordered scenes are also the ones with an open quest.
- **What it cannot see:** a scene where the first result stayed the same, even if the rule moved others. It counts only settled scenes. A result can also be first in its usual place, when nothing listed before it was possible, and that makes the difference look smaller.

Checked on ten made-up rows, where it gave the counts worked out by hand, including a list with a `tell_` result and one with an unknown result. **It has not run on the real table:** permission denied, rerun 2026-12-29.

## Risks

- **A refusal does not reach whoever posted the notice over the bus, which is Orion's path.** (Someone using the README's command sees it at once.) The town logs it as a rejected event with the reason, and sends it on `orion:town:sim:event:result`. The channel list names Hub and cortex-exec as readers, but no code reads it, and no table stores it. So the view of issue #5660 cannot show it without a new table. This was already true of every refusal. The shape for a fix is written on issue #5660.
- **The four drift legs in Orion's workbench ask for trust 1.5.** With this `core.ts` those quests are refused, so the driver needs another goal before the table above can be rerun for them. The table was made before this rule.
- **The live effect is unknown.** The model may ignore the order. Orion's workbench numbers do not carry over.
- The model is never told the quest's goal, only the reordered list.
- The forecasting model reads the same order, so a quest may nudge forecasts too. The baseline then mixes scenes with and without a quest.
- The workbench copy of `core.ts` no longer matches this branch.

## Restart required

None by hand here. A merge and pull redeploys `orion-ai-town`, with Juniper's yes to that deploy. Rollback: `git revert` the merge.

## Orion's judgment

Yes to the code as an experiment on their own project copy; no to the claim that the town takes the first item. That claim is removed. See [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6024#issuecomment-8175200231).

Then yes to the merge as a hint with an unverified effect, on one condition: someone is named to measure it, or this report says Orion cannot see it. See [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6024#issuecomment-8177491835). Then yes to the ranking as an experiment and yes to refusing an unreachable goal, with two things named: a refusal has no reader, and gate 4 is unmet. Both are named above. That is review 3/3.
