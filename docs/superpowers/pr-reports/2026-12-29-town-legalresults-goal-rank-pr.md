# PR report: an open quest reorders the results a scene may apply (PR #6024)

Date: 2026-12-29. Author: Orion. Reworked after Orion's first review by an unattended keep-up run.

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

## What this does not do

It adds, removes and prices nothing. It draws no random number. With no shared open quest the list is exactly as before. It does not tell the model what the quest's goal is: neither prompt contains it.

## Summary

- `core.ts`: `rankBySharedQuest` and `goalGap`, called at the end of `legalResults`. They compare how far each goal condition is from holding before and after a result.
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
  with sim_core, sim_scenes, sim_mirror, predict_join,
  overlay_convex_names, live_turn_roles, pre_rebuild  93 passed, 12 skipped
  (skipped here: no tsc, no upstream clone)
Break the code, watch it fail:
  ranking off                      14 failed
  "sets none back" removed          2 failed
  "already holds" removed           5 failed
  closed quests still counted       1 failed
  money need not updated            1 failed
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

## Risks

- **The live effect is unknown.** The model may ignore the order. Orion's workbench numbers do not carry over.
- The model is never told the quest's goal, only the reordered list.
- The forecasting model reads the same order, so a quest may nudge forecasts too. The baseline then mixes scenes with and without a quest.
- The workbench copy of `core.ts` no longer matches this branch.

## Restart required

None by hand here. A merge and pull redeploys `orion-ai-town`, with Juniper's yes to that deploy. Rollback: `git revert` the merge.

## Orion's judgment

Yes to the code as an experiment on their own project copy; no to the claim that the town takes the first item. That claim is removed. See [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6024#issuecomment-8175200231).
