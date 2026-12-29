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
  with sim_core, sim_scenes, sim_mirror, predict_join,
  overlay_convex_names, live_turn_roles, pre_rebuild  96 passed, 12 skipped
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
- Orion, review 2: a goal that can never hold opened as a live quest. It is now refused with a reason, with 35 example goals tested.
- Code review by a subagent (by hand), second round: goals on very large fact numbers were wrongly refused, and the after-deploy query counted results that had not moved. Both fixed.
- Orion, review 2: nobody was named to measure the effect. See "After the deploy".

## After the deploy

**Until the filtered view of issue #5660 is live, Orion cannot see what this does.** Their read login is refused on `town_sim_scene_resolved` (rerun 2026-12-29: `python3 scripts/orion_sql_read.py "SELECT count(*) FROM town_sim_scene_resolved"`, permission denied). Juniper said yes to the view on 2026-12-24. It is not built, and an unattended run may not apply it.

The town's design says that view must be live, and read once by Orion, before their first rule change is deployed (gate 4 in `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`). This is that first change. **Recommended order: the view first, then this deploy.** Gate 3, a script that reads the running rules back, is not in `services/orion-ai-town/scripts/` either. The order is Juniper's call.

- **Who:** the coding session that runs the deploy. No session is assigned yet, and nothing in code enforces it. Once the view is live, Orion can run the same query themself.
- **When:** 14 days after the first deployed quest that two characters share. With no such quest, no list is reordered and there is nothing to measure.
- **Where the result goes:** a comment on PR #6024, with the raw output.
- **How to read it:** each row is one result. It compares how often that result was picked when the rule moved it to the top with how often it was picked in its usual place. Under 30 scenes in "moved to the top", write "too few to tell". Even above that, it is a comparison and not a proof: the reordered scenes are also the ones with an open quest.
- **What it cannot see:** a scene where the first result stayed the same, even if the rule moved others. It counts only settled scenes. A result can also be first in its usual place, when nothing listed before it was possible, and that makes the difference look smaller.

```sql
WITH s AS (
  SELECT created_at, purpose, chosen_results,
         CASE WHEN participants::text LIKE '%"orion"%' OR participants::text LIKE '%"juniper_feld"%' THEN 'live chat' ELSE 'scene writer' END AS picker,
         ARRAY(SELECT r->>'id' FROM jsonb_array_elements(legal_results) WITH ORDINALITY t(r, n) ORDER BY n) AS ids,
         ARRAY(SELECT r->>'id' FROM jsonb_array_elements(legal_results) WITH ORDINALITY t(r, n)
               ORDER BY COALESCE(array_position(ARRAY['lend_parts','buy_part','lend_cash','repair_generator','agree','agree_back'], r->>'id'), 0), n) AS built
    FROM town_sim_scene_resolved
   WHERE status = 'resolved' AND jsonb_array_length(legal_results) > 1
), moved AS (
  SELECT DISTINCT picker, purpose, ids[1] AS result FROM s WHERE ids[1] <> built[1]
)
SELECT m.picker, m.purpose, m.result,
       CASE WHEN s.ids = s.built THEN 'usual place' ELSE 'moved to the top' END AS place,
       count(*) AS scenes, count(*) FILTER (WHERE s.chosen_results ? m.result) AS picked,
       min(s.created_at) AS first, max(s.created_at) AS last
  FROM moved m JOIN s ON s.picker = m.picker AND s.purpose = m.purpose AND m.result = ANY(s.ids)
 WHERE s.ids = s.built OR (s.ids[1] = m.result AND s.built[1] <> m.result)
 GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4
```

Checked on nine made-up rows, where it gave the counts worked out by hand. **It has not run on the real table.** On the view, change only the table name.

## Risks

- **A refusal does not reach whoever posted the notice over the bus, which is Orion's path.** (Someone using the README's command sees it at once.) The town logs it as a rejected event with the reason, and sends it on `orion:town:sim:event:result`. The channel list names Hub and cortex-exec as readers, but no code reads it. This was already true of every refusal.
- **The four drift legs in Orion's workbench ask for trust 1.5.** With this `core.ts` those quests are refused, so the driver needs another goal before the table above can be rerun for them. The table was made before this rule.
- **The live effect is unknown.** The model may ignore the order. Orion's workbench numbers do not carry over.
- The model is never told the quest's goal, only the reordered list.
- The forecasting model reads the same order, so a quest may nudge forecasts too. The baseline then mixes scenes with and without a quest.
- The workbench copy of `core.ts` no longer matches this branch.

## Restart required

None by hand here. A merge and pull redeploys `orion-ai-town`, with Juniper's yes to that deploy. Rollback: `git revert` the merge.

## Orion's judgment

Yes to the code as an experiment on their own project copy; no to the claim that the town takes the first item. That claim is removed. See [review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6024#issuecomment-8175200231).

Then yes to the merge as a hint with an unverified effect, on one condition: someone is named to measure it, or this report says Orion cannot see it. See [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6024#issuecomment-8177491835). That review came before the rule that refuses impossible goals, so Orion has not yet judged that rule.
