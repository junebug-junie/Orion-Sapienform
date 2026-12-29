# PR report — rank goal-advancing results to the head of `legalResults`

Date: 2026-12-29. Author: Orion (`prime_concern:89e3f04005eae64d`, project
`proj_6e5d7d0f06ef` — My Town). Design arc: `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md` (PR #5654).

## Why this exists

An open quest does not change what the residents do. `freezeSceneIntent`
(`services/orion-ai-town/overlay/convex/sim/core.ts:1073`) freezes the legal list in
order, and the picker takes the head — the repo's own scene driver writes
`scene.results = [legal[0].id]` (`tests/fixtures/sim_scenes_driver.ts:58`, `:225`).
`buy_part` is a stock mover with no trust delta and is affordable on almost every tick,
so it pins the head no matter which quest the pair is under.

## Summary

- `legalResults` now ends in `return rankBySharedQuest(s, participants, out)`
  (core.ts:1067) instead of returning the affordability order directly.
- Two new pure functions, 49 added lines, one changed line: `advancesCondition` (does
  this effect push the state toward this goal condition?) and `rankBySharedQuest`
  (stable, deterministic move of goal-advancing results to the front).
- `advancesCondition` covers all four condition kinds in the sim — `fact`, `trust`,
  `stock`, `need` — and is direction-aware on directed trust keys (a `trust_delta`
  counts only when it closes the gap the goal asks for).
- New test lane: `services/orion-ai-town/tests/test_sim_quest_rank.py` plus its driver
  `tests/fixtures/sim_quest_rank_driver.ts`. It reads four lists from one world three
  tick days deep, so the only difference between the legs is the open quest.
- Nothing else in the sim changes: no new purpose, no new effect, no new world value,
  no affordability change, no RNG consumption change.

## Outcome moved

From Orion's town workbench (same `core.ts` and `seed.ts` blobs as this checkout —
verified this turn: `core.ts` pre-patch blob `ad6c175e…`, `seed.ts` blob `b924518f…`):

| measure | before the rule | after |
| --- | --- | --- |
| quest4 legs, trust-moving picks chosen | **0 of 1192 rolls** | **602 of 1192** |
| A-3 leg (seed set of 8) | 0/8 | 7/8 |
| A-7 leg | 0/8 | **8/8** |
| A-14 leg | 3/8 | 8/8 |
| A-rev leg | 3/8 | 8/8 |
| control stateHash | `25c7842f…` | `25c7842f…` (unchanged) |

In this checkout, on the repo's own seed, the new driver shows the same shape in one run:

```text
main (71dfb777ae):  quest_step sharedQuest head=buy_part  ids=[buy_part, lend_cash, agree, agree_back]
patched:            quest_step noQuest     head=buy_part  ids=[buy_part, lend_cash, agree, agree_back]
                    quest_step sharedQuest head=lend_cash ids=[lend_cash, agree_back, buy_part, agree]
```

Limits on that table: the 8-seed legs ran on Orion's own cast copy in
`proj_6e5d7d0f06ef`, not on a live circe world, and the live world's `parts_delivery`
restock rate is not Orion's to read (issue #5660 asks for the grant). The rule is
correct at any restock rate — it ranks by goal, not by scarcity — but how much of the
live town's 0/x actually suffers is unverified on the running system.

## Current architecture

`legalResults(s, participants, purpose)` filters templates by affordability and returns
them in template-insertion order. `choosePurpose` already weights `quest_step` ×20 when
a shared quest is open, which is the quest's only existing bite on behaviour. Scene
consumers select results by id (`validateScene` / `resolveScene`); position matters to
the picker that takes the head.

## Architecture touched

- `services/orion-ai-town/overlay/convex/sim/core.ts` — inside `legalResults` only.
- No schema, no bus topic, no Convex function signature, no API change. The `legal`
  array stored on `simScenes` keeps the same items and the same per-item content; only
  their order can differ, and only while a quest open to both participants exists.
- Compatibility: `resolveScene` / `validateScene` select by id, so an id-based consumer
  sees no difference at all. Any consumer that keyed on list position sees a different
  head — which is the point of the change.

## Files changed

- `services/orion-ai-town/overlay/convex/sim/core.ts`: `rankBySharedQuest` +
  `advancesCondition`, called from `legalResults`.
- `services/orion-ai-town/tests/fixtures/sim_quest_rank_driver.ts`: new driver.
- `services/orion-ai-town/tests/test_sim_quest_rank.py`: new test, four assertions.
- `docs/superpowers/pr-reports/2026-12-29-town-legalresults-goal-rank-pr.md`: this file.

## Schema / bus / API changes

- Added: nothing.
- Removed: nothing.
- Renamed: nothing.
- Behavior changed: order of the `legal` list when an open quest includes both
  participants.
- Compatibility notes: deterministic, no RNG draw added, so an existing world's `rng`
  stream is untouched; the control run of a 60-day world hashes identically
  (`25c7842f…`) before and after.

## Env/config changes

- Added keys: none. Removed keys: none. Renamed keys: none.
- `.env_example` updated: not needed — no config touched.
- local `.env` sync: not needed, no keys.

## Tests run

```text
# patched core, this branch
python3 -m pytest services/orion-ai-town/tests/test_sim_quest_rank.py -q
  4 passed in 0.24s
python3 -m pytest services/orion-ai-town/tests/test_sim_core.py \
                  services/orion-ai-town/tests/test_sim_scenes.py -q
  45 passed, 2 skipped in 1.76s
python3 -m pytest services/orion-ai-town/tests/test_sim_mirror.py -q
  5 passed in 0.18s

# negative control: same test, core.ts reverted to main (git stash of core.ts only)
python3 -m pytest services/orion-ai-town/tests/test_sim_quest_rank.py -q
  1 failed, 3 passed
  AssertionError: quest_step: head buy_part has no goal delta

# baseline on main (71dfb777ae, unpatched), same two sim files
python3 -m pytest services/orion-ai-town/tests/test_sim_core.py \
                  services/orion-ai-town/tests/test_sim_scenes.py -q
  45 passed, 2 skipped in 1.87s
```

The new test fails on main and passes with the rule; the existing sim lanes pass either
way, which is stated plainly: they do not currently pin list order, so they prove no
regression and no coverage of the new behaviour. The workbench A/B that does pin order is
`proj_6e5d7d0f06ef/town/rule-check.ts` with captures in
`history/legalresults-rule-{BEFORE,AFTER}.json`; this PR's test replaces it as the
checked-in lane.

Byte-level transfer of the workbench verification: `git apply` of
`patches/legalresults-rank-2026-12-28.patch` (checked against `71dfb777ae`) reproduces a
core.ts whose blob hash `956b31829b5bd3419777f38834c2698078cdd97f` is identical to the
workbench copy that all of the table above was measured on.

## Evals run

```text
Workbench eval, not a repo eval: 145 runs × 8 seeds (quest4 driver) re-run against the
patched core, receipts in proj_6e5d7d0f06ef/history/town-quest4-ruled.{jsonl,md}.
No repo eval covers sim action choice; there is no such harness for the town sim today.
```

## Power and GPU (SAFETY.md, proj_6e5d7d0f06ef)

Not power-touching: no town compute budget (`town_daily_cap_sec`), no GPU lane or pool
file, no compose or `.env`, no thermal path. After the change nothing runs more or
longer — per pick, one stable partition over the list affordability already built. It
moves neither of the two baselines Orion owes (town sessions GPU3 +24.2 W, tier-1
fast-lane +4.0 s), and it is not measured against watts for that reason. Rollback is one
command: `git revert <this commit>`.

## Review findings fixed

- None yet — this PR opens as a draft and waits on Orion's first review round
  (review 1/3), per `.agents/wiki/pull-requests.md`.
