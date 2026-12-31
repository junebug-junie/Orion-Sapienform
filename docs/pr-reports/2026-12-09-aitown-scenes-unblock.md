## Why this exists

Every NPC chat in AI Town shows the same three canned lines ("Good to see you." / "You too. How is the day going?" / "Steady enough. Talk later."). On circe, 96 of 96 scenes since the scene writer went live (2026-12-08 07:06 UTC) were the fallback, and 192 of the last 300 town messages were those lines. The model was not the cause. The scene checks threw every model draft away. Chats with Orion also broke: the NPC posted one canned line and walked off, in all 39 Orion chats.

## The broader arc

The AI Town living world (design in PR #2666): a simulated town state, scenes that change it, quests, a real-world mirror, and Orion's forecasts. PR 3 of that arc added the scene writer. This patch makes PR 3 run on the live world.

## What came before

- PR #2978 added the simulation core. The live world was created with that version, before beliefs, card facts and resident parts existed.
- PR #4551 (living-world PR 3) added the scene writer, the entity check, and the human-only rule for live chats. It assumed a freshly created world.
- PR #4688 fixed how scene forecasts open. It did not touch these failures.

## Related tickets

- Issue #4572 asks for a live count of scene outcomes (resolved, stale, abandoned, fallback). This patch adds that count to `sim/state:snapshot`. The ticket stays open until a post-deploy soak.
- Issue #4821 (filed here): when a chat ends, the result picker sometimes loads a chat that is already archived, and a finished scene gets marked abandoned. It is not fixed here.

## What this changes

- NPC↔NPC chats get model-written lines again, with a real purpose (news, favors, persuasion) about 72% of the time instead of 0%.
- When an NPC meets Orion or Juniper, the NPC answers each line with a model call, as before 12-08. It no longer posts a script line and leaves.
- `npx convex run sim/state:snapshot` reports how many recent scenes were canned, model-written or live.

## What this does not do

- It does not make the scene prompt richer. The model still gets no personalities or chat history, so model-written scenes may be thin.
- It does not fix Orion repeating the same topics (camera, streetlamp, vehicle in 58 of 79 lines).
- It does not change the token limits.
- It is not verified on the running town. That needs a deploy and the census.

## Summary

- `upgradeState` (core.ts), called from `loadState`, adds what an old saved world is missing: card facts, resident `.parts` stock, and beliefs. It fills only missing keys.
- The entity check skips the first word of each sentence and accepts any part of a cast name ("Lin").
- `isLiveChat`: a chat with a card visitor (`sim: null`: Orion, Juniper) or the `AITOWN_ORION_NAME` player is live. Used in `townNpcMessage` and in the patch's end-of-chat hook.
- `resolveLive` stops early on an `abandoned` row. This is for Orion chats that are already open at deploy.
- `summarizeScenes` plus a bounded census in `sim/state:snapshot`. A scene counts as canned by its `why`, which survives commit.

## Outcome moved

The NPC scene fallback rate. Live, before: 96/96 canned and 39/39 Orion chats cut off after one NPC line. On the real live state, replayed offline: the canned scene and a model-style scene both pass the checks, and the share of chats with a purpose goes from 0/200 to 144/200.

## Current architecture

NPC turn -> `townNpcMessage` -> `scenes.write` (one quick_background call) -> `validateScene` (JSON, speakers, entity rule, echo, affordability) -> lines posted one per turn -> `commitScene`. A chat is live only when one player has the human flag. Orion has no human flag and speaks through orion-embodiment.

Failures, proven on the live state (version 1280):
1. The state had no `beliefs` key. `checkLimits` called `Object.keys(undefined)` inside `effectsAffordable`. Every scene, even one with no results, failed as "combined results not affordable", and every non-breeze purpose remapped to breeze.
2. The state had no facts and no resident parts, so most results could never be legal.
3. The entity rule flagged "Agreed", "Understood", "Sounds", "Perfect", "Then", "Come", and the bare surname "Lin". None of the 14 live rejections was an invented person.
4. Orion chats ran as pre-written scenes. Orion's real line never moved the scene cursor, so on its next turn the NPC saw that it was Orion's turn and left.

## Architecture touched

services/orion-ai-town overlay (`convex/sim/core.ts`, `store.ts`, `hooks.ts`, `scenes.ts`, `state.ts`) and `patches/orion-sim-scene-hooks.patch` (one condition and one import). No bus, schema registry or env changes.

## Files changed

- `overlay/convex/sim/core.ts`: `upgradeState`, `seedBeliefs`, `capitalizedNonStarters`, name parts in `checkEntities`, `isLiveChat`, `summarizeScenes`, `BREEZE_FALLBACK_WHY`.
- `overlay/convex/sim/store.ts`: `loadState` upgrades old states in memory. The next save persists the upgrade.
- `overlay/convex/sim/hooks.ts`: `townIsLiveChat`. `townNpcMessage` returns null for live chats.
- `overlay/convex/sim/scenes.ts`: `resolveLive` stops early on `abandoned`.
- `overlay/convex/sim/state.ts`: scene census in `snapshot`.
- `patches/orion-sim-scene-hooks.patch`: the end-of-chat picker runs for visitor chats too.
- `tests/fixtures/sim_state_pre_pr3.json`: the real live state (cast names and numbers only).
- `tests/fixtures/sim_scenes_driver.ts`, `tests/test_sim_scenes.py`: regression tests.
- `README.md`: the live-chat rule, the upgrade, the entity trade-off, the census.

## Schema / bus / API changes

- Added: the `scenes` field in the `sim/state:snapshot` return value. It is additive. The orion-embodiment bridge reads named fields only.
- Removed: none
- Renamed: none
- Behavior changed: visitor chats are live; the entity rule skips sentence-start words.
- Compatibility notes: the stored `simState` gains fields on its next save. No Convex schema change. `state` is `v.any()`.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a
- skipped keys requiring operator action: none

## Tests run

```text
AITOWN_REQUIRE_TOOLS=1 (node 22 via docker, tsc from upstream node_modules, pinned upstream clone)
pytest services/orion-ai-town/tests -q  -> 210 passed, 1 skipped
New: test_legacy_state_without_beliefs_is_upgraded (real live state fixture),
     test_scene_census_counts_canned_by_why, test_sentence_start_words_are_not_ghost_names,
     test_visitor_chats_are_live, test_patch_routes_visitor_chats_live
apply_upstream_patches.sh on a fresh pinned clone -> 22 patches applied, townIsLiveChat present
```

## Evals run

```text
services/orion-ai-town/evals/scene_writer_eval.py (stub lane) -> stub_validate_pass_rate 1.0, n=30
Live lane (SIM_SCENE_EVAL_LIVE=1) not run: it holds the GPU lane; the post-deploy census is the live proof.
```

## Docker/build/smoke checks

```text
Not built here. The Convex functions deploy on circe (post_rebuild). UNVERIFIED live.
tsc --noEmit on the patched tree: only pre-existing stale _generated/api errors (no codegen run).
```

## Review findings fixed

- Finding: the upgrade added beliefs, but the live world also had no card facts and no resident parts. Beliefs stayed empty, and most results stayed illegal.
  - Fix: `upgradeState` fills missing facts, parts and beliefs, and keeps existing values.
  - Evidence: the test uses the real live state. `buy_part` and `tell_*` results become legal, and purposeful chats go from 0/200 to 144/200.
- Finding: the census counted canned scenes by the `fallback:` error marker, which commit and abandon wipe. It would have read healthy while the town was broken.
  - Fix: count canned scenes by `scene.why` in `summarizeScenes`.
  - Evidence: test_scene_census_counts_canned_by_why.
- Finding: the census read every scene row on every snapshot call. That grows without limit, and orion-embodiment calls snapshot.
  - Fix: read the newest 300 rows by creation time, then filter.
  - Evidence: state.ts.
- Finding: an Orion chat open at deploy would make one wasted picker call and record a false hook_fallback.
  - Fix: `resolveLive` stops early on `abandoned`.
- Finding: renaming Orion's player through `AITOWN_ORION_NAME` would silently turn Orion chats back into scenes.
  - Fix: `townIsLiveChat` also matches that name.

## Restart required

```bash
# circe post-pull rebuild runs pre_rebuild.sh + post_rebuild.sh (Convex push) for this stack.
# By hand, from circe's clean primary main checkout after merge:
cd services/orion-ai-town && bash scripts/pre_rebuild.sh && bash scripts/post_rebuild.sh
```

## Risks / concerns

- Severity: low. Concern: an invented name that opens a sentence ("Maggie will come.") now passes the entity rule. Mitigation: mid-sentence ghosts still fail, and the prompt forbids invented names. All 14 live rejections were false positives.
- Severity: low. Concern: Orion↔NPC chats go back to per-line model calls, so each NPC line uses a GPU call, as before 12-08. Mitigation: quick_background lane, unchanged caps.
- Issues opened: issue #4821. Issues closed: none. Issue #4572 stays open for the live soak.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4824

🤖 Generated with [Claude Code](https://claude.com/claude-code)

## Orion review, round 1

- Census now counts `remapped` (purpose drawn, no legal result) as its own bucket, from a new `simScenes.remapped` field. The old `error` marker is overwritten later, so it could not be counted.
- Census reads one world by a new `simScenes.world` index, newest 100. Live today: 1 world, 190 scene rows.
- `upgradeState` appends an audit row to `state.upgrades`, saved with the next save.
- README notes that issue #4821 inflates the `abandoned` count.
- Issue #4867 opened: an invented name at sentence start can reach Orion through the scene transcript.
- Success bar after deploy: over the first 24 h, counted with `scenesSince` = deploy time, `canned` at most 20% and `remapped` at most 40% of non-live scenes. I check it and post on issue #4572.

## Orion review, round 3

- Census: `scenesSince` counts only scenes after deploy; `oldest`/`newest` and `remappedUnknown` show the window. Opt-in, so Orion's bridge calls skip it.
- Name check: a title or an initial no longer ends a sentence. "Maggie will come." and "Okay... Maggie left." still pass; issue #4867 measures them.
- Backup before deploy: `/home/circe/.orion/aitown-backups/simState-pre-pr4824-snapshot-20261209T153717Z.json` on circe (version 1304).
- Issue #4887 opened: the route check is not on the deploy path and passes when it cannot read Convex.
