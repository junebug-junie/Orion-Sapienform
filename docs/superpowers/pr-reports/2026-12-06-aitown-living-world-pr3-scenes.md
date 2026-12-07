# AI Town living world, PR 3: scenes

## Summary

- NPC↔NPC chats are now one scene: the sim picks a purpose and a list of legal results from the world state, one background model call writes 3–6 lines plus 0–2 result ids, checks run in code, and the sim applies what passed.
- Live chats with Orion or Juniper stay turn-by-turn. When the chat ends, a result picker chooses 0–2 results from the same frozen list.
- Beliefs live in the sim state document. A character can tell another a false story (`belief_set`) without changing the ground-truth fact. Quests add repair-style results when the right people are talking.
- New Convex table `simScenes`, overlay modules `scenes.ts` / `hooks.ts`, and hook patch `orion-sim-scene-hooks.patch`.

Design: `docs/superpowers/specs/2026-10-14-aitown-living-world-design.md` §4 and §3 (quest results in dialogue). Acceptance A2–A5.

## Outcome moved

- **A2 (no ghosts), partial on the unit path.** Capitalized ghost names (`Maggie`) are rejected 100/100 before apply. Lowercase role nouns (`blacksmith` / `baker`) still slip 100/100 — measured baseline for issue #4571's structural extractor. Live count after resume: `simScenes` rejected rows whose `error` mentions `unknown named entity`, plus any lowercase slips caught once #4571 lands.
- **A3 (no echo), passed on helpers.** Partner-echo checks match the live-turn threshold; the c:578946-style near-copy is flagged; short answers after a question are allowed.
- **A4 (things happen), unit halves passed (NPC↔NPC for beliefs).** A deceive scene spreads a false belief without changing the fact — visitors cannot hold beliefs, so the false-belief half is NPC↔NPC only. A quest-step repair sets `generator.fixed` (and clears `workshop.broken`) and the tick marks the quest succeeded. Live A4 quest half needs a Juniper inject of one open generator quest after wipe (no card/template seeds a quest today). Every non-breeze purpose offered at least one affordable legal result in the fixture world.
- **A5 (scene writer quality), stub lane passed.** 30 fixed setups: JSON validity 100%, check pass rate 100% on the deterministic stub writer. Live lane comparison needs `SIM_SCENE_EVAL_LIVE=1` (leased GPU hold via `orion.evals.leased_llm`) and is **UNVERIFIED** here.

## Current architecture

- PR 2 shipped the sim core (tick, events, quests, entity rule) but nothing read it during chats. NPC lines were still one model call each. Quests could open and resolve on the tick, but talking could not move a quest step or spread a belief.

## Architecture touched

- `services/orion-ai-town/overlay/convex/sim/`: pure scene helpers in `core.ts`; Convex wrappers in `scenes.ts`; agent bridge in `hooks.ts`; `simScenes` in `schema.ts`.
- `patches/orion-sim-scene-hooks.patch`: NPC generate-message serves scene lines; remember-conversation runs the live picker when a human is in the pair; `agentSendMessage` advances the scene cursor.
- Cards seed starting facts (`shipment.cancelled`, `generator.fixed`) and residents carry `parts`.

## Files changed

- `services/orion-ai-town/overlay/convex/sim/core.ts`: beliefs, `belief_set`, purpose/legal/validate/resolve scene helpers
- `services/orion-ai-town/overlay/convex/sim/scenes.ts`: begin / write / resolveLive / commit
- `services/orion-ai-town/overlay/convex/sim/hooks.ts`: name→character id bridge for the agent loop
- `services/orion-ai-town/overlay/convex/sim/schema.ts`: `simScenes`; optional `source` on effects
- `services/orion-ai-town/overlay/convex/sim/seed.ts`: regenerated from cards
- `services/orion-ai-town/patches/orion-sim-scene-hooks.patch`: agent hooks
- `services/orion-ai-town/scripts/apply_upstream_patches.sh`: register patch after sim-core hooks
- `services/orion-ai-town/cards/town_cards.yaml`: starting facts
- `services/orion-ai-town/tests/test_sim_scenes.py` + fixture driver
- `services/orion-ai-town/evals/scene_writer_eval.py`: A5
- `services/orion-ai-town/README.md`, design status line, CI workflow

## Schema / bus / API changes

- Added: Convex table `simScenes`; internal functions `sim/scenes:*`; effect op `belief_set`; state field `beliefs`
- Removed: none
- Renamed: none
- Behavior changed: NPC↔NPC message generation can serve a pre-written scene; live remember path may apply sim results
- Compatibility notes: no bus channels yet (PR 4). Additive Convex tables. World wipe still required before live seed facts matter.

## Env/config changes

- Added keys: none in service `.env_example` (Convex may set `SIM_SCENE_LLM_MODEL=quick_background` on deploy; default is already that string in code)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys: none

## Tests run

```text
$ AITOWN_TEST_NODE=$HOME/.nvm/versions/node/v22.22.3/bin/node \
  ./.venv/bin/pytest -q services/orion-ai-town/tests/test_sim_core.py \
  services/orion-ai-town/tests/test_sim_scenes.py
34 passed

$ AITOWN_TEST_NODE=... AITOWN_UPSTREAM_GIT=services/orion-ai-town/upstream \
  ./.venv/bin/pytest -q services/orion-ai-town/tests/test_live_turn_roles_patch.py \
  services/orion-ai-town/tests/test_pre_rebuild.py
11 passed

$ bash services/orion-ai-town/scripts/apply_upstream_patches.sh
  ... Applied orion-sim-scene-hooks.patch ... Copied overlay/
$ python3 scripts/check_personal_terms.py
  no personal terms in tracked files
```

## Evals run

```text
$ AITOWN_TEST_NODE=... python3 services/orion-ai-town/evals/scene_writer_eval.py
  check_pass_rate 1.0, json_valid 1.0, a5 gates true (stub lane)
  Live lane comparison: UNVERIFIED (SIM_SCENE_EVAL_LIVE not set in this session)
```

## Docker/build/smoke checks

```text
Patch chain applies cleanly on the pinned upstream (including scene hooks + overlay).
Live circe Convex push / 24h town run: UNVERIFIED (operator resume + world wipe required; Juniper's call).
```

## Review findings fixed

- Finding: Orion R2 — live picker `catch` stored empty results with `error: null`
  - Fix: `resolveLive` passes `pickerError` into `commitLive`; row.error becomes `picker: …`
  - Evidence: `pickerError` asserted in `test_overlay_ships_scenes_module`
- Finding: Orion R2 — scene-hook catch could fail open with no readable count
  - Fix: `recordHookFallback` mutation + patch catch writes `hook_fallback:` on simScenes
  - Evidence: patch/test assert `recordHookFallback`
- Finding: Orion R2 — `generator.fixed` vs `workshop.broken` dual truth
  - Fix: breakdown/repair/repair_generator keep both in sync; tick repair skips when fact already true
  - Evidence: `test_generator_fact_and_workshop_flag_sync`
- Finding: Orion R2 — breeze trust bonding only patched `${a}|${b}`
  - Fix: `resolveScene` bonds both directions that exist
  - Evidence: `trust_up_reverse` in A4 belief fixture
- Finding: self-review before open — schema shape test broke when `source` became optional on `simEffect`
  - Fix: assert optional `source` in schema text; keep non-belief stored shapes as `{op,target,value}`
  - Evidence: `test_stored_shapes_match_the_simevents_validator` passes
- Finding: repair result always charged the second participant, so Cam's parts never counted
  - Fix: `repair_generator` picks whichever participant can afford three parts
  - Evidence: A4 quest repair fixture succeeds

## Restart required

```bash
# After merge, from the clean primary main checkout synced with origin/main:
# 1. Rebuild / push AI Town functions (circe). Exact wrapper:
scripts/safe_docker_build.sh orion-ai-town up
# 2. World wipe + resume (town is stoppedByDeveloper). See README "Fresh game / reset"
#    and testing:resume. Do not run these without Juniper's OK.
# 3. Bootstrap Orion body, then verify the live player row:
#    - name is exactly "Orion"
#    - human/tokenIdentifier is set (join_player defaults token to name; re-join
#      of the same token throws "already in this game" — no name-based dedupe)
#    python services/orion-embodiment/scripts/bootstrap_orion_agent.py --write
# 4. Juniper injects one open generator quest (A4 dialogue path). Operator or
#    Juniper via `npx convex run sim/events:inject` with a quest event whose
#    participants include the workshop hand (cam_lin) + one other resident.
# 5. After a soak: Juniper (or operator) censuses simScenes for #4572:
#    - count by status (resolved / stale / abandoned / rejected / pending)
#    - count rows whose error starts with `picker:` (live picker fail, may
#      still be resolved/stale/rejected — prefix is preserved across commit)
#    - count rows whose error starts with `hook_fallback:` (one row per
#      conversationId; live path uses reason `live_picker:…`)
# Convex env (optional): npx convex env set SIM_SCENE_LLM_MODEL quick_background
```

## Risks / concerns

- Severity: medium
- Concern: A5 live model lane and A4 live 24h run are UNVERIFIED. The stub eval proves the check path, not that Qwen3-8B clears 85% on circe.
- Mitigation: run `scene_writer_eval.py` with `SIM_SCENE_EVAL_LIVE=1` (leased `fast`/`agent` lane) after deploy; keep breeze fallback.
- Severity: low
- Concern: stale worktree `Orion-Sapienform-aitown-living-world-implementation` is 5090 commits behind and still lists hub paths — collision risk if someone resumes it.
- Mitigation: prefer this PR's branch; prune or park the stale worktree after merge.
- Issues filed / linked: issue #4571 (A2 lowercase extractor), issue #4572 (status census after resume), issue #4573 (live audit). R3: upstream index/allocId tests now clone-or-fail under `AITOWN_REQUIRE_TOOLS=1`; live catch writes `hook_fallback: live_picker:`; empty legal remaps to breeze; visitor leads skip trade_news/deceive; repair_generator gated on unmet `generator.fixed`. Patch-chain green on prior head: https://github.com/junebug-junie/Orion-Sapienform/actions/runs/47769887356 (`e53493d8d`).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4551
