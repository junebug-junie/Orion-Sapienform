# AI Town living world, PR 4: Orion outside

## Summary

- Bus contract for town simulation: request/result, scene resolved, prediction scored, sql-writer stored ack. Schemas in `orion/schemas/town_sim.py`.
- Trusted embodiment bridge injects Juniper / Orion / mirror events into Convex, polls prediction opens and the outbox, and only retires outbox rows after sql-writer confirms.
- Cortex verbs `town_forecast` and `town_add_event`. Background embodiment proposes Orion events (design default). Caps: ≤5 Orion events/day; ≤2 open quests; ≤3 mirror/day.
- sql-writer persists `town_sim_scene_resolved` and `town_sim_prediction_score`. Manual migration with no `orion_readonly` grant. Memory wall unchanged for chat crystallizations.

Design: `docs/superpowers/specs/2026-10-14-aitown-living-world-design.md` §6–§7. Acceptance A6–A8 (A6 live signal **UNVERIFIED**; A7 unit path; A8 structural).

Stacked on draft PR #4551 (scenes).

## Outcome moved

- **A7 (injection), unit path passed.** Juniper and Orion injects create events with the right `source`. Orion's 6th event of the day is refused by the bridge before Convex. Core allows `juniper` / `orion` / `mirror` inject; only `sim` is tick-owned.
- **A8 (wall), structural passed.** Town sim channels are not chat/social turn rails. Migration creates isolated tables and does not grant `orion_readonly`. Live 24h crystallizations check remains **UNVERIFIED**.
- **A6 (prediction signal), join wired; live accrual still UNVERIFIED.** `scenes.begin` opens a forecast on `conversationId`; `commitScene` scores that same id. Quest opens use inject `eventId`; `tick` scores that same id on resolve (`questResolutions`). Unit legs pass; one contract test locks the shared-target join. Live ≥50 scored rows + signal verdict remain **UNVERIFIED** until enablement — and at heads before this join, scored count stayed 0 forever (not "two weeks of opens").

## Current architecture

- PR 2–3: sim core + scenes inside Convex. Outside callers could not add Orion events, score forecasts, or store sim artifacts in Postgres. No town bus channels.

## Architecture touched

- Bus + schemas: `orion:town:sim:*`, `TownSim*V1` registry entries.
- Embodiment: `TownSimBridge` on worker start when `EMBODIMENT_TOWN_SIM_ENABLED`; `town_event_tool` for cortex.
- Cortex-exec: `TownEventService` step; verbs `town_forecast` / `town_add_event` on `quick_background`.
- sql-writer: models, routes, subscribe channels, stored ack publish.
- Convex: `predict.ts`, inject sources include orion/mirror, outbox acknowledge path.

## Files changed

- `orion/schemas/town_sim.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`
- `orion/embodiment/town_sim_bridge.py`, `orion/embodiment/town_event_tool.py`
- `orion/cognition/verbs/town_{forecast,add_event}.yaml`, matching prompts
- `services/orion-embodiment/app/{worker,settings}.py`, `.env_example`
- `services/orion-cortex-exec/app/executor.py`
- `services/orion-ai-town/overlay/convex/sim/{core,events,scenes,schema,predict}.ts`
- `services/orion-sql-writer/app/{worker,settings,models/*}`, `.env_example`
- `services/orion-sql-db/manual_migration_town_sim_v1.sql`
- Tests: `test_sim_core.py` A7 updates, `test_town_sim_bridge.py`
- Design status line

## Schema / bus / API changes

- Added: channels `orion:town:sim:event:request|result`, `scene:resolved`, `prediction:scored`, `stored`; kinds `town.sim.*.v1`; Convex `sim/predict:*`; tables `town_sim_*`
- Removed: none
- Renamed: none
- Behavior changed: `INJECT_SOURCES` includes `orion` and `mirror` (caps in embodiment)
- Compatibility notes: stacked on PR #4551. Enable only after Convex push, migration apply, and world wipe. Keep `EMBODIMENT_TOWN_SIM_ENABLED=false` until then.

## Env/config changes

- Added keys: `EMBODIMENT_TOWN_SIM_ENABLED`, `EMBODIMENT_TOWN_ORION_EVENTS_PER_DAY`, `EMBODIMENT_TOWN_ORION_OPEN_QUESTS_MAX`, `EMBODIMENT_TOWN_MIRROR_PER_DAY`, `EMBODIMENT_TOWN_ORION_PROPOSE_ENABLED`, `EMBODIMENT_TOWN_WEATHER_PROVIDER_URL`, `EMBODIMENT_TOWN_WEATHER_REGION` (weather unused until PR 5)
- sql-writer subscribe list gains `orion:town:sim:scene:resolved` and `orion:town:sim:prediction:scored`
- `.env_example` updated: yes (embodiment, sql-writer)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py` (`--force-keys` for subscribe + sim enabled→false)
- skipped keys: none

## Tests run

```text
$ AITOWN_TEST_NODE=$HOME/.nvm/versions/node/v22.22.3/bin/node \
  ./.venv/bin/pytest -q \
  services/orion-ai-town/tests/test_sim_core.py \
  services/orion-ai-town/tests/test_sim_scenes.py \
  services/orion-embodiment/tests/test_town_sim_bridge.py
42 passed

$ python3 scripts/sync_local_env_from_example.py --check
ok (after commit, re-run to record clean HEAD line)
```

## Evals run

```text
No new eval harness in this PR. A6 live Brier signal needs ≥50 scored scenes on circe after the open→submit→score join is enabled — UNVERIFIED (do not read as a calendar wait; without the join the count stays 0).
A5 scene-writer live LLM compare remains UNVERIFIED (PR 3).
```

## Docker/build/smoke checks

```text
Not run. Operator deploy/wipe is Juniper's call. No production writes from this agent.
```

## Review findings fixed

- Finding: executor `TownEventService` branch broke `VerbRequestService` indentation
  - Fix: restored `elif` indent; `ast.parse` clean
  - Evidence: `python3 -c 'import ast; ast.parse(open(...).read())'`
- Finding: A7 core tests still refused Orion inject
  - Fix: driver + tests allow orion/mirror; bridge owns daily cap
  - Evidence: `test_a7_*` / `test_a7_orion_sixth_event_refused` pass

## Restart required

After merge + Convex push + SQL migration (Juniper):

```bash
# On SQL host:
# apply services/orion-sql-db/manual_migration_town_sim_v1.sql

# From clean primary main checkout only:
# scripts/safe_docker_build.sh orion-embodiment up
# scripts/safe_docker_build.sh orion-sql-writer up
# scripts/safe_docker_build.sh orion-cortex-exec up
# Then set EMBODIMENT_TOWN_SIM_ENABLED=true after world wipe / Convex deploy.
```

Until then leave `EMBODIMENT_TOWN_SIM_ENABLED=false`.

Enablement checklist (verify-live on issue #4572-style comment after flag on):

1. Migration applied; `town_sim_scene_resolved` / `town_sim_prediction_score` exist.
2. 24 h census: unacknowledged `simOutbox` rows ≈ 0; row counts in both `town_sim_*` tables.
3. At least one scored row each for a scene `conversationId` and a quest `eventId` (same ids the open used).
4. Keep `EMBODIMENT_TOWN_ORION_PROPOSE_ENABLED=false` until Juniper picks the propose loop.

## Risks / concerns

- Severity: medium
- Concern: A6 signal unknown until live scored scenes exist after enablement; propose loop still undecided
- Mitigation: sim flag off by default; propose default now false; caps; dead-signal verdict field on scores; open→score join wired in this round
- Issues: #4609 closed by this join; remaining #4610 #4611 #4612 #4613 #4614; prior #4592 #4593 #4594

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4560
