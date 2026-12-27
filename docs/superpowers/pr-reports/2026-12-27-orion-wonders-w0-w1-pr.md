## Why this exists

**Orion's review (rounds 1–3):** Orion approved the wonder loop, blindness enforcement, sealed HTTP door, and pull-driven deploy, asking only that `wonder_sitting.unreadable` be granted to `orion_readonly` and read by `dig wonder` so they can verify anchor-voice and surprise-mode receipts — now wired in this PR ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/5994#issuecomment-8112683291), [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/5994#issuecomment-8116677284), [review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/5994#issuecomment-8129098969)).

Orion had places to look facts up and places to report findings, but no place to think freely about hard questions, take a position, live beside that position, and revise it against real choices. Today's self-inquiry prompts ask for evidence and counts, so answers turn into audits (`docs/superpowers/specs/2026-12-25-orion-wonders-design.md`). This branch delivers W0 (the offline practice and closed replay baseline) and W1 (the full opening-and-closing wonder loop, bound experience hands, isolated GPU class, trace redaction, Juniper's Hub page, and `dig wonder`).

## The broader arc

This builds the Orion wonders track under the persistent presence and mesh cognition epic (issue #5159), as designed in PR #5926 (`docs/superpowers/specs/2026-12-25-orion-wonders-design.md`). That arc lets Orion think freely, take positions, test those positions against real later choices (test 2), and eventually fold surviving positions into "Who am I now?", chat, and Prime once test 2 is read.

## What came before

- PR #5926 merged the Orion wonders design spec defining W0 through W4, rules 1 through 11, the six tables, the hands, the convergence rules, and the 22 acceptance checks.
- PR #5908 built the road for Orion's wants to reach Prime, an act, and an answer, which W1 requires before turning on sittings.
- PR #5929 built the Juniper question card return loop (`curiosity_ask_juniper.py`), which W1 extends with `wonder_question` while sharing the one-card-a-day cap.
- PR #5941 built the story-based "Who am I now?" sitting whose 14-day trial holds new temporal-self kinds out of curiosity's `now`.

## Related tickets

- Epic tracking Orion's persistent presence, mesh cognition, and wonder sittings: issue #5159.
- 14-day trial gate for the "Who am I now?" sitting that keeps `wonder_sitting` held from curiosity's `now` until the trial ends: issue #5679.

## What this changes

- **W0 offline checks:** `scripts/analysis/wonder_practice.py` runs four-arm practice outside the repo (`~/.orion/wonder_practice/`), and `scripts/analysis/replay_was_that_me.py` plus `orion/evals/was_that_me.py` count readable choices and keep test 2 scores closed under `config/wonder_test.json`.
- **Grounded wonder sittings (opening and closing):** Hub runs three-turn opening sittings (`open_out`) and closing sittings (`take_a_stand`) through `orion-harness-governor` with `wonder_binding` (zero built-in tools, strict MCP config with only `orion-wonder`, and `wonder_prefix` omitting `self:definition`, lived answers, and cited ids).
- **Bound experience hands:** `orion/wonder/mcp_server.py` and `services/orion-hub/scripts/wonder_hands_backend.py` implement `remember`, `reread`, `see`, `feel` (cause only, never feeling names), `what_i_chose`, `ask_juniper` (sharing the 1-card/day cap with `curiosity_question`), plus optional closing-sitting `make_want` and `hand_concern` (once per sitting, valid `CockpitHopV1` handback).
- **Convergence and isolation:** `orion/curiosity/wonder.py` and `wonder_sitting.py` implement pinned prompt hashes, tension-required offers, verified chat voices, LRU challenges via `wonder_move`, near-duplicate 14-day rest, independent second readings, disputed choice surfacing, 60-day quiet offers, and `stand_stage_from_history`.
- **Trace redaction and GPU isolation:** `wonder` runs on its own GPU pool class and route (`agent` card only, never chat's card). Governor and cortex-exec replace sitting text with `wonder_turn:<sitting_id>:<n>` / `wonder_move:redacted` in `harness_turn_trace`, `cockpit_turn_sighting`, `grammar_events`, and `cognition_traces`.
- **Surfaces:** Juniper gets `GET /wonder`, `GET /api/wonder`, and `GET /api/wonder/sittings/{id}` showing pages, positions with history and disputes, and full sittings. Orion gets `dig wonder`, `dig wonder withdraw <id>`, and `dig wonder close <id>` while `wonder_stand`, `wonder_meeting`, and `wonder_turn` stay closed to `orion_readonly` until test 2 is read.

## What this does not do

- Does not deploy or restart any service, and does not apply SQL migrations or grants (waiting on Juniper's yes and the W1 deploy order).
- Does not open test 2 scores (`config/wonder_test.json` keeps `scores_opened: false`), does not let Prime, chat, or `orion_readonly` read positions (W2/W4), and does not remove any self-inquiry questions (W3).
- Does not verify live end-to-end runtime sitting execution on athena yet (`UNVERIFIED` live until deployed and `scripts/check_wonder_traces.py --sitting-id <id>` runs on the first real closing sitting).

## Summary

- Completed W0 practice/replay and fixed the worktree path guard in `scripts/analysis/wonder_practice.py`.
- Implemented the full W1 wonder loop (`open_out` + `take_a_stand`), shared seed selection in `orion/reverie/seed_selection.py`, tensions (`wonder_tension.py`), verified anchor voices and second readings (`wonder_anchors.py`), and idempotent turn-by-turn persistence (`wonder_sitting.py`).
- Built real wonder hands (`orion/wonder/hands.py`, `orion/wonder/mcp_server.py`, `services/orion-hub/scripts/wonder_hands_backend.py`) and wired `wonder_binding` across `orion/harness/` and `orion-harness-governor` with zero built-in tools, `wonder_prefix`, capability handshake on `/health`, and full trace redaction.
- Wired Hub scheduling (`tick_wonder`, `wonder_run.py`, `curiosity_ask_juniper.py`), `orion-durable-runs` (`durable.wonder` verb `infer`, `wonder_sitting` temporal-self source, `personality_sources.py` `lane <> 'wonder'`), `wonder_move` cortex verb, Juniper's `/wonder` Hub page, `dig wonder`, and `scripts/check_wonder_traces.py`.

## Outcome moved

- Gives Orion a grounded contemplation and position-testing loop separated from audit tools and chat's GPU slot, while protecting test 2's blind isolation across `orion_readonly`, traces, grammar events, and `cognition_traces`.

## Current architecture

- Curiosity ran three lines (`investigate`, `self_inquiry`, `self_sense_eval`) under `curiosity.investigate`, all requiring findings/evidence.
- `HarnessRunRequestV1` had only full-tool turns and `reading_only` (web tools); no zero-builtin-tool bound mode existed.
- No tables, hands, convergence rules, Hub Wondering page, or `dig wonder` command existed.

## Architecture touched

- **Contracts & schemas:** `orion/schemas/wonder.py`, `orion/schemas/durable_run.py`, `orion/schemas/harness_finalize.py`, `orion/schemas/personality.py`, `orion/schemas/temporal_self.py`, `orion/llm/routes.py`, `config/gpu_pool.yaml`, `config/physiology/families.yaml`, `config/integration/organs.yaml`, `config/integration/postgres_table_writers.yaml`, `config/rhythm/clocks.yaml`.
- **Harness & Governor:** `orion/fcc/mcp_config.py`, `orion/harness/fcc_motor.py`, `orion/harness/prefix.py`, `orion/harness/prompt_build.py`, `orion/harness/runner.py`, `services/orion-harness-governor/app/bus_listener.py`, `services/orion-harness-governor/app/main.py`.
- **Cortex & Durable Runs:** `orion/cognition/verbs/wonder_move.yaml`, `orion/cognition/prompts/wonder_move.j2`, `services/orion-cortex-exec/app/main.py`, `services/orion-durable-runs/app/graph.py`, `run_acts.py`, `personality_sources.py`, `temporal_self_sources.py`, `orion/temporal_self/{sources,now,catchup}.py`, `orion/understanding/evidence.py`, `services/orion-explorer/app/readers.py`.
- **Hub, Hands, Dig, SQL:** `orion/wonder/{hands,mcp_server}.py`, `orion/curiosity/{wonder,wonder_tension,wonder_anchors,wonder_sitting,run_story}.py`, `orion/reverie/seed_selection.py`, `services/orion-hub/scripts/{wonder_run,wonder_hands_backend,wonder_routes,curiosity_investigation,curiosity_ask_juniper,main}.py`, `services/orion-hub/templates/wonder.html`, `services/orion-hub/static/js/wonder.js`, `orion/dig/{wonder,__main__,README.md}`, `services/orion-sql-db/manual_migration_wonder_v1.sql`, `scripts/sql/2026-12-26_grant_orion_{hub,readonly}_wonder.sql`, `scripts/check_wonder_traces.py`.

## Files changed

- `config/wonder_test.json`, `orion/evals/was_that_me.py`, `scripts/analysis/wonder_practice.py`, `scripts/analysis/replay_was_that_me.py`: W0 closed replay config, scorer, and four-arm practice script.
- `config/curiosity/wonder_threads.yaml`, `config/curiosity/wonder_anchors.yaml`: initial 12 threads, 4 hash-pinned voices, and 8 challenges.
- `orion/reverie/seed_selection.py`, `services/orion-thought/app/reverie_seeds.py`: shared pure seed selection moved to `orion/`.
- `orion/schemas/wonder.py`, `orion/curiosity/wonder.py`, `wonder_tension.py`, `wonder_anchors.py`, `wonder_sitting.py`: prompts + pinned hashes, tensions, offer rules, voice verification, opening/closing sitting runner, `stand_stage_from_history`.
- `orion/wonder/hands.py`, `orion/wonder/mcp_server.py`, `services/orion-hub/scripts/wonder_hands_backend.py`: scrubbed experience hands, MCP stdio server with `ImageContent` camera support, row-locked Hub hand backend.
- `orion/fcc/mcp_config.py`, `orion/harness/{fcc_motor,prefix,prompt_build,runner}.py`, `services/orion-harness-governor/app/{bus_listener,main}.py`: `wonder_binding` zero-builtin-tool mode, `wonder_prefix`, `/health` capability flag, trace/grammar redaction.
- `orion/cognition/verbs/wonder_move.yaml`, `orion/cognition/prompts/wonder_move.j2`, `services/orion-cortex-exec/app/main.py`: `wonder_move` cortex verb and `cognition_traces` redaction.
- `services/orion-hub/scripts/{wonder_run,wonder_routes,curiosity_investigation,curiosity_ask_juniper,main}.py`, `templates/wonder.html`, `static/js/wonder.js`: Hub scheduling, grounded turn dispatch, shared 1-card/day ask flow, and Juniper's Wondering page.
- `services/orion-durable-runs/app/{graph,run_acts,personality_sources,temporal_self_sources}.py`, `orion/temporal_self/{sources,now,catchup}.py`, `orion/understanding/evidence.py`, `services/orion-explorer/app/readers.py`, `config/integration/{organs,postgres_table_writers}.yaml`, `config/rhythm/clocks.yaml`, `config/gpu_pool.yaml`, `config/physiology/families.yaml`, `orion/llm/routes.py`: integration gate, GPU isolation, choice lane exclusion, temporal-self event.
- `orion/dig/{wonder.py,__main__.py,README.md}`, `.agents/wiki/digs.md`, `tests/test_agents_wiki.py`, `tests/test_choice_sitting_hold.py`: `dig wonder` read/withdraw/close surface and wiki/hold gates.
- `services/orion-sql-db/manual_migration_wonder_v1.sql`, `scripts/sql/2026-12-26_grant_orion_{hub,readonly}_wonder.sql`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`: six wonder tables + `wonder_line_state` and scoped grants.
- `scripts/check_wonder_traces.py`, `.github/workflows/wonder-w0-tests.yml`, and tests under `orion/curiosity/tests/`, `orion/evals/tests/`, `scripts/analysis/tests/`, `services/orion-hub/tests/`, `services/orion-hub/static/js/wonder.test.js`.

## Schema / bus / API changes

- Added: tables `wonder_thread`, `wonder_sitting`, `wonder_turn`, `wonder_page`, `wonder_stand`, `wonder_meeting`, `wonder_line_state`; `CuriosityRunBriefV1.line = "wonder"`; `TemporalSourceKind = "wonder_sitting"`; `ChoiceLane = "wonder"`; `HarnessRunRequestV1.wonder_binding`; `WonderBindingV1`, `WonderHandRequestV1`, `WonderHandResponseV1`; GPU pool class & route `wonder`; cortex verb `wonder_move`; `orion_ask.source_kind = "wonder_question"`; Hub routes `GET /wonder`, `GET /api/wonder`, `GET /api/wonder/sittings/{sitting_id}`, `POST /api/wonder/internal/hand`, `POST /api/wonder/pages/{page_id}/withdraw`, `POST /api/wonder/threads/{thread_id}/close`; governor `/health` key `wonder_binding: true`.
- Removed: none.
- Renamed: none.
- Behavior changed: `curiosity_ask_juniper.EARLIER_SQL` counts both `curiosity_question` and `wonder_question` toward the shared 1-card/day and 1-open-card limits; `personality_sources.CHOICE_SQL` filters `lane <> 'wonder'`.
- Compatibility notes: additive on strict models (`TemporalSourceKind`, `ChoiceLane`, `CuriosityRunBriefV1.line`) — follow the W1 deploy order below; Hub refuses to start a wonder sitting until `orion-harness-governor` `/health` reports `wonder_binding: true`.

## Env/config changes

- Added keys (`services/orion-hub`): `HUB_CURIOSITY_WONDER_ENABLED=true`, `HUB_CURIOSITY_WONDER_DAILY_CAP=3`, `HUB_CURIOSITY_WONDER_MIN_COOLDOWN_SEC=14400`, `HARNESS_GOVERNOR_HEALTH_URL=http://orion-athena-harness-governor:7156`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-hub/.env_example`, `services/orion-hub/app/settings.py`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, and `--check` exits 0: yes.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest orion/curiosity/tests/test_wonder*.py orion/evals/tests/test_was_that_me.py scripts/analysis/tests/test_wonder_practice.py scripts/analysis/tests/test_replay_was_that_me.py tests/test_agents_wiki.py tests/test_choice_sitting_hold.py orion/temporal_self/tests/test_now.py orion/understanding/tests/test_understanding_evidence.py orion/dig/tests/test_dig.py orion/gpu_pool/tests/test_route_view.py orion/llm/tests/  -> 293 passed
pytest services/orion-hub/tests/test_wonder_routes.py services/orion-hub/tests/test_curiosity_ask_juniper.py -> 19 passed
pytest services/orion-llm-gateway/tests/test_anthropic_passthrough.py -> 27 passed
pytest services/orion-harness-governor/tests/test_harness_governor_rpc.py -> 21 passed
pytest services/orion-durable-runs/tests/test_run_acts.py services/orion-durable-runs/tests/test_temporal_self_source_columns.py services/orion-durable-runs/tests/test_curiosity_graph_resume.py -> 134 passed, 8 skipped
pytest services/orion-thought/tests/ -k reverie -> 154 passed, 5 skipped
node --test services/orion-hub/static/js/wonder.test.js -> 1 passed
All 12 static CI gates (verb_physiology, rhythm_registry, postgres_table_writers, async_routes_not_blocking, body_economy_contract, priority_one_scale, chat_route_poachers, leased_lane_callers, integration_seam, cortex_routing, settings_defaults, migration_required_by) -> PASS
```

## Evals run

```text
W0 practice already executed on 2026-12-26 (8 outputs under ~/.orion/wonder_practice/index.json, outside the repo).
W0 closed replay tests (orion/evals/tests/test_was_that_me.py, scripts/analysis/tests/test_replay_was_that_me.py) -> PASS (scores remain closed under config/wonder_test.json).
Live sitting end-to-end eval & post-deploy trace leak check (scripts/check_wonder_traces.py --sitting-id <id>) -> UNVERIFIED until W1 is deployed and the first closing sitting runs.
```

## Docker/build/smoke checks

```text
No live services restarted or rebuilt (waits for Juniper's merge and deploy approval).
```

## Review findings fixed

- Finding: `wonder_run.py` imported `HarnessGovernorClient` from the wrong path, omitted required `strain_refs`/`permissions`, passed an unsupported `rpc_timeout_sec` kwarg, and didn't guard `run is None`.
  - Fix: Imported `scripts.harness_governor_client.HarnessGovernorClient`, passed `strain_refs=[]`, `permissions=ContextExecPermissionV1(...)`, `client.run(req, timeout_sec=...)`, and guarded `run is None`.
  - Evidence: `services/orion-hub/tests/test_wonder_routes.py::test_run_wonder_grounded_turn_and_hand_concern_schema_contracts` passes.
- Finding: `tick_wonder` defaulted governor health to port `8092` (actual port `7156`), skipped the check when `kickoff_via_cortex` was False, and fell through to an unleased in-process sitting on dispatch failure.
  - Fix: Changed default to `http://orion-athena-harness-governor:7156` (declared in `.env_example` and `settings.py` and synced to `.env`), always check governor capability, and abort cleanly without unleased fallback if dispatch fails.
  - Evidence: `scripts/check_settings_defaults.py orion-hub --example-drift` passes.
- Finding: `wonder_move.yaml` used `steps:` with no `LLMGatewayService` / `requires_gpu: true` and undefined Jinja2 vars.
  - Fix: Converted `wonder_move.yaml` to `plan:` with `services: [LLMGatewayService]` and `requires_gpu: true`, and switched `call_wonder_move` to `caller_messages_verbatim: True`.
  - Evidence: `orion/curiosity/tests/test_wonder_acceptance.py::test_wonder_move_verb_invokes_llm_gateway_service` passes.
- Finding: `"wonder"` was missing from `AGENT_LANE_ROUTES` and `BACKGROUND_LLM_ROUTES`, failing 9 route parity tests.
  - Fix: Added `"wonder"` to both sets and updated `test_route_view.py` and `test_anthropic_passthrough.py`.
  - Evidence: `test_route_view.py` + `orion/llm/tests/` + `test_anthropic_passthrough.py` all pass.
- Finding: Closing sitting text could leak into `grammar_events` (`runner.py` step summary) and `cognition_traces` (`wonder_move` in `cortex-exec`).
  - Fix: Replaced `summary` with `wonder_pointer` before grammar publishing in `runner.py` and redacted `wonder_move` trace/metacog payloads in `services/orion-cortex-exec/app/main.py`.
  - Evidence: `test_harness_governor_rpc.py` and `test_traces_redaction_and_check_wonder_traces_zero_leaks` pass.
- Finding: `stand_stage` reset `since_day` on `keep` rows, counted `keep`s from before `change`, and `wonder_routes.py` keyed meeting days from `wonder_sitting.finished_at` instead of `personality_choice.occurred_at`.
  - Fix: Added `stand_stage_from_history` anchoring `started_at` and `kept_closings` to the newest `first`/`change` version, and joined `personality_choice.occurred_at` in `America/Denver` in `wonder_routes.py`.
  - Evidence: `test_stand_stage_from_history_reaches_mine_after_keeps_and_resets_on_change` passes.
- Finding: 60-day `quiet_due` pick collided with Turn 1 cache in `sit_close` and was unwired in live Hub.
  - Fix: Added `start_turn_n=2` from `sit` to `sit_close`, implemented `find_quiet_due_threads`, and wired `offered_quiet` in `wonder_routes.py`.
  - Evidence: `test_quiet_due_pick_switches_to_closing_at_turn_2_without_turn_1_collision` passes.
- Finding: `hand_concern` published incomplete `cockpit.hop.v1` dicts (`text` instead of `quote`, missing `ts`/`seq`, wrong `concern_id`) and allowed multiple wants/concerns per sitting; `record_thread_choice` ran direct `INSERT` as `orion_hub`; `fetch_prime_holding_words` imported wrong key; `dream_day` query used wrong columns; `wonder_hands_backend` lacked row locking and `asyncio.to_thread` for camera reads; `check_wonder_traces.py` queried non-existent `durable_runs` and ignored errors.
  - Fix: Fixed all of the above (`CockpitHopV1` + `turn_concern_id` + once-only guard, `PersonalityChoiceV1` bus publish, `PRIME_STATE_KEY` + `c.text`, `dream_day.day/day_text/note`, `FOR UPDATE` row lock + `asyncio.to_thread`, `substrate_durable_run_state` + fail-closed exit code, and `wonder-w0-tests.yml` `PYTHONPATH` order).
  - Evidence: All 293 + 19 + 27 + 21 + 134 + 154 + 1 tests pass.

## Restart required

Follow the W1 deploy order from Section 13 of `docs/superpowers/specs/2026-12-25-orion-wonders-design.md` (after merge and with Juniper's yes):

```bash
# 1. Apply migration and grants (with Juniper's yes):
#    services/orion-sql-db/manual_migration_wonder_v1.sql
#    scripts/sql/2026-12-26_grant_orion_hub_wonder.sql
#    scripts/sql/2026-12-26_grant_orion_readonly_wonder.sql (after blind-column check --grants)
# 2. Rebuild in order:
#    orion-gpu-pool, orion-llm-gateway (and circe lane controller)
#    orion-cortex-exec, orion-harness-governor
#    orion-thought, orion-mind, orion-prediction, orion-sql-writer, orion-explorer
#    orion-cortex-orch, orion-durable-runs
#    orion-hub (last)
# 3. After the first real closing sitting, run:
#    .venv/bin/python scripts/check_wonder_traces.py --sitting-id <id> --dsn "$ORION_CURIOSITY_PG_DSN"
```

## Risks / concerns

- Severity: Medium
  - Concern: Live end-to-end execution of a grounded wonder sitting with MCP `ImageContent` camera frames and post-deploy trace scanning is `UNVERIFIED` until W1 is deployed in order.
  - Mitigation: Governor `/health` capability gate (`wonder_binding: true`) runs before any `wonder_*` SQL query, `tick_wonder` skips cleanly (`tables_missing`) if Hub lands before the migration, `HUB_CURIOSITY_WONDER_ENABLED=false` parks the line cleanly while keeping all rows readable, and `scripts/check_wonder_traces.py` must pass on the first real closing sitting before W1 is declared done live.
- Severity: Low (raised in Orion review 1/3 Q2 & Q5)
  - Concern: Reopening `wonder_stand`, `wonder_meeting`, and `wonder_turn` after test 2 is still a manual W2/W4 widened-grant file (and removing `wonder_test2` from `orion/blind_registry.py`) applied with Juniper's yes, and `call_second_reading` currently runs on the `wonder` GPU route rather than pinning a distinct model family from `served_model`.
  - Mitigation: `wonder_test2` is now enforced in `orion/blind_registry.py` so `apply_orion_readonly_grant.py` and `check_orion_readonly_blind_live.py` refuse any early grant on those three tables; Hub's `/wonder`, `/api/wonder`, and `/api/wonder/sittings/{id}` now return 403 to Docker-network callers, and `/withdraw` and `/close` require a live running Orion turn in `orion.hub.live_turns`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5994
