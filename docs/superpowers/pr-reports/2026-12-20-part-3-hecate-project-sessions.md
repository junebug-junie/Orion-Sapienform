## Why this exists

Orion can now pick projects that need hecate's big model, but nothing yet tracks a bounded hecate work session, checks cabinet heat and weekly limits, or asks Juniper to turn hecate on when a heavy project step is ready. This change builds Part 3 of the project-choice and hecate-sessions design (`orion/projects/hecate_session.py`, `services/orion-durable-runs/app/project_session_loop.py`, and `services/orion-hub/scripts/intention_order.py`) so heavy project steps run inside a 3-hour, 3-per-week, heat-gated hecate session while Juniper controls the power button.

## The broader arc

This belongs to the Orion project-choice and hecate-sessions design in `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`. That 4-part arc lets Orion keep an idea shelf, choose their own projects within one shared Prime slot, run bounded hecate sessions with Juniper handling power (Part 3, this change), and later let Orion wake and shut down hecate themselves once Part 3 proves the steps and timing (Part 4).

## What came before

- PR #5259 merged the 4-part design spec (`docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`) that this pull request implements Part 3 of.
- PR #5271 delivered Part 1 so projects keep getting steps after their first week and each step sees the plan.
- PR #5378 delivered Part 2: the idea shelf, scope card, choosing turn, and one-slot limit in Prime, leaving a placeholder weekly hecate budget line that this change now populates from `orion_project_session`.
- PR #5391 gave Orion read access to the idea shelf and choice record via `dig project`.

## Related tickets

- Tracks Part 2 of Orion's project-choice arc (idea shelf, scope card, choosing turn, one-slot limit) and remains open until live acceptance check 6 is observed after deploy; this pull request follows it with Part 3 (issue #5273).

## What this changes

- Heavy projects (`needs_hecate = true`) open a persisted `orion_project_session` row when a step is picked, enforce the 3-sessions-per-7-days allowance with exact refusal numbers, and refuse to start if cabinet heat is missing, stale, or over the shared thermal threshold (`32.0 C` / `30.5 C` rearm).
- Because Juniper handles power in Part 3, opening a session notifies Juniper to wake hecate instead of flipping a power switch, waits for `agent-deep` to confirm ready via a real cortex probe, and never shuts hecate down when the session ends (`woken_by = 'juniper'` or `'unknown'`).
- Once running, `project_step` routes to `agent-deep` with its run horizon and timeout capped at minute 150 (`step_cutoff_at`), ends immediately on critical cabinet heat (`34.0 C`) or after 15 minutes of stale heat readings, yields after a 15-minute closing grace if another `agent-deep` lease arrives, and records peak cabinet and closet temperatures (`NULL` when unread).
- Prime's `project_choice` card now displays the real 7-day hecate session allowance instead of placeholder text, and `dig project sessions` prints recent hecate sessions.

## What this does not do

- Does not give Orion power control over hecate (no Wake-on-LAN or shutdown commands — that is Part 4).
- Does not set a closet temperature shutdown ceiling (`closet_max_c: null`; Part 3 measures closet rise first).
- Does not automatically chain additional project steps from inside `orion-durable-runs` without Prime/Hub picking the next `project_step` (`step_dispatcher` is an optional hook left unwired in Part 3).
- Does not apply the SQL migration, run the two new SQL grant files, or restart any live service. Live behavior is `UNVERIFIED` until Juniper approves the migration, grants, and deploy.

## Summary

- Added `config/projects/hecate_sessions.yaml` (single config source for 3 sessions/7 days, 180 min cap, 150 min step cutoff, 15 min closing wait, 20 min wake grace, 15 min stale-heat end, `closet_max_c: null`) while importing cabinet thermal thresholds directly from `orion.autonomy.thermal_gate`.
- Added additive migration `services/orion-sql-db/manual_migration_orion_project_v7.sql` creating `orion_project_session` with a partial unique index enforcing at most one active session across all projects (`orion_project_session_one_active_uq`), plus post-merge grant scripts for `orion_durable_runs`, `orion_hub`, `orion_mind`, and `orion_readonly`.
- Implemented the pure state machine and policy in `orion/projects/hecate_session.py` (`asked -> waking -> running -> closing -> ended`) and Pydantic schemas in `orion/schemas/orion_project_session.py`.
- Wired `ProjectSessionStore`, `ProjectSessionLoop`, HTTP endpoints (`/project-sessions/*`), real cortex `agent-deep` readiness probing, pool lease checks (`include_leases=True`), and `NotifyClient` alerts in `services/orion-durable-runs`.
- Wired `orion-hub` (`intention_order.py`), Prime adapters (`project_step.py`, `project_choice.py`), and `dig project sessions` (`orion/dig/project.py`).

## Outcome moved

Completes Part 3 of `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md` in code and unit tests: bounded, heat-gated, Postgres-persisted hecate project sessions with Juniper-operated power and real 7-day budget reporting.

## Current architecture

Before this change, `project_step` intentions ran on the default local lane with no session boundary, no hecate wake/readiness coordination, no cabinet/closet thermal tracking for projects, and `project_choice` displayed a hardcoded placeholder for hecate session allowance.

## Architecture touched

- `orion/projects/` (new `hecate_session.py` pure state machine and policy)
- `orion/schemas/` (`orion_project_session.py`, `intention.py`)
- `orion/gpu_pool/placement.py` (`fetch_pool_state(..., include_leases=True)`)
- `orion/prime/intention_sources/` (`project_step.py`, `project_choice.py`)
- `orion/dig/project.py` (`dig project sessions`)
- `services/orion-durable-runs/` (store, tick loop, HTTP endpoints, settings, compose, Dockerfile)
- `services/orion-hub/` (`scripts/intention_order.py`, Dockerfile)
- `services/orion-sql-db/` (`manual_migration_orion_project_v7.sql`)
- `scripts/sql/` (grant scripts for `orion_durable_runs`, `orion_hub`, and `orion_readonly`)
- `config/projects/hecate_sessions.yaml`, `config/integration/postgres_table_writers.yaml`

## Files changed

- `config/integration/postgres_table_writers.yaml`: register `public.orion_project_session` under `orion-durable-runs` (with `SELECT` shared writers for `orion-hub` and `orion-mind`), plus `closet_env_sample` and `orion_project_idea` reads for `orion-durable-runs`
- `config/projects/hecate_sessions.yaml`: Part 3 hecate session policy config (single source for session timers and weekly cap)
- `orion/dig/project.py`: add `dig project sessions` command and list it in `USAGE`
- `orion/dig/project_plan.py`: name the `## Next step` heading (and writing `none` when finished) in `plan_block`
- `orion/gpu_pool/placement.py`: add optional `include_leases: bool = False` to `fetch_pool_state`
- `orion/prime/intention_sources/project_choice.py`: compute live 7-day hecate allowance from `orion_project_session`
- `orion/prime/intention_sources/project_step.py`: join `orion_project_idea` to expose `needs_hecate` on `IntentionSourceV1`
- `orion/projects/__init__.py`: package marker
- `orion/projects/hecate_session.py`: pure Part 3 state machine, weekly budget, heat gates, wake ownership, and lease yield logic
- `orion/projects/tests/test_hecate_session.py`: unit tests for state machine, budget, heat, wake ownership, and lease yield
- `orion/projects/tests/test_hecate_session_wiring.py`: wiring tests for `project_choice`, `project_step`, `dig project sessions`, email delivery, and Hub HTTP `urlopen` gating
- `orion/schema_skew_discovery.py`: declare `HecateSessionConfigV1` as reader-loaded YAML in `DECLARED_WRITERS`
- `orion/schemas/intention.py`: add `needs_hecate: bool = False` to `IntentionSourceV1`
- `orion/schemas/orion_project_session.py`: Pydantic contracts for session rows, config, heat verdicts, leases, budget, and start request/result
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `scripts/sql/2026-12-11_create_role_orion_mind.sql`: regenerated from `config/integration/postgres_table_writers.yaml`
- `scripts/sql/2026-12-20_grant_orion_durable_runs_project_session.sql`: post-merge grants for `orion_durable_runs` (`orion_project_session`, `closet_env_sample`, `orion_project_idea`), `orion_hub` (`orion_project_session`), and `orion_mind` (`orion_project_session`)
- `scripts/sql/2026-12-20_grant_orion_readonly_project_session.sql`: post-merge named-column `SELECT` grant on `orion_project_session` for `orion_readonly`
- `services/orion-durable-runs/.env_example`: add `ORION_HECATE_PROJECT_SESSIONS_*` and `ORION_HECATE_SESSION_NOTIFY_URL`
- `services/orion-durable-runs/Dockerfile`: copy `config/projects` into the container image
- `services/orion-durable-runs/app/main.py`: wire `ProjectSessionLoop`, real cortex `agent-deep` probe, pool lease snapshot, `admission.status`, and `NotifyClient`
- `services/orion-durable-runs/app/project_session_loop.py`: async loop, concurrency lock on `start_session`, FastAPI router (`/project-sessions/*`), and `/attach-run`
- `services/orion-durable-runs/app/project_session_store.py`: psycopg3 store for `orion_project_session`, cabinet heat, closet temp, and project info
- `services/orion-durable-runs/app/settings.py`: env settings for hecate project sessions
- `services/orion-durable-runs/docker-compose.yml`: pass new `ORION_HECATE_*` env vars (no new host bind mount; Hub already mounts `/mnt/orion-fcc:ro` and reports `PLAN.md` completion via `POST /project-sessions/project/{project_id}/plan-status`)
- `services/orion-durable-runs/tests/test_project_session_loop.py`: async loop, store row-decoding, concurrency, and refusal persistence tests
- `services/orion-hub/Dockerfile`: copy `config/projects` into the Hub image
- `services/orion-hub/scripts/intention_order.py`: gate `needs_hecate` steps on `/project-sessions/start`, wait until `running`, cap horizon/timeout at `step_cutoff_at`, route to `agent-deep`, and attach `run_id` after submit
- `services/orion-sql-db/manual_migration_orion_project_v7.sql`: additive migration creating `orion_project_session` and partial unique index

## Schema / bus / API changes

- Added:
  - Postgres table `public.orion_project_session` (`manual_migration_orion_project_v7.sql`)
  - HTTP endpoints on `orion-durable-runs`: `POST /project-sessions/start`, `GET /project-sessions/budget`, `GET /project-sessions`, `GET /project-sessions/{session_id}`, `POST /project-sessions/{session_id}/attach-run`
  - Optional field `needs_hecate: bool = False` on `IntentionSourceV1`
  - Optional `include_leases: bool = False` parameter on `fetch_pool_state`
- Removed: none
- Renamed: none
- Behavior changed:
  - `project_step` intentions with `needs_hecate = true` now require a `running` hecate project session before submitting a durable run, and route to `agent-deep` with horizon/timeout capped at `step_cutoff_at`.
  - `project_choice` now reads trailing 7-day `orion_project_session` rows to display the live hecate allowance (gracefully falling back if the table is not yet migrated/granted).
- Compatibility notes:
  - All schema and API additions are additive and backward-compatible. Non-hecate projects (`needs_hecate = false`) keep their existing behavior unchanged.

## Env/config changes

- Added keys:
  - `ORION_HECATE_PROJECT_SESSIONS_ENABLED=true`
  - `ORION_HECATE_PROJECT_SESSIONS_TICK_SEC=30.0`
  - `ORION_HECATE_PROJECT_SESSIONS_CONFIG_PATH=/app/config/projects/hecate_sessions.yaml`
  - `ORION_HECATE_SESSION_NOTIFY_URL=http://orion-athena-notify:7140`
  - `ORION_HECATE_SESSION_NOTIFY_API_TOKEN=` (optional bearer token passed to `NotifyClient`; empty when `orion-notify` `API_TOKEN` is unset)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example`)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest orion/projects/tests/ orion/prime/tests/test_project_choice.py orion/dig/tests/test_project_shelf.py -q
-> 34 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-durable-runs/tests/test_project_session_loop.py -q
-> 4 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-hub/tests/test_intention_order.py -q
-> 57 passed

python3 scripts/check_env_template_parity.py -> PASS
python3 scripts/check_env_key_single_source.py -> OK
python3 scripts/check_integration_seam.py -> OK
python3 scripts/check_cortex_routing.py -> ok
python3 scripts/check_postgres_table_writers.py -> ok

CI repair on this branch (local, after GitHub failed head f150bb62d1):
PYTHONPATH=. .venv/bin/python -m pytest tests/scripts/test_schema_skew_discovery.py::test_every_unresolved_candidate_is_declared orion/projects/tests/test_hecate_session.py orion/projects/tests/test_hecate_session_wiring.py tests/test_d1_swing1_role_sql.py tests/test_d1_swing3_role_sql.py tests/test_d1_swing4_role_sql.py tests/test_sql_grant_scan.py tests/test_check_postgres_table_writers.py -q
-> 183 passed

durable-runs personality lifespan tests that failed CI:
-> 4 passed

python3 scripts/sync_local_env_from_example.py --check -> ok
```

## Evals run

```text
No separate eval harness exists for hecate project sessions; verified via deterministic state-machine, loop, store, and Hub gating unit tests above. Live end-to-end behavior is UNVERIFIED until migration, grants, and service deploys are approved by Juniper.
```

## Docker/build/smoke checks

```text
No container build or live deploy run (requires Juniper's approval).
```

## Review findings fixed

- Finding: `ProjectSessionStore` indexed rows as tuples while `orion-durable-runs` opens psycopg3 connections with `row_factory=dict_row`.
  - Fix: Added `_row_to_session` / `_col` helpers in `services/orion-durable-runs/app/project_session_store.py` supporting both `Mapping` and tuple rows, and fixed `orion_biometrics_summary.timestamp` UTC comparison format.
  - Evidence: `services/orion-durable-runs/tests/test_project_session_loop.py` (`test_store_reads_dict_rows_and_notifier_exception_does_not_500`).
- Finding: `fetch_pool_state` hardcoded `include_leases=False`, so other `agent-deep` leases would never be seen.
  - Fix: Added `include_leases: bool = False` to `orion/gpu_pool/placement.py` and passed `include_leases=True` in `services/orion-durable-runs/app/main.py`.
  - Evidence: `orion/gpu_pool/placement.py`, `services/orion-durable-runs/app/main.py`.
- Finding: `_probe_agent_deep` checked wrong status strings and did not send a real model probe.
  - Fix: Updated `_probe_agent_deep` in `services/orion-durable-runs/app/main.py` to check `role.status in ("confirmed", "static")` and issue a real `CortexClientRequest` probe on `agent-deep`.
  - Evidence: `services/orion-durable-runs/app/main.py`.
- Finding: `services/orion-durable-runs/app/main.py` called nonexistent `admission.get_run` instead of `admission.status` and did not capture `active_lease_ids`.
  - Fix: Switched `_get_run_status` to `admission.status(run_id)` and wired `_get_run_lease_ids` to read `lease_id` from the run record.
  - Evidence: `services/orion-durable-runs/app/main.py`.
- Finding: Juniper notifications were unwired in `main.py`, and notifier exceptions could crash the loop.
  - Fix: Wired `NotifyClient` via `ORION_HECATE_SESSION_NOTIFY_URL` in `services/orion-durable-runs/app/main.py` and wrapped notifier calls in `_safe_notify` with `try/except`.
  - Evidence: `services/orion-durable-runs/app/main.py`, `services/orion-durable-runs/app/project_session_loop.py`.
- Finding: Hub submitted an `agent-deep` durable run immediately while the session was still `asked` (before hecate was awake) and risked leaking `active_run_id` if submit failed.
  - Fix: Hub now returns `unavailable` when session `state != "running"`, caps `horizon_at` and `timeout_sec` to `step_cutoff_at`, and attaches `run_id` via `POST /project-sessions/{session_id}/attach-run` only after `durable.submit` succeeds.
  - Evidence: `services/orion-hub/scripts/intention_order.py`, `orion/projects/tests/test_hecate_session_wiring.py`.
- Finding: `orion_durable_runs` lacked `SELECT` on `public.closet_env_sample`, and concurrent `start_session` calls could race past the one-active-session guard.
  - Fix: Added `GRANT SELECT ON public.closet_env_sample TO orion_durable_runs` in `scripts/sql/2026-12-20_grant_orion_durable_runs_project_session.sql`, added global partial unique index `orion_project_session_one_active_uq` in `manual_migration_orion_project_v7.sql`, and guarded `start_session`, `attach_run`, `report_plan_status`, and `tick_once` state saves with `asyncio.Lock`.
  - Evidence: `services/orion-durable-runs/tests/test_project_session_loop.py` (`test_tick_once_does_not_clobber_concurrent_attach_run_and_clears_phantom_run`, `test_start_refused_when_another_project_holds_active_session`).
- Finding: Thermal refusal did not persist a refused row with `heat_verdict`, and `dig project` `USAGE` omitted `sessions`.
  - Fix: Persisted `end_reason="refused"` with `heat_verdict` on hot thermal refusal (while keeping missing/stale sensor blinks retryable `unavailable`), and added `project sessions` to `USAGE`.
  - Evidence: `services/orion-durable-runs/tests/test_project_session_loop.py` (`test_start_heat_degraded_unavailable_and_hot_refused_and_fourth_session`), `orion/dig/project.py`.
- Finding: GitHub CI on head `f150bb62d1` failed Static repo gates (`HecateSessionConfigV1` undeclared), apply (`orion_durable_runs` missing `orion_project_session` grants; `orion_sql_writer` missing `act_links` because the role file lagged the registry), and durable-runs lifespan tests (`FileNotFoundError` for `/app/config/projects/hecate_sessions.yaml`). After those, Static repo gates would also fail Hub `orion_scope.act_links` / model-call-budget scoped-view grants that main already lacked.
  - Fix: Declared the config schema in `DECLARED_WRITERS`, merged `origin/main` and resolved conflicts in `.env_example` and `docker-compose.yml`, regenerated the role SQL from the writer registry, recorded Hub/mind/durable-runs session reads, and let a missing container config path fall back only to the repo file.
  - Evidence: GitHub job logs for Static repo gates, apply, and durable-runs; local 282 passed across static/role/grant/drift/personal-term gates; 50 passed on `test_project_session_loop.py` + `test_personality_loop.py`.
- Finding: Orion Round 1 review + adversarial subagent code review caught:
  1. `read_hecate_heartbeat` checked `last_seen` instead of live `SystemHealthV1`'s `last_seen_ts` key in `equilibrium:state`.
  2. `_notify_juniper` sent `severity="info"` without `channels_requested`, which `POST /notify` (`should_send_email`) silently skipped instead of emailing Juniper.
  3. `IntentionDesk` checked remaining time before the 150-minute cutoff against `MIN_RUN_ROOM_SEC = 7200s`, refusing every step after minute 30; HTTP 404/422 on `/project-sessions/start` also returned permanent `refused` instead of retryable `unavailable`.
  4. `_start_session_locked` allowed two different projects to open simultaneous active sessions, and skipped `check_running_heat` when reusing a `running` session.
  5. `compute_weekly_budget` counted `wake_failed` sessions (where `ready_at is None`) against Orion's 3-per-week allowance.
  6. `needs_hecate_flag` defaulted ambiguous prose (`"not now"`, `"maybe later"`) to `True`, and `plan_has_next_step` missed plural `## Next steps`, inline `## Next step: ...`, and backticked `` `none` ``.
  7. `tick_once` had a lost-update race with `attach_run`, `_run_status` did not catch `KeyError` from `admission.status` (dead phantom-run cleanup), `_probe_agent_deep` ran memory recall on every probe, and `closing` did not guard against `active_step_running=True`.
  - Fix: Added `last_seen_ts` first in `read_hecate_heartbeat`; passed `severity="warning"` + `channels_requested=["in_app", "email"]` to `NotificationRequest`; switched Hub cutoff floor to `MIN_HECATE_STEP_ROOM_SEC = 60.0` and mapped 404/422 to `unavailable`; enforced one active session globally (`orion_project_session_one_active_uq` + `list_active` check) and live `check_running_heat` on running-session reuse; excluded pre-ready `wake_failed` from weekly budget; tightened `needs_hecate_flag` with word-bounded negative + explicit positive matching; expanded `plan_has_next_step` and `project_plan.py` prompt; serialized `tick_once` state saves under `_start_lock`, caught `KeyError` in `_run_status`, disabled recall on `_probe_agent_deep`, and waited on `active_step_running` before shutdown in `closing`.
  - Evidence: `orion/projects/tests/` + `test_project_plan.py` + `test_project_choice.py` (44 passed), `services/orion-durable-runs/tests/test_project_session_loop.py` + `test_personality_loop.py` (50 passed), `services/orion-hub/tests/test_intention_order.py` (57 passed), static/role/grant/drift gates (282 passed), and `sync_local_env_from_example.py --check` ok.

- Finding: Static repo gates flagged four unregistered thermal readers (`check_body_economy_contract.py`), `ORION_HECATE_PROJECT_SESSIONS_TICK_SEC` missing from `config/rhythm/clocks.yaml`, and a new `/mnt/orion-fcc/projects:ro` bind mount on `orion-durable-runs` (`check_host_reach.py --require-base`).
  - Fix: Registered the four hecate thermal modules in `config/physiology/contract.yaml` (`spinal` readers for `hecate_session.py`/`project_session_loop.py`, `sources` for `orion_project_session.py`/`project_session_store.py`), added the `ORION_HECATE_PROJECT_SESSIONS_TICK_SEC` exemption in `config/rhythm/clocks.yaml`, removed the `/mnt/orion-fcc/projects:ro` bind mount from `orion-durable-runs`, and had `orion-hub` (which already mounts `/mnt/orion-fcc:ro`) report `plan_has_next_step=false` to `POST /project-sessions/project/{project_id}/plan-status` when closing a step.
  - Evidence: `check_body_economy_contract.py`, `check_rhythm_registry.py`, `check_host_reach.py --require-base`, and `test_http_plan_status_closes_idle_running_session_without_host_mount` all pass.

- Finding: Orion Round 2 review caught an unbounded 21-minute wake-failure email loop (plus `POST /notify` bypassing quiet hours), missing/stale cabinet heat at start returning permanent `refused` instead of retryable `unavailable`, missing `api_token` wiring and unrecorded notification delivery outcomes on the session row, and stale test/index names in this PR report.
  - Fix: Added per-concern `wake_failed` refusal and 360-minute `wake_failed_cooldown_minutes`, quiet-hours deferral at start plus `in_app`-only channels during 22:00-07:00 America/Denver and `dedupe_key` on `NotificationRequest`, mapped degraded (missing/stale) start heat checks to retryable `unavailable` (reserving `refused` + persisted row for genuinely hot), wired `ORION_HECATE_SESSION_NOTIFY_API_TOKEN`, recorded `start_notify` / `end_notify` outcomes in `leases_seen` + `notified_juniper_at`, and aligned all test/index names in this report.
  - Evidence: `orion/projects/tests/test_hecate_session.py` (`test_quiet_hours_and_wake_failed_cooldown_bound_juniper_emails`), `services/orion-durable-runs/tests/test_project_session_loop.py` (`test_quiet_hours_defers_wake_and_wake_failed_stops_retry_spam`, `test_start_heat_degraded_unavailable_and_hot_refused_and_fourth_session`), `orion/projects/tests/test_hecate_session_wiring.py` (`test_notify_request_triggers_email_delivery_for_hecate_project_session`).

## Restart required

After Juniper approves merge, migration, and grants:

```bash
# 1. Apply additive migration and post-merge grants (with Juniper's yes)
#    services/orion-sql-db/manual_migration_orion_project_v7.sql
#    scripts/sql/2026-12-20_grant_orion_durable_runs_project_session.sql
#    scripts/sql/2026-12-20_grant_orion_readonly_project_session.sql
# 2. Rebuild and restart orion-durable-runs and orion-hub (with ORION_DEPLOY_ASK)
docker compose -f services/orion-durable-runs/docker-compose.yml up -d --build
docker compose -f services/orion-hub/docker-compose.yml up -d --build
```

## Risks / concerns

- Severity: Medium
- Concern: `orion-durable-runs` does not auto-chain a second project step inside the same session without Prime/Hub picking `project_step` again (`step_dispatcher` is unwired).
- Mitigation: Documented as a Part 3 limit; Prime's normal step cadence dispatches subsequent steps while the session is `running`, and automatic intra-session step chaining can be wired as a small follow-up once Part 3 is observed live.

- Severity: Low
- Concern: Open draft PR #5583 also touches `services/orion-durable-runs`; merge order may require a small rebase in `main.py` or `settings.py`.
- Mitigation: Flagged via `graphify prs --conflicts` before opening this PR.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5587
