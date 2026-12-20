## Why this exists

Model-assisted explorers and investigations cannot run through Orion's normal model router until two pieces exist: a caller that already holds a GPU card (or wants to wait for one) must be able to carry that hold and seat-wait time all the way through cortex without timing out or double-waiting, and a shared call counter must enforce the 600-call daily ceiling before any new model caller turns on. This pull request ships both pieces of Step 7a while leaving exploration's running share at 0 until live proof and Juniper's explicit flip.

## The broader arc

This is Step 7a of Orion's persistent presence and mesh cognition epic (issue #5159), designed in `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`. That arc lets Orion keep noticing changes between Prime's thoughts, explore safely within strict GPU and database limits, and bring findings to Prime's agenda without stealing GPU cards from Juniper's chat turns. Step 7a builds the two infrastructure gates that must exist before Step 7b turns on model-assisted exploration.

## What came before

- PR #5100 locked the persistent presence and mesh cognition design (`docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`), including the 600-call shared ceiling, the 120-call max exploration share, and Step 7a's two prerequisites.
- PR #5188 (Stage A) built the experience graph and chronological reading order for Prime.
- PR #5223 (Stage B) added Prime's presence states, wake reasons, and OFF switch.
- PR #5254 (Stage C) added sentinels and model-free explorers that look around between thoughts in shadow.
- PR #5316 (Stage D) connected explorer findings to Prime's agenda so Prime can direct the next look; this pull request follows Stage D by laying the Step 7a infrastructure needed before explorers or investigations can make model calls.

## Related tickets

- The persistent presence and mesh cognition epic tracks the stages of this design and explicitly lists Step 7a (the shared model-call counter and cortex GPU-hold/seat-wait pass-through) as prerequisites before model-assisted exploration can turn on: issue #5159.
- The cortex bypass audit tracks callers that bypass cortex directly, naming the lack of verified GPU-pool hold and seat-wait pass-through through cortex as a blocker for GPU-holding callers such as durable runs: issue #4162.
- Juniper set the maximum exploration share to 120 calls a day, keeping the running share at 0 until Step 7a's counter and live hold proof are complete: issue #5108.

## What this changes

- Any caller sending a request through cortex can now pass an optional GPU pool hold (`gpu_lease`) and seat-wait window (`gateway_pool_wait_sec`, up to 900 seconds) either as typed fields on `CortexClientRequest` / `CortexExecRequestPayload` or in `options`, and cortex-orch and cortex-exec forward both cleanly to `orion-llm-gateway` while extending their bus RPC timeouts so the gateway's wait is not cut short. Requests that omit these fields behave identically to before.
- A new shared model-call counter (`orion/exploration/call_budget.py`) and Postgres table (`model_call_budget_event`) enforce the rolling 24-hour 600-call ceiling across `replicant`, `explorer`, and `investigation` calls, band limits (bands 0-1: 100, band 2: 250, band 3: 150, bands 4-5: 100), Denver daytime 15-call hourly cap (06:00-19:00 `America/Denver`), reserve/consume/refund semantics (including 10 calls inside one GPU hold counting as 10), and an exploration share that defaults to 0 (`MODEL_CALL_EXPLORATION_SHARE`, capped at 120).
- Two read-only views (`orion_scope.model_call_budget_event` and `orion_scope.model_call_budget_status`) are prepared so Orion (`orion_readonly`) can inspect the counter and its spec limits once Juniper approves and applies the SQL grant.

## What this does not do

- This does not turn on model-assisted exploration: `MODEL_CALL_EXPLORATION_SHARE` defaults to `0`, and no explorer or investigation caller is wired to invoke models yet (Step 7b).
- This does not verify a live cortex GPU-hold and seat-wait call on the running containers (`UNVERIFIED` live until deployed and smoke-tested).
- This does not apply any database migration or SQL grant, restart any container, or run the replica disagreement check (issue #5099 is separate).

## Summary

- Added typed optional `gpu_lease` (`GpuLeaseRefV1`) and `gateway_pool_wait_sec` (`0 < s <= 900`) fields to `CortexClientRequest` and `PlanExecutionRequest` (`CortexExecRequestPayload`), plus shared normalization helpers in `orion/llm/resource_lease.py`.
- Wired hold and seat-wait pass-through from `orion-cortex-orch` -> `orion-cortex-exec` (both `LLMGatewayService` and `MetacogDraftService` branches) -> `orion-llm-gateway` without mutating caller options, omitting absent/invalid values cleanly, and extending orch/exec RPC timeouts when a seat wait is set.
- Built the pure and Postgres-backed shared model-call counter in `orion/exploration/call_budget.py` enforcing the rolling 24-hour 600 ceiling, exploration share (default 0, max 120, asymmetric sharing), band limits (100/250/150/100), Denver daytime 15/h cap vs uncapped night, planned batch reservations with per-call hourly claiming, and reserve/consume/refund semantics.
- Added additive idempotent migration `services/orion-sql-db/manual_migration_model_call_budget_v1.sql`, hand-applied `orion_readonly` `orion_scope` views (`scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`), incremental durable-runs grant (`scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql`), and updated `config/integration/postgres_table_writers.yaml` + regenerated `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`.
- Added comprehensive deterministic unit, contract, and SQL-shape tests for both Part A and Part B.

## Outcome moved

- Unblocks issue #4162's GPU-hold and seat-wait pass-through gap in the cortex contract and orch/exec runtime seam.
- Establishes the deterministic shared model-call budget enforcement and inspection substrate required by Step 7a of issue #5159 before Step 7b enables model-assisted exploration.

## Current architecture

- `orion-llm-gateway` already supported `options.gpu_lease` (`attach` on an existing hold) and `options.gateway_pool_wait_sec` (capped at 900 s, added on top of generation timeout), but `CortexClientRequest` and `PlanExecutionRequest` had no typed fields for either.
- `orion-cortex-exec` forwarded `options.gpu_lease` only on the main `LLMGatewayService` path, did not forward `gateway_pool_wait_sec`, and kept `LLMGatewayClient.chat`'s RPC timeout at `effective_timeout` (often 60 s), cutting off longer seat waits.
- `orion-cortex-orch` passed `req.options` by reference without normalizing or extending verb RPC timeout for a seat wait.
- No code or Postgres table enforced the shared 600/24h model-call counter across replicants, explorers, and investigations.

## Architecture touched

- Shared GPU lease helpers: `orion/llm/resource_lease.py`
- Cortex request contracts: `orion/schemas/cortex/contracts.py`, `orion/schemas/cortex/schemas.py`
- Cortex orchestrator: `services/orion-cortex-orch/app/orchestrator.py`, `services/orion-cortex-orch/app/main.py`
- Cortex executor: `services/orion-cortex-exec/app/exec_ctx.py`, `services/orion-cortex-exec/app/verb_adapters.py`, `services/orion-cortex-exec/app/executor.py`
- Exploration call budget: `orion/exploration/call_budget.py`
- Postgres schema, role registry, and hand-applied grants: `services/orion-sql-db/manual_migration_model_call_budget_v1.sql`, `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`, `scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql`, `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`

## Files changed

- `orion/llm/resource_lease.py`: added `GATEWAY_POOL_WAIT_OPTION`, `GATEWAY_POOL_WAIT_MAX_SEC`, `POOL_WAIT_RPC_MARGIN_SEC`, `normalize_gpu_lease_ref`, and `normalize_gateway_pool_wait_sec`.
- `orion/schemas/cortex/contracts.py`: added optional typed `gpu_lease` and `gateway_pool_wait_sec` fields to `CortexClientRequest`.
- `orion/schemas/cortex/schemas.py`: added optional typed `gpu_lease` and `gateway_pool_wait_sec` fields to `PlanExecutionRequest` (inherited by `CortexExecRequestPayload`).
- `services/orion-cortex-orch/app/orchestrator.py`: added `effective_gpu_lease`, `effective_gateway_pool_wait_sec`, and `effective_verb_rpc_timeout_sec`; forwarded hold/seat-wait without mutating caller options.
- `services/orion-cortex-orch/app/main.py`: used `effective_verb_rpc_timeout_sec` for orch -> exec verb RPC dispatch.
- `services/orion-cortex-exec/app/exec_ctx.py`: copied typed `req.gpu_lease` and `req.gateway_pool_wait_sec` into execution context when set.
- `services/orion-cortex-exec/app/verb_adapters.py`: copied typed `payload.gpu_lease` and `payload.gateway_pool_wait_sec` into `LegacyPlanVerb` context when set.
- `services/orion-cortex-exec/app/executor.py`: forwarded `gateway_pool_wait_sec` and normalized `gpu_lease` in both `LLMGatewayService` and `MetacogDraftService` branches, extending `LLMGatewayClient.chat` RPC timeout only when a seat wait is present.
- `services/orion-cortex-exec/tests/test_gpu_lease_forwarding.py`: added tests for seat-wait forwarding, RPC timeout extension, invalid/omitted/capped values, and typed `CortexExecRequestPayload` flow.
- `services/orion-cortex-orch/tests/test_gpu_lease_and_seat_wait_passthrough.py`: added unit tests and an end-to-end contract test from `CortexClientRequest` through orch, JSON wire, exec, and gateway parsers.
- `orion/exploration/call_budget.py`: implemented pure (`InMemoryCallBudget`, `evaluate_snapshot`, `check_reservation_refusal`, `is_denver_daytime`) and Postgres-backed (`PostgresCallBudget`) shared model-call counter.
- `orion/exploration/tests/test_call_budget.py`: added deterministic tests covering all spec limits, DST boundaries, reserve/consume/refund, planned batches, 10 calls per GPU hold, fake Postgres execution, and SQL migration/view/grant contracts.
- `services/orion-sql-db/manual_migration_model_call_budget_v1.sql`: additive idempotent DDL for `model_call_budget_event` and partial indexes.
- `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`: hand-applied `orion_scope.model_call_budget_event` and `orion_scope.model_call_budget_status` views + `orion_readonly` grants (waits for Juniper's approval).
- `scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql`: hand-applied incremental `orion_durable_runs` grant for `public.model_call_budget_event` (waits for Juniper's approval).
- `config/integration/postgres_table_writers.yaml`: registered `public.model_call_budget_event` under `orion-durable-runs`.
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: regenerated via `orion.postgres.role_sql.render_role_sql` to match the updated registry.
- `docs/superpowers/pr-reports/2026-12-20-step-7a-cortex-hold-and-counter.md`: this PR report.

## Schema / bus / API changes

- Added:
  - Optional fields `gpu_lease: Optional[GpuLeaseRefV1] = None` and `gateway_pool_wait_sec: Optional[float] = None` (`0 < s <= 900`) on `CortexClientRequest` (`orion/schemas/cortex/contracts.py`) and `PlanExecutionRequest` / `CortexExecRequestPayload` (`orion/schemas/cortex/schemas.py`).
  - Table `public.model_call_budget_event` (`services/orion-sql-db/manual_migration_model_call_budget_v1.sql`).
  - Views `orion_scope.model_call_budget_event` and `orion_scope.model_call_budget_status` (`scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql`).
- Removed: none.
- Renamed: none.
- Behavior changed:
  - `orion-cortex-orch` and `orion-cortex-exec` forward `gateway_pool_wait_sec` to `orion-llm-gateway` and extend their bus RPC timeouts accordingly when a seat wait is provided.
- Compatibility notes:
  - Fully backward compatible: both fields default to `None` and are omitted from gateway options and timeout math when absent. Callers sending `options["gpu_lease"]` or `options["gateway_pool_wait_sec"]` continue to work identically.

## Env/config changes

- Added keys: none in any service `.env_example` (library reads `MODEL_CALL_EXPLORATION_SHARE`, defaulting to `0`; Step 7b will wire it into service `.env_example` when callers are enabled).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` ran and exited 0 (`Keys this branch added or changed in .env_example: 0 in 0 services`).
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. .venv/bin/python -m pytest services/orion-cortex-exec/tests/test_gpu_lease_forwarding.py services/orion-cortex-exec/tests/test_caller_messages_verbatim.py -q
-> 37 passed in 0.72s

PYTHONPATH=. .venv/bin/python -m pytest services/orion-cortex-orch/tests/test_gpu_lease_and_seat_wait_passthrough.py -q
-> 5 passed in 3.66s

PYTHONPATH=. .venv/bin/python -m pytest services/orion-llm-gateway/tests/test_pool_dispatch.py services/orion-llm-gateway/tests/test_gpu_lease_attach.py -q
-> 58 passed in 4.14s

PYTHONPATH=. .venv/bin/python -m pytest orion/exploration/tests -q
-> 101 passed in 4.33s

PYTHONPATH=. .venv/bin/python -m pytest tests/test_sql_migration_drift_gate.py tests/test_agent_trace_schema_registry.py tests/test_d1_swing1_role_sql.py tests/test_sql_grant_scan.py tests/test_no_personal_terms.py -q
-> 200 passed in 97.15s

git diff --check -> exit 0
.venv/bin/python scripts/check_cortex_routing.py -> ok (24 direct model callers, all registered)
.venv/bin/python scripts/check_postgres_table_writers.py --require-base -> ok (404 tables with a writer)
.venv/bin/python scripts/check_migration_required_by.py --base origin/main -> OK (1 new migration file)
.venv/bin/python scripts/check_bus_reply_channels.py -> 17 reply-channel prefix(es) resolved, 0 uncovered
.venv/bin/python scripts/sync_local_env_from_example.py --check -> exit 0
```

## Evals run

```text
No eval harness exists for cortex-orch/cortex-exec GPU-lease pass-through or orion/exploration/call_budget.py; deterministic contract, unit, DST, and SQL-shape tests ran above. Live end-to-end GPU-hold + seat-wait verification across running containers is UNVERIFIED until deploy and live smoke.
```

## Docker/build/smoke checks

```text
Not run (no Dockerfile, dependency, compose, or boot-time config changes; live deploy and live smoke are deferred until merge and Juniper's approval).
```

## Review findings fixed

- Finding: `services/orion-cortex-exec/app/executor.py` wrote `normalize_gpu_lease_ref(...)` back into `gateway_options[GPU_LEASE_OPTION]` without popping the key if normalization returned `None`.
  - Fix: Pop `GPU_LEASE_OPTION` when `normalize_gpu_lease_ref` returns `None` so `gateway_options` never carries a `None` hold value.
  - Evidence: `services/orion-cortex-exec/app/executor.py`, verified by `test_gpu_lease_forwarding.py` (37 passed).
- Finding: `services/orion-cortex-orch/app/orchestrator.py:effective_verb_rpc_timeout_sec` used the same `+15s` margin as `orion-cortex-exec`, risking an orch/exec timeout race at the boundary of a full seat wait.
  - Fix: Increased orch's margin to `2 * POOL_WAIT_RPC_MARGIN_SEC` (`+30s`) so orch outlives exec's gateway RPC timeout (`+15s`) and returns exec's structured reply/error.
  - Evidence: `services/orion-cortex-orch/app/orchestrator.py` and `services/orion-cortex-orch/tests/test_gpu_lease_and_seat_wait_passthrough.py`.
- Finding (Orion Round 1, Q1–Q4): Documented caller `finally` refund contract in `orion/exploration/call_budget.py`, added `plan_rpc_timeout_floor_sec` in `services/orion-cortex-orch/app/orchestrator.py` (`ca85f7ef57`), and opened follow-up issues #5570 (Step 7b stale-reservation sweeper), #5571 (`exploration_share_effective` in view), and #5572 (live GPU-hold + seat-wait smoke).
- Finding (Orion Round 2, Q1–Q3):
  - Fix: Added structured `model_call_budget_refused` INFO logging on every `reserve_call`, `reserve_planned_calls`, and `claim_hourly_slot` refusal in `orion/exploration/call_budget.py` (and noted counted-not-carded view refusal counts on issue #5571); upgraded `plan_rpc_timeout_floor_sec` in `services/orion-cortex-orch/app/orchestrator.py` to sum sequential per-step budgets across multi-step plans; filed issue #5575 to track post-merge SQL apply and `GRANT_FILES` registration.
  - Evidence: `test_refusals_emit_structured_log_line` (`orion/exploration/tests/test_call_budget.py`) and `test_orch_plan_floor_sums_multi_step_budgets_under_seat_wait` (`services/orion-cortex-orch/tests/test_gpu_lease_and_seat_wait_passthrough.py`).
- Finding (Orion Round 3, Q1–Q3):
  - Fix: Aligned `orion/exploration/call_budget.py`'s docstring with `manual_migration_model_call_budget_v1.sql` (authoritative boundary: reached a model vs pre-model failure) and added `gateway_outcome_reached_model()` classifying `gpu_pool_unavailable` (`deadline`/`shed`) and `resource_lease_rejected` as pre-model refunds vs `timeout` (`caller_budget_exhausted`), `gpu_pool_recalled`, and completions as consumed; updated `plan_rpc_timeout_floor_sec` so held plans (`gpu_lease` set) budget `seat_wait` once rather than per LLM step; added live Postgres SQL rollback-smoke check to issue #5575 and bus timeout log-line verification to issue #5572.
  - Evidence: `test_gateway_outcome_reached_model_classifies_pre_model_vs_post_grant_errors` (`orion/exploration/tests/test_call_budget.py`) and held-plan assertion in `test_orch_plan_floor_sums_multi_step_budgets_under_seat_wait` (`services/orion-cortex-orch/tests/test_gpu_lease_and_seat_wait_passthrough.py`).

## Restart required

After merge and Juniper's explicit approval, apply the SQL migration and grants in order before Step 7b callers use the counter, and rebuild/restart `orion-cortex-orch` and `orion-cortex-exec` from the clean primary `main` checkout:

```bash
# 1. Apply additive table migration (requires Juniper's yes):
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < services/orion-sql-db/manual_migration_model_call_budget_v1.sql

# 2. Apply incremental durable-runs grant (requires Juniper's yes):
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < scripts/sql/2026-12-20_grant_orion_durable_runs_model_call_budget.sql

# 3. Apply orion_readonly views & grants via wrapper (requires Juniper's yes, from origin/main):
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql

# 4. Rebuild and restart cortex-orch and cortex-exec from clean primary main checkout:
scripts/safe_docker_build.sh orion-cortex-orch up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
```

## Risks / concerns

- Severity: medium
  - Concern: Live end-to-end GPU-hold attach and seat-wait survival through `orion-cortex-orch` -> `orion-cortex-exec` -> `orion-llm-gateway` is `UNVERIFIED` against live containers until deploy; per the design spec, `MODEL_CALL_EXPLORATION_SHARE` must stay `0` until a live smoke confirms both survive intact.
  - Mitigation: Default `MODEL_CALL_EXPLORATION_SHARE` is `0`, unit and cross-service contract tests cover the full serialization and parser path, and Step 7b cannot enable exploration calls until live smoke passes.
- Severity: low
  - Concern: `scripts/sql/2026-12-20_grant_orion_readonly_model_call_budget.sql` is intentionally NOT added to `scripts/check_orion_readonly_blind_live.py`'s `GRANT_FILES` yet so deploys do not fail `grant_missing` before Juniper approves and applies it.
  - Mitigation: Once Juniper applies the grant file, add it to `GRANT_FILES` in a follow-up commit (same pattern as `scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql`).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5552
