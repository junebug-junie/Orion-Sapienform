## Why this exists

Chat messages were deferred with "No GPU was free for your message (`pool_unreachable`)" even when the chat GPU was completely idle. Live logs on 2026-12-28 (`00:17`–`00:19 UTC`) showed `orion-athena-gpu-pool` holding its single runtime lock for 0.3–2.0 s per heartbeat and queuing callers for up to 16.4 s during Postgres I/O, because every heartbeat read and appended a full LangGraph checkpoint (`gpu_pool.checkpoint_*` had grown to 7.1 GB / 6.86M rows in `checkpoint_writes`), causing `orion-llm-gateway`'s 2.5–3.0 s acquire RPC to time out.

## The broader arc

This continues the GPU pool reliability and concurrency arc (`docs/superpowers/specs/2026-09-24-gpu-pool-design.md`, `docs/superpowers/specs/2026-09-30-gpu-pool-stage7-concurrency.md`), which keeps lease admission fast and deterministic under load across all GPU lanes.

## What came before

- Earlier GPU pool work separated lease checkpoints into the `gpu_pool` schema and moved role probes outside the runtime lock (issue #4267) so slow hosts could not stall lease RPCs.
- This change removes the remaining high-frequency Postgres checkpoint write inside the runtime lock: lease heartbeats.

## Related tickets

- Moving role probes outside the runtime lock removed probe-induced lease stalls, and this continues the same lock-contention work on heartbeats: issue #4267.

## What this changes

- Heartbeats in `orion-gpu-pool` now update `expires_at` and `updated_at` directly on `gpu_pool_leases` via a single indexed `UPDATE` (`store.touch_lease`) instead of reading and appending LangGraph checkpoints, stopping quadratic checkpoint growth and slashing heartbeat lock hold times.
- Hub's chat retry banner now tells Juniper "Could not reach the GPU pool for your message (...)" when the reason is `pool_unreachable` or `pool_bus_unavailable`, instead of falsely claiming no GPU was free.

## What this does not do

- Does not change `acquire`, `attach`, or `release` LangGraph checkpointing, nor does it prune existing `gpu_pool.checkpoint_*` bloat immediately (existing rows age out via the 7-day retention pruner).
- Does not change the bi-hourly `orion-readonly-blind-gate` Postgres scan schedule or fix the separate `durable_resource_events.payload` `arm` key alert.
- Not yet verified on the live running containers (requires merge and deploy).

## Summary

- Orion's review 1/3: approved the direction with 9 questions (https://github.com/junebug-junie/Orion-Sapienform/pull/6004#issuecomment-3766436281); addressed in commit 2 (status predicate + miss logging in `touch_lease`, `_sync_row` docstring + UTC normalization in `_keep_heartbeat_expiry`, `aget_state` + Postgres restart test, structured `pool_unreachable` flag on `turn_retry` from `orion/hub/chat_turn_path.py`).
- Added `Store.touch_lease(lease_id, expires_at=..., updated_at=...)` to `Store`, `MemoryStore`, and `PostgresStore` (`UPDATE gpu_pool_leases SET expires_at=%s, updated_at=%s WHERE lease_id=%s AND status IN ('granted', 'recalling') RETURNING *`).
- Updated `PoolRuntime.heartbeat()` to call `self.store.touch_lease(...)` and `self._mark_active(...)` instead of `self._resume(lease_id, {"type": "heartbeat"})`, eliminating LangGraph `aget_state`/`ainvoke` round-trips on every heartbeat.
- Added `PoolRuntime._keep_heartbeat_expiry(row, prior)` in `_resume_inner()` and `_sync_row()` so later transitions that stay `granted`/`recalling` (such as `recall`, `extend_deadline`, or boot sync) preserve the heartbeat-advanced `expires_at` instead of reverting to the grant-time expiry stored in the checkpoint.
- Updated `retryText()` in `services/orion-hub/static/js/turn-tracker.js` to distinguish `pool_unreachable` / `pool_bus_unavailable` from GPU capacity wait copy.
- Documented the change in `services/orion-gpu-pool/README.md` and added unit + Postgres store tests.

## Outcome moved

- Eliminates LangGraph checkpoint reads/writes on every lease heartbeat (46% of the 1,714 `gpu_pool_slow_lock` warnings observed in a 2-hour live window on 2026-12-28) and stops `gpu_pool.checkpoint_*` from growing per heartbeat.
- Hub chat retry copy accurately distinguishes pool unreachability from a busy GPU.

## Current architecture

- Service: `services/orion-gpu-pool`, `services/orion-hub`
- Entry points: `PoolRuntime.heartbeat` in `services/orion-gpu-pool/app/runtime.py`; `retryText` in `services/orion-hub/static/js/turn-tracker.js`
- Config path: unchanged (`config/gpu_pool.yaml`)
- Bus channels: unchanged (`orion:gpu_pool:lease:request`)
- Schema registry entries: unchanged
- Docker compose path: unchanged
- Tests: `orion/gpu_pool/tests`, `services/orion-gpu-pool/tests`, `services/orion-hub/static/js/turn-tracker.test.js`
- Evals: `services/orion-gpu-pool/evals/run_pool_day_eval.py`
- Current gap: every heartbeat resumed the LangGraph checkpoint thread under `self.lock`, bloating `gpu_pool.checkpoint_*` and stalling acquires under Postgres I/O; Hub reported `pool_unreachable` as "No GPU was free".

## Architecture touched

- `services/orion-gpu-pool/app/store.py` (`Store`, `MemoryStore`, `PostgresStore`)
- `services/orion-gpu-pool/app/runtime.py` (`PoolRuntime.heartbeat`, `_resume_inner`, `_sync_row`, `_keep_heartbeat_expiry`)
- `services/orion-hub/static/js/turn-tracker.js` (`retryText`)

## Files changed

- `services/orion-gpu-pool/app/store.py`: added `touch_lease` to `Store`, `MemoryStore`, and `PostgresStore`.
- `services/orion-gpu-pool/app/runtime.py`: bypassed LangGraph checkpointing in `heartbeat()`, preserved heartbeat-extended `expires_at` across `recall`/`extend_deadline`/`_sync_row` via `_keep_heartbeat_expiry()`.
- `services/orion-gpu-pool/README.md`: documented the direct `touch_lease` heartbeat path under "When lease RPCs are slow".
- `services/orion-gpu-pool/tests/test_runtime.py`: added tests verifying heartbeats skip LangGraph `ainvoke`, preserve `expires_at` across `recall` past grant-time TTL, and keep `expires_at=None` for operator holds.
- `services/orion-gpu-pool/tests/test_store_postgres.py`: added `PostgresStore.touch_lease` roundtrip assertions.
- `services/orion-hub/static/js/turn-tracker.js`: distinct copy for `pool_unreachable` / `pool_bus_unavailable`.
- `services/orion-hub/static/js/turn-tracker.test.js`: unit test for `pool_unreachable` and `pool_bus_unavailable` copy.
- `docs/superpowers/pr-reports/2026-12-28-gpu-pool-heartbeat-lock-pr.md`: this PR report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `heartbeat` updates `gpu_pool_leases.expires_at`/`updated_at` directly without appending a `"heartbeat"` entry to LangGraph checkpoint history.
- Compatibility notes: `orion/gpu_pool/lease_graph.py` retains the pure `("granted"|"recalling", "heartbeat")` transitions for direct callers/evals; no bus or DB migration required.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: n/a (no env keys changed)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: n/a (no `.env_example` touched)
- skipped keys requiring operator action: none

## Tests run

```text
python scripts/check_gpu_pool_config.py
-> check_gpu_pool_config: ok (6 cards, 9 roles, 20 classes, 2 launch blocks, digest d67623656b9b1040)

python -m pytest orion/gpu_pool/tests -q
-> 1050 passed in 36.84s

cd services/orion-gpu-pool && python -m pytest tests -q
-> 293 passed, 17 skipped in 24.57s

cd services/orion-gpu-pool && python -m pytest tests/test_runtime.py tests/test_holds_and_actuation.py -q
-> 81 passed in 6.03s (re-run after review fixes)

node --test services/orion-hub/static/js/turn-tracker.test.js
-> 21 passed, 0 failed

python -m pytest tests/test_no_personal_terms.py -q
-> 7 passed in 32.77s
```

## Evals run

```text
python services/orion-gpu-pool/evals/run_pool_day_eval.py
-> VERDICT: PASS (owner_starvation_sec=0.0, leases_lost=0, small_role_violations=0)
```

## Docker/build/smoke checks

- Not built or deployed on the live host (deploy happens on primary checkout after merge with Juniper's approval).

## Review findings fixed

- Finding: `PostgresStore.touch_lease` had no direct Postgres roundtrip test coverage.
  - Fix: Added `touch_lease` roundtrip and missing-lease assertions in `services/orion-gpu-pool/tests/test_store_postgres.py::test_projection_roundtrip_and_single_writer_lock`.
  - Evidence: `services/orion-gpu-pool/tests/test_store_postgres.py` updated for CI Postgres run.
- Finding: `_keep_heartbeat_expiry` did not explicitly gate on `prior.get("status") in ("granted", "recalling")`.
  - Fix: Added `prior.get("status") in ("granted", "recalling")` guard in `services/orion-gpu-pool/app/runtime.py::_keep_heartbeat_expiry` and simplified redundant ternary in `services/orion-hub/static/js/turn-tracker.js`.
  - Evidence: re-ran `test_runtime.py`, `test_holds_and_actuation.py`, and `turn-tracker.test.js`.

## Restart required

```bash
# After merge, standard git pull on primary checkout rebuilds:
# orion-gpu-pool, orion-hub
```

## Risks / concerns

- Severity: low
- Concern: Existing 7.1 GB of `gpu_pool.checkpoint_*` rows will remain until the 7-day retention pruner (`GPU_POOL_LEASE_RETENTION_HOURS=168`) ages them out.
- Mitigation: New heartbeats no longer append checkpoints, so table growth drops immediately after deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6004
