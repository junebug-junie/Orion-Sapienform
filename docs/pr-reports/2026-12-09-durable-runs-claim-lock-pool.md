## Why this exists

Durable runs were failing with "PoolTimeout: couldn't get a connection after 30.00 sec": a run waited 30 seconds for one of durable-runs' 8 shared database connections and got none. 150 runs failed this way since 2026-12-06, 80 of them on 2026-12-08 13:00-18:00Z. 19 of those were PR review round-ups, so 11 PRs merged without an Orion review.

The cause, proven live: every run that durable-runs is driving holds one shared connection for its whole drive. The drive takes a lock (a Postgres session advisory lock, which lives as long as its connection), and the drive includes the run's model turn, often minutes long. On 2026-12-09 04:05-04:08Z, `pg_stat_activity` showed exactly one idle connection per active run, last query `pg_try_advisory_lock`, idle for 50-216 s, while `/health` listed the same 2 runs as active. During the 12-08 burst, 7-9 runs were active at once. So 7-9 of the 8 shared connections sat under locks, and every checkpoint write and store read queued behind them.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for "pool", "PoolTimeout" and "checkpoint pool". This is an operational fix to the durable-runs service.

## What came before

- PR #2128 created durable-runs with a LangGraph Postgres checkpointer.
- The connection pool replaced a single connection after a 2026-09-06 deadlock (comment in `main.py` `_open_checkpointer`). Its size stayed 8.
- PR #4268 moved the resume sweep's long listing onto its own saver lock and logged the pool's queue growth per sweep window. That showed the sweep was not the queueing source; this PR finds what was.

## Related tickets

- Nothing alarms when the durable-runs pool runs short; issue #4362. This PR adds a new `/health` block but not the alarm. The issue asks for a threshold picked from a week of the new numbers, so it stays open.
- The pool's status list keeps every failed request forever; issue #4750. Not touched.

## What this changes

- A run that is being driven no longer takes a connection away from checkpoint writes and store reads. Locks come from their own pool.
- The shared pool goes from 8 to 16 connections.
- A reading or round-up run that hits a PoolTimeout waits and retries (up to the existing cap of 2), instead of failing on the first one.
- `/health` shows the new pool as `claim_lock_pool`. In-use connections there equal the number of runs being driven now.

## What this does not do

- It does not add the alarm from issue #4362.
- Not verified on the running system. It needs a deploy of orion-durable-runs.
- Workflows that did not declare their step safe to repeat (curiosity, dream, day letter, field note) still spend an attempt on a PoolTimeout, as before. Their retry path is unchanged.
- A PoolTimeout outside a step (the drive's first reads, checkpoint writes between steps) still fails as before. With locks moved off the shared pool, these should not run dry.

## Summary

- `AdmissionRuntime.claim` takes its connection from a claim-only pool (`DURABLE_RUNS_CLAIM_LOCK_POOL_MAX=32`), waiting at most `DURABLE_RUNS_CLAIM_LOCK_WAIT_SEC=5`. A full claim pool skips the run this tick; the next tick drives it.
- Shared pool max is now a setting, default 16 (`DURABLE_RUNS_CHECKPOINT_POOL_MAX`).
- `admitted_graph.listener_absence` classifies `psycopg_pool.PoolTimeout` as `pool_timeout`. `listener_wait` replays it only for workflows that declared `in_flight_resends` (reading.turn, session_roundup), under that cap and counter. `last_error` reads `pool_wait:N/M: ...`.
- `/health` `claim_lock_pool`.
- Tests, a mutation eval, README section, env keys.

## Outcome moved

The failure mode "N active runs pin N shared connections" is gone. Expected: no PoolTimeout failures during bursts of 7-9 concurrent runs. UNVERIFIED until deploy.

## Current architecture

One psycopg `AsyncConnectionPool` (max 8) in `main.py` served the LangGraph checkpointer, the resume sweep's listing, about 20 stores, and `AdmissionRuntime.claim`. `claim` kept its connection for the whole `_drive`, including `graph.astream` through the model turn. Drives are capped by `MAX_CONCURRENT_DRIVERS=4`, `MAX_CONCURRENT_SYSTEM_DRIVERS=3` and the urgent cap, so up to about 9 drives ran at once, more than the pool held.

## Architecture touched

orion-durable-runs only: `main.py` lifespan and `/health`, `admission_runtime.py` `claim`, `admitted_graph.py` `listener_absence`/`listener_wait`, settings, env, compose.

## Files changed

- `services/orion-durable-runs/app/admission_runtime.py`: `claim` uses `lock_pool` with a short wait; `lock_pool` constructor kwarg.
- `services/orion-durable-runs/app/main.py`: opens and closes the claim pool; shared pool size from settings; `/health` `claim_lock_pool`.
- `services/orion-durable-runs/app/admitted_graph.py`: `POOL_TIMEOUT` case.
- `services/orion-durable-runs/app/settings.py`, `.env_example`, `docker-compose.yml`: 3 new keys.
- `services/orion-durable-runs/README.md`: "Postgres connection pools" section.
- `services/orion-durable-runs/tests/test_pool_timeout_and_claim_lock.py`: 8 tests.
- `services/orion-durable-runs/evals/pool_claim_mutations.py`: mutation eval.
- `docs/pr-reports/2026-12-09-durable-runs-claim-lock-pool.md`: this report.

## Schema / bus / API changes

- Added: `/health` key `claim_lock_pool` (same shape as `checkpoint_pool`). `run.listener_wait` events can carry `case: "pool_timeout"`.
- Removed: none
- Renamed: none
- Behavior changed: a PoolTimeout in reading.turn or session_roundup parks and replays instead of failing.
- Compatibility notes: no bus schema change. `last_error` gains a `pool_wait:` prefix; nothing parses that prefix today (repo search for `listener_wait_in_flight` consumers found only tests).

## Env/config changes

- Added keys: `DURABLE_RUNS_CHECKPOINT_POOL_MAX=16`, `DURABLE_RUNS_CLAIM_LOCK_POOL_MAX=32`, `DURABLE_RUNS_CLAIM_LOCK_WAIT_SEC=5`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys orion-durable-runs`, `--check` ok for this HEAD)
- skipped keys requiring operator action: none

Postgres load: durable-runs can now open up to 48 connections (16 + 32), up from 8. Postgres allows 300. Juniper said more Postgres pressure is fine.

## Tests run

```text
PYTHONPATH=.:services/orion-durable-runs .venv/bin/python -m pytest services/orion-durable-runs/tests -q
  branch: 1304 passed, 173 skipped
  main:   1296 passed, 173 skipped   (the 8 new tests are the difference)
```

## Evals run

```text
.venv/bin/python services/orion-durable-runs/evals/pool_claim_mutations.py
  7/7 killed (claim on shared pool, failed claim raises, claim waits pool default,
  pool timeout unclassified, pool timeout ignores opt-in, wrong label, claim pool back to 8)
```

## Docker/build/smoke checks

```text
docker compose --env-file .env --env-file services/orion-durable-runs/.env -f services/orion-durable-runs/docker-compose.yml config
  DURABLE_RUNS_CHECKPOINT_POOL_MAX: "16" / CLAIM_LOCK_POOL_MAX: "32" / CLAIM_LOCK_WAIT_SEC: "5"
No image build: no dependency or Dockerfile change.
```

## Review findings fixed

- Finding: the `.env_example` and README text said the claim pool caps how many runs are driven. Drives are capped elsewhere (4 + 3 + urgent).
  - Fix: reworded: 32 is spare room above the driver caps.
  - Evidence: second commit.
- Finding: `yield False` sat inside `except PoolTimeout`, so a later error in the caller's body could chain to it and be read as `pool_timeout`.
  - Fix: yield after the except block.
  - Evidence: second commit; tests and mutation eval re-run, 81 passed, 7/7 killed.
- Review also scanned all 102 `async with ....connection()` blocks in durable-runs, `orion/memory` and `orion/curiosity`: none awaits anything but the database inside the block. The claim was the only long holder besides the known sweep listing.

## Restart required

```bash
# from the clean primary main checkout, after merge, with Juniper's go:
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low
- Concern: live effect UNVERIFIED. After deploy, check `/health`: `claim_lock_pool` in-use should track active runs, and `checkpoint_pool` `requests_waiting` should stay near 0 during a burst. Recheck the PoolTimeout count in `substrate_durable_run_state` after a busy afternoon.
- Mitigation: settings revert to the old size by env; the claim pool falls back to the shared pool only in tests.
- Issues opened: none. Issues closed: none. Issue #4362 stays open (alarm threshold needs a week of data).

## PR link

(filled by gh)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
