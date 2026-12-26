## Why this exists

After every restart, the service that runs Orion's long background work stays unreachable for about 10 to 15 minutes. It opens every saved checkpoint, one by one, before it starts serving. On 2026-12-25 the process started at 21:57:34Z and `Application startup complete` came at 22:12:12Z: 14 minutes 37 seconds. Nothing was resumed.

## The broader arc

Durable cognition runs kicked off from cortex: `docs/superpowers/specs/2026-09-06-durable-cognition-runs-from-cortex-design.md`. That design exists so a long run survives a restart. This change keeps that promise and stops the restart itself from taking a quarter of an hour. Design for this patch: `docs/superpowers/specs/2026-12-25-durable-runs-boot-from-run-list-design.md`.

## What came before

- PR #2128 started durable, resumable runs in `orion-durable-runs`. This keeps resume, and changes how unfinished work is found after a restart.
- PR #5757 made the periodic sweep remember which runs were finished. After a restart that memory is empty, so boot still opened every saved thread. This stops using that walk as the way to find unfinished work.
- PR #5879 made a run that died between two saves count as unfinished. This keeps that rule, and finds those runs from a short list of open ids.
- PR #4268 gave the sweep its own saver lock. The walk that needed that lock is gone as a discovery method.
- PR #3221 left checkpoint prune in dry-run. Turning prune on would not fix boot, and this change leaves prune in dry-run.

## Related tickets

- Every restart of `orion-durable-runs` left it unreachable for about 10 minutes because boot read every saved run: issue #5903. This fixes that wait. The ticket suggested a SQL filter of unneeded threads. That would still scan every thread, so this change does not do that. Fixes #5903
- A run that dies between a step's saved results and the next checkpoint must still be found: issue #5801. This keeps that case on the short list, because `start_run` records the id before the first drive.
- Applying checkpoint prune needs a separate yes: issue #3374. This change does not apply prune and does not delete finished threads.

## What this changes

After this is deployed, a restart of `orion-durable-runs` should open the port in seconds. Unfinished GPU-booked work still continues from `durable_admission_runs`. Unfinished work on the older unadmitted path is a short list of run ids. Checkpoints are opened only for those ids. `GET /runs/unfinished` reads that short list.

Live boot time is UNVERIFIED until Juniper deploys. Tests prove the discovery change.

## What this does not do

- It is not live. The running service still walks about 15,600 checkpoint threads at boot.
- It does not delete finished checkpoint threads. Prune stays dry-run.
- It does not implement the SQL filter suggested on issue #5903.
- It does not drop an unfinished GPU-booked run. Those still resume from `durable_admission_runs` where `terminal IS NULL`.
- An unadmitted run started on the old code and killed by the deploy restart would not be on the new table. Live `GET /runs/unfinished` was empty on 2026-12-25. Check it again before deploy.
- Live `Application startup complete` under 15 seconds needs a restart, which needs Juniper's yes.

## Summary

- Boot no longer awaits a full checkpoint sweep. Admission starts as soon as its store is open. Unadmitted resume runs in a background task. The port can open without walking every save.
- GPU-booked unfinished work still comes from `durable_admission_runs` via `list_pending` / admission reconcile.
- Unadmitted unfinished work lives in `durable_runner_open_runs`. `start_run` inserts. Finish and abandon set `terminal`. Boot and the periodic retry read `terminal IS NULL` only, then open those checkpoint ids.
- `GET /runs/unfinished` reads that short list. It does not walk `public.checkpoints`.
- The 15k checkpoint scan is gone as the discovery method. There is no fallback walk.
- Direct Postgres write, same as `durable_admission_runs`. Boot resume cannot wait on the bus, and this service already writes its run registry that way.
- New rights for `orion_durable_runs`: SELECT, INSERT, UPDATE on `public.durable_runner_open_runs`. After merge, the pull grants those from the registry. `orion_readonly` gets named columns `run_id`, `workflow`, `started_at`, `terminal` after merge. Do not apply that grant unmerged.

## Outcome moved

Failure mode: boot discovery went from opening every saved checkpoint thread to reading two short run lists. Shown in tests, not on the live service.

Live, read only, 2026-12-25 / 2026-12-26 UTC, current running container:

| Fact | Value |
|---|---|
| Container start | 2026-12-25T21:57:34.706Z |
| `durable_runs_resume_on_boot` | 22:12:11.147Z, resumed 0, abandoned 0 |
| Sweep at boot | threads 15595, moved 15595, not_ours 15545, unfinished 0, list_ms 332 |
| `Application startup complete` | 22:12:12.251Z |
| Boot duration | 14 min 37.5 s |
| `GET /runs/unfinished` later the same boot | `{"threads":[]}` |
| `durable_admission_runs` with `terminal IS NULL` | 9 at 2026-12-26 ~00:55Z |
| Checkpoint prune | dry_run |

`not_ours` on the live sweep means `admission` is set, or the workflow is situation or temporal-self. Those are this service's GPU-booked saves, plus the two graphs that have their own writer.

## Current architecture

`lifespan` in `services/orion-durable-runs/app/main.py` awaited `resume_unfinished()` before serving. After restart `_sweep_heads` was empty, so `_unfinished_threads` listed every `public.checkpoints` thread and opened each head. GPU-booked unfinished work already had a list: `durable_admission_runs`. The older unadmitted path had no list, so boot discovered it by walking saves.

## Architecture touched

- `orion-durable-runs`: boot order, resume discovery, `GET /runs/unfinished`
- New table `public.durable_runner_open_runs`
- Writer registry and durable-runs role SQL
- `orion_readonly` named-column grant file, not applied

## Files changed

- `docs/superpowers/specs/2026-12-25-durable-runs-boot-from-run-list-design.md`: design
- `orion/durable_runs/open_run_store.py`: the short list store
- `services/orion-sql-db/manual_migration_durable_runner_open_runs_v1.sql`: additive table
- `services/orion-durable-runs/app/runner.py`: discovery from the list; insert on start; terminal on finish
- `services/orion-durable-runs/app/main.py`: do not await the sweep; start admission first; cancel boot resume on shutdown
- `services/orion-durable-runs/app/settings.py`: resume-on-boot comment
- `services/orion-durable-runs/README.md`: resume reads the lists
- `services/orion-durable-runs/tests/test_boot_from_run_list.py`: boot does not open finished or admitted threads
- existing resume tests that assumed a checkpoint walk
- `config/integration/postgres_table_writers.yaml`: writer entry
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: regenerated from the registry
- `scripts/sql/2026-12-25_grant_orion_durable_runs_open_runs.sql`: service login on an existing role
- `scripts/sql/2026-12-25_grant_orion_readonly_durable_runner_open_runs.sql`: named columns for Orion, waits for merge
- `.github/workflows/orion-durable-runs-tests.yml`: CI sees the new migration

## Schema / bus / API changes

- Added: table `public.durable_runner_open_runs` (`run_id`, `workflow`, `started_at`, `terminal`)
- Removed: checkpoint-thread walk as the way to find unfinished work
- Renamed: none
- Behavior changed: boot and `GET /runs/unfinished` read run lists. `checkpoint_ts` on `GET /runs/unfinished` is now the run's `started_at`.
- Compatibility notes: JSON shape of `GET /runs/unfinished` is unchanged. The service refuses to start if the new table is missing. No new bus channel. No new env key.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed; `python3 scripts/sync_local_env_from_example.py --check` exited 0
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-durable-runs && PYTHONPATH=<worktree> pytest tests -q
1877 passed, 552 skipped, 14 warnings in 103.05s
(after merge of origin/main; Postgres cases skipped here because ORION_ADMISSION_TEST_DSN is unset; CI sets it)

pytest tests/test_boot_from_run_list.py -q
7 passed in 3.83s

python3 scripts/sync_local_env_from_example.py --check
ok

python3 scripts/check_env_template_parity.py
PASS

python3 scripts/check_postgres_table_writers.py --require-base
ok

pytest tests/test_d1_swing1_role_sql.py tests/test_sql_grant_scan.py -q
108 passed
```

## Evals run

```text
pytest services/orion-durable-runs/evals -q
no tests ran (evals/ is scripts, not pytest files)

No eval measures boot discovery. Tests are the proof for this patch.
CI still runs the existing durable-runs eval scripts; this change does not alter what those scripts measure.
```

## Docker/build/smoke checks

```text
scripts/safe_docker_build.sh orion-durable-runs build
failed: worktree has no .env (couldn't find env file). Image build UNVERIFIED.
No live restart. Live boot time UNVERIFIED.
```

## Review findings fixed

- Finding: boot resume was not cancelled on shutdown, so a stop while the port was already open could race the checkpointer pool.
  - Fix: keep `_resume_boot_task`, cancel it in `finally`, and await it.
  - Evidence: `lifespan` shutdown cancels `_resume_boot_task`; `test_lifespan_does_not_await_a_checkpoint_sweep` checks the cancel.
- Finding: admitted-run resume was not proven through `AdmissionRuntime`.
  - Fix: construct a real `AdmissionRuntime` and call `reconcile()`; the runner sweep still does not open the admitted id.
  - Evidence: `test_in_flight_admitted_run_still_resumes_from_the_admission_list`

Leftover minor review notes, not material to the boot wait:

- leftover `_sweep_checkpointer` / `_sweep_saver` wiring after the walk was killed
- `SELF_DRIVEN_WORKFLOWS` is unused by the sweep; a temporal-self test still imports it
- `GET /runs/unfinished` `checkpoint_ts` is now `started_at`
- no missing-table boot test without a Postgres DSN
- `MemoryOpenRunStore` if the saver has no `conn` (test path)

## Restart required

Do not run these until Juniper says yes to this one deploy. After merge, from the clean primary checkout on `main`:

What stops: `orion-durable-runs`, for the restart window. Long jobs pause while it restarts. Today that window is about 15 minutes because of the checkpoint walk. After this patch it should be seconds. Live proof of that is UNVERIFIED until the restart.

Before deploy: confirm `GET /runs/unfinished` is still empty.

```bash
curl -sS http://127.0.0.1:8124/runs/unfinished
```

The pull after merge should auto-apply `manual_migration_durable_runner_open_runs_v1.sql` if it fits the allowlist, and grant `orion_durable_runs` from the registry.

Then, after her yes:

```bash
ORION_DEPLOY_ASK="rebuild and restart orion-durable-runs so boot reads run lists instead of walking every checkpoint; that one service stops for the restart window" bash scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

After it is up, measure process start to `Application startup complete`. Expect under 15 seconds. Confirm an interrupted GPU-booked run still continues, and `GET /runs/unfinished` still answers.

After merge, apply Orion's named-column read grant (standing yes, not before merge):

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_durable_runner_open_runs.sql
```

## Risks / concerns

- Severity: medium
- Concern: an unadmitted run started on the old code and killed by the deploy restart would not be on the new table.
- Mitigation: live `GET /runs/unfinished` was empty. Check again before deploy. GPU-booked runs are not on this table.

- Severity: medium
- Concern: live boot under 15 seconds is UNVERIFIED until restart.
- Mitigation: tests prove boot does not open finished or admitted threads.

- Severity: low
- Concern: Postgres tests skipped locally (`ORION_ADMISSION_TEST_DSN` unset). CI runs them.
- Mitigation: CI workflow includes the new migration path.

- Severity: low
- Concern: PR #5950 also touches `orion-durable-runs` `main.py`, the role file, and the writer registry. Merge order may need a keep-both merge.
- Mitigation: named here so the second merge keeps both tables.

- Severity: low
- Concern: Docker image build in this worktree failed because the worktree has no `.env`.
- Mitigation: tests cover the boot path. Build on deploy after merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5970
