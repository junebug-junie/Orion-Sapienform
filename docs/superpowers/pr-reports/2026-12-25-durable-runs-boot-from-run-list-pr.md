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
- An unadmitted run started on the old code and killed by the deploy restart would not be on the new table. No such run has existed since at least 2026-09-27: every caller books through admission. See "Who uses the unadmitted path".
- Live `Application startup complete` under 15 seconds needs a restart, which needs Juniper's yes.

## Summary

- Boot no longer awaits a full checkpoint sweep. Admission starts as soon as its store is open. Unadmitted resume runs in a background task. The port can open without walking every save.
- GPU-booked unfinished work still comes from `durable_admission_runs` via `list_pending` / admission reconcile.
- Unadmitted unfinished work lives in `durable_runner_open_runs`. `start_run` inserts. Finish and abandon set `terminal`. Boot and the periodic retry read `terminal IS NULL` only, then open those checkpoint ids.
- `GET /runs/unfinished` reads that short list. It does not walk `public.checkpoints`.
- The 15k checkpoint scan is gone as the discovery method. There is no fallback walk.
- Direct Postgres write, same as `durable_admission_runs`. Boot resume cannot wait on the bus, and this service already writes its run registry that way.
- New rights for `orion_durable_runs`: SELECT, INSERT, UPDATE on `public.durable_runner_open_runs`. After merge, the pull grants those from the registry. `orion_readonly` gets named columns `run_id`, `workflow`, `started_at`, `terminal` after merge. Do not apply that grant unmerged.

- One driver per run id: a start and a pickup claim the id first. A request that lands during a pickup is kept until the pickup is done.
- A run that cannot be read or listed is refused with a `failed` event. A finished run whose mark fails is reported once and never driven again.
- Boot refuses, before any run is driven, when the list is missing or this login cannot write it. The live runner always gets the Postgres list.

## Who uses the unadmitted path

Nobody today. `DurableRunRequestV1` refuses a request without admission for every workflow except `curiosity.investigate` and `self_sense_eval`. Hub sends both with admission while `HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED=true`, which is the live value. `durable_run_workflow` is a view over the admission table, so every run it shows is admitted.

```text
python3 scripts/orion_sql_read.py "select s.workflow, count(distinct s.run_id) runs, min(s.generated_at), max(s.generated_at) from substrate_durable_run_state s left join durable_admission_runs a on a.run_id=s.run_id where a.run_id is null group by 1"
situation.update | 80 | 2026-10-07 | 2026-12-26 03:42Z      (its own writer; never resumed by this sweep)
```

The table starts at 2026-09-27 04:01Z. A run appears there after its first step, so this cannot show a run in its first minutes.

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
ORION_ADMISSION_TEST_DSN=<throwaway local Postgres 16> PYTHONPATH=<worktree> pytest services/orion-durable-runs/tests -q
2460 passed, 3 skipped, 32 warnings in 407.84s    (2026-12-26, after merging origin/main)

CI, "durable-runs — graph resume + contracts", at f903e8ce81 (the head Orion reviewed): 2428 passed, 1 skipped

python3 scripts/sync_local_env_from_example.py --check
ok

python3 scripts/check_env_template_parity.py
PASS

python3 scripts/check_postgres_table_writers.py --require-base
ok

pytest tests/test_d1_swing1_role_sql.py tests/test_sql_grant_scan.py -q
108 passed

pytest tests/test_sql_grant_scan.py tests/test_d1_swing1_role_sql.py tests/test_apply_orion_readonly_grant.py tests/test_no_personal_terms.py tests/test_blind_registry.py -q
148 passed in 125.35s (0:02:05)    (2026-12-26, after the deploy steps and the grant file header changed)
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

Second review, 2026-12-26, after Orion's questions (code review in a subagent):

- Finding: a sweep between the insert and the drive drove the run with no input, and the real start then stopped. The run was lost.
  - Fix: `DurableRunner._claims`. Evidence: `test_a_sweep_between_the_insert_and_the_drive_leaves_the_new_run_alone`
- Finding: a failed `mark_terminal` reported `completed` twice, and at the next sweep it stopped the resume of every other run.
  - Fix: `_mark_ended` and `_mark_if_ended` never raise. Evidence: `test_a_finished_run_whose_mark_fails_is_reported_once_and_never_driven_again`
- Finding: a listed run killed before its first save was driven with no input at every sweep, for hours.
  - Fix: one `abandoned` event with `never_saved`. Evidence: `test_a_listed_run_with_no_save_ends_once_with_a_receipt`
- Finding: a request that met a pickup's claim was dropped, even when that pickup ended the run.
  - Fix: `_asked_again`. Evidence: `test_a_request_that_lands_while_its_unsaved_run_is_being_ended_still_runs`
- Finding: a database outage at the first read refused the run with no event.
  - Fix: `run_state_not_read`. Evidence: `test_a_run_that_cannot_be_read_or_listed_is_refused_with_a_failed_event`

Leftover minor review notes, not material to the boot wait:

- leftover `_sweep_checkpointer` / `_sweep_saver` wiring after the walk was killed
- `SELF_DRIVEN_WORKFLOWS` is unused by the sweep; a temporal-self test still imports it
- `GET /runs/unfinished` `checkpoint_ts` is now `started_at`
- if the save after the last step fails, a run reports `completed`, then `failed`, then `completed` on the resume. This was so before this change.

## Restart required

The `git pull` on the primary checkout is the deploy. It creates the table, grants the service login, then rebuilds and restarts `orion-durable-runs` and every other service the new commits touch. So every check below comes before the pull, and the pull needs Juniper's yes.

What stops: `orion-durable-runs`, for the restart window. Long jobs pause while it restarts. Today that window is about 15 minutes because of the checkpoint walk. After this patch it should be seconds. Live proof of that is UNVERIFIED until the restart.

**1. Right before the pull: is there a run to wait for?**

```bash
curl -sS http://127.0.0.1:8124/runs/unfinished
```

- `{"threads":[]}`: go.
- Any thread listed: wait until it is gone. It ends, or the sweep abandons it when it is too old.
- An error or a 503: this means "cannot say". Wait and ask again.

This is the only wait rule. The query under "Who uses the unadmitted path" is not one: it lists history, so a finished run never leaves it. Its `situation.update` rows have their own writer and are never waited on. A `curiosity.investigate` or `self_sense_eval` row there means someone does use the unadmitted path. Then check that `HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED` is still `true` in Hub's live `.env` before the pull, and wait only if `/runs/unfinished` lists a run.

**2. After Juniper's yes: the pull.** It names what it will restart. If its rebuild of this service fails, run this one by itself:

```bash
ORION_DEPLOY_ASK="rebuild and restart orion-durable-runs so boot reads run lists instead of walking every checkpoint; that one service stops for the restart window" bash scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

**3. After it is up.** Measure process start to `Application startup complete`. Expect under 15 seconds. Confirm an interrupted GPU-booked run still continues, and `GET /runs/unfinished` still answers.

**4. Orion's read grant.** The session that does the deploy applies it, under Juniper's standing yes for merged read grants. An unattended session may not. The pull prints this file as waiting and logs `READONLY_GRANTS waiting=<n>` until it is live.

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_durable_runner_open_runs.sql
python3 scripts/orion_sql_read.py "select run_id, workflow, started_at, terminal from durable_runner_open_runs limit 5"
```

The second command reads as Orion. An answer, even with no rows, is the proof. `permission denied` means the grant is missing. `check_orion_readonly_blind_live.py --grants` cannot show that: it looks for the opposite, a live grant with no file.

**The deploy is done only when step 3 and step 4 have both been seen.** A missing read grant is not an accepted end state. Paste both outputs on the pull request. NOT RUN yet: the table does not exist before the merge.

## Risks / concerns

- Severity: medium
- Concern: an unadmitted run started on the old code and killed by the deploy restart would not be on the new table.
- Mitigation: no caller uses that path (see "Who uses the unadmitted path"). Ask `GET /runs/unfinished` right before the pull, and wait while it lists a run (step 1 under "Restart required").

- Severity: medium
- Concern: live boot under 15 seconds is UNVERIFIED until restart.
- Mitigation: tests prove boot does not open finished or admitted threads.

- Severity: low
- Concern: the sweep line no longer says how many checkpoint threads are kept.
- Mitigation: the hourly `checkpoint_prune` line (`threads=`) and `/health` (`checkpoint_prune.last.totals.threads`) still do: 15,748 at 03:26Z and 15,766 at 04:42Z on 2026-12-26.

- Severity: low
- Concern: finished checkpoint threads keep growing by roughly 430 to 670 a day. Nothing alarms on it, and no issue owns removing them. Applying prune (issue #3374) would not lower the count: it keeps one checkpoint per thread.
- Mitigation: accepted, visible only. After this change, boot and the sweep no longer read those threads, so growth costs disk and the hourly prune pass, not boot time. If disk or that pass becomes a problem, the fix is deleting finished threads, which needs Juniper's yes.

- Severity: low
- Concern: PR #5950 also touches `orion-durable-runs` `main.py`, the role file, and the writer registry. Merge order may need a keep-both merge.
- Mitigation: named here so the second merge keeps both tables.

- Severity: low
- Concern: Docker image build in this worktree failed because the worktree has no `.env`.
- Mitigation: tests cover the boot path. Build on deploy after merge.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5970
