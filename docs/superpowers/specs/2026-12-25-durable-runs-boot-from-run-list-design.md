# Durable-runs boot from a run list

Status: BUILT on this branch. Architecture A. Live boot time stays UNVERIFIED until Juniper deploys.

Issue: issue #5903.

## Arsonist summary

`orion-durable-runs` stays unreachable for 8 to 17 minutes after every restart. Boot waits until it has opened every saved checkpoint thread, one by one, before the port opens. On 2026-12-25 at 21:57:34Z the process started. `Application startup complete` came at 22:12:12Z: 14 minutes 37 seconds. The sweep line said `threads: 15595, moved: 15595, not_ours: 15545, unfinished: 0, list_ms: 332`. Nothing was resumed. The listing took a third of a second. The rest was reading 15,595 heads.

`not_ours` does not mean another service wrote the thread. `_read_head` marks a thread empty-workflow when `admission` is set, or when the workflow is situation or temporal-self. Those are this service's GPU-booked saves, plus the two graphs that have their own writer.

Issue #5903 named the wait and suggested a SQL filter of unneeded threads. That is still a scan of every thread. This patch does not do that.

The fix: unfinished work is rows in a run list. Checkpoints are opened only by run id. GPU-booked runs already have that list: `durable_admission_runs` where `terminal IS NULL`. The older unadmitted path gets a small table of the same shape. Boot does not walk `public.checkpoints`.

Prune dry-run already keeps one checkpoint per finished thread. Turning prune on would not fix boot. This patch leaves prune in dry-run and does not delete finished threads.

## Current architecture

- Service: `orion-durable-runs`
- Entry points: `lifespan` in `services/orion-durable-runs/app/main.py`; `DurableRunner.resume_unfinished` and `_unfinished_threads` in `app/runner.py`; `AdmissionRuntime.reconcile` / `list_pending` in `app/admission_runtime.py` and `orion/durable_runs/registry_store.py`
- Config path: `DURABLE_RUNS_RESUME_ON_BOOT`, `DURABLE_RUNS_RESUME_SWEEP_SEC`. No new flag.
- Bus channels: unchanged. Resume is a local read of Postgres, then the existing drive path.
- Schema registry entries: none new. This is a table, not a bus payload.
- Docker compose path: `services/orion-durable-runs/docker-compose.yml`. No compose change unless a key changes. None does.
- Tests: `tests/test_curiosity_graph_resume.py`, `tests/test_run_stopped_between_writes_and_checkpoint.py`, `tests/test_resume_sweep_reads_only_what_moved.py`, `tests/test_resume_sweep_own_saver.py`, admission postgres tests
- Evals: the service has evals; none measure boot discovery. Tests are the proof for this patch.
- Current gap: `lifespan` awaits `resume_unfinished()` before serving. After restart `_sweep_heads` is empty, so `_unfinished_threads` lists every `public.checkpoints` thread and `aget_tuple`s each head. `GET /runs/unfinished` uses the same walk. Hunter and admission start only after that wait.

Live re-check, athena, 2026-12-25 (read only; no restart):

| Fact | Value |
|---|---|
| Container start | 2026-12-25T21:57:34.706Z |
| `durable_runs_resume_on_boot` | 22:12:11.147Z, resumed 0, abandoned 0 |
| Sweep | threads 15595, moved 15595, not_ours 15545, unfinished 0, list_ms 332 |
| `Application startup complete` | 22:12:12.251Z |
| Boot duration | 14 min 37.5 s |
| `GET /runs/unfinished` after boot | `{"threads":[]}` |
| `durable_admission_runs` with `terminal IS NULL` | 14 |
| Checkpoint prune | dry_run; 15596 threads; would keep one checkpoint each |

Five seconds after an earlier door-open the same day, admission resumed interrupted GPU-booked work from `durable_admission_runs`. That path already exists. Boot still waited on the checkpoint walk first.

Two resume paths today:

1. **GPU-booked.** Row in `durable_admission_runs`. `AdmissionRuntime.reconcile` reads `list_pending` (`terminal IS NULL`) and continues the run from its last save. The checkpoint sweep already skips these (`admission` set, counted as `not_ours`).
2. **Unadmitted runner path.** `start_run` seeds a checkpoint and drives curiosity / self-sense graphs that did not book a GPU. Discovery is the checkpoint walk. Live `GET /runs/unfinished` is empty, and has been empty on recent boots. The path still has to find a run that dies between two saves (issue #5801).

## Missing questions

None block the build.

1. Live boot under 15 seconds needs a restart. That needs Juniper's yes. Tests prove the discovery change. Live time stays UNVERIFIED until she deploys.
2. An unadmitted run started on the old code and killed by the deploy restart would not be on the new table. No one-time seed: a seed is the 15-minute walk again, for a path no caller has used since at least 2026-09-27 (every request books through admission). Ask `GET /runs/unfinished` right before the pull on the primary checkout, which is the deploy. Wait while it lists a run or gives an error.
3. Hunter still starts at the end of `lifespan`, because its subscriptions include situation, temporal-self, personality, presence and agenda, which are built later. Starting it earlier would drop those events. Once the checkpoint walk is gone, the rest of lifespan took about 1 second on the 21:57Z boot. Admission starts as soon as its store is open, before that remaining setup.

## Proposed schema / API changes

### Table: `public.durable_runner_open_runs`

The unadmitted path's short list. GPU-booked runs stay on `durable_admission_runs`.

| Column | Meaning |
|---|---|
| `run_id` | primary key; same id as the checkpoint thread |
| `workflow` | registered runner workflow |
| `started_at` | when `start_run` first recorded it |
| `terminal` | NULL while unfinished; `completed`, `failed`, or `abandoned` when done |

`start_run` inserts with `terminal` NULL, before the drive starts. Finish and abandon set `terminal`. Boot and the periodic retry read `terminal IS NULL` only. Then they open that run's checkpoint by id.

Direct Postgres write, same as `durable_admission_runs`. Reason: boot resume cannot wait on the bus, and this service already writes its run registry that way.

No new env key. No new bus channel. `GET /runs/unfinished` keeps its JSON shape. It reads the short list and opens those ids. It does not call a full `_unfinished_threads` walk.

### Boot order

1. Open the checkpointer and the admission store (fail if `durable_admission_runs` is missing, as today). Before that, fail if `durable_runner_open_runs` is missing or this login cannot write it.
2. Do **not** await a checkpoint sweep.
3. Start admission reconcile as soon as the store is open, so GPU-booked unfinished work resumes from `list_pending`.
4. Resume unadmitted unfinished work from `durable_runner_open_runs` in a background task, not on the lifespan wait.
5. Start hunter when its later organs exist, as today. Then yield. The port opens.

`DURABLE_RUNS_RESUME_ON_BOOT` still means "resume unfinished unadmitted runs after start". It no longer means "scan every checkpoint before serving".

### Kill

`_unfinished_threads` must not list `public.checkpoints`. `_newest_checkpoints` is not a discovery method. No fallback that walks every head when the table is empty. Kill means kill.

An interrupted run still continues from its last save: resume opens that run id and uses `pending_node`, including the gap between two saves. A run that dies between two saves is still on the list, because `start_run` inserted before the first drive.

### Grants

- `orion_durable_runs`: SELECT, INSERT, UPDATE on `durable_runner_open_runs`, via `config/integration/postgres_table_writers.yaml` and the rendered role file. The pull after merge grants the service login.
- `orion_readonly`: named columns `run_id`, `workflow`, `started_at`, `terminal`. No whole-table grant. File waits for merge. Do not apply unmerged. Standing yes applies only after merge, and only if the header allows it.

### Migration

`services/orion-sql-db/manual_migration_durable_runner_open_runs_v1.sql`

`-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs`

Additive `CREATE TABLE IF NOT EXISTS`. No GRANT in the migration. Auto-apply on pull can create the table. The service refuses to start if the table is missing, the same way admission refuses without its table.

## Files likely to touch

- `docs/superpowers/specs/2026-12-25-durable-runs-boot-from-run-list-design.md`
- `services/orion-sql-db/manual_migration_durable_runner_open_runs_v1.sql`
- `orion/durable_runs/open_run_store.py` (new)
- `services/orion-durable-runs/app/runner.py`
- `services/orion-durable-runs/app/main.py`
- `services/orion-durable-runs/README.md`
- `services/orion-durable-runs/tests/test_boot_from_run_list.py` (new)
- existing resume tests that assumed a checkpoint walk or a private `_sweep_heads`
- `config/integration/postgres_table_writers.yaml`
- `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`
- `scripts/sql/2026-12-25_grant_orion_readonly_durable_runner_open_runs.sql`
- `scripts/sql/2026-12-25_grant_orion_durable_runs_open_runs.sql` (small grant for a role that already exists)

## Non-goals

- Architecture B: keep walking checkpoints, persist heads, or SQL-filter `not_ours`.
- Turning checkpoint prune from dry-run to apply. Deleting finished threads needs a separate yes.
- Changing how an interrupted run continues from its last save.
- Dropping any unfinished GPU-booked run.
- A new flag that leaves the 15k scan in place.
- Deploy, restart, or live proof of the 15 second boot.
- Changing prune, situation, or temporal-self writers.

## Acceptance checks

- A test fails if boot `aget_tuple`s a finished or admitted thread.
- An in-flight admitted run still resumes from `durable_admission_runs` / `list_pending`.
- An unadmitted unfinished run still resumes from the short list, including a death between two saves.
- `GET /runs/unfinished` does not do a cold 15k read.
- `lifespan` does not await a full checkpoint sweep.
- No remaining caller lists every checkpoint thread to find unfinished work.
- Prune stays dry-run.
- Service tests for durable-runs pass.
- Live `Application startup complete` under 15 seconds: UNVERIFIED until deploy.

## Recommended next patch

This branch. After merge, the pull on the primary checkout is the deploy: it applies the migration if it fits the allowlist, grants the service login from the registry, and restarts what the new commits touch. Ask Juniper before the pull and name what stops. After it, apply Orion's read grant and read the table as Orion. Then measure process start to `Application startup complete`. Expect under 15 seconds. Then confirm an interrupted GPU-booked run still continues, and `GET /runs/unfinished` still answers without a checkpoint walk.

## Proposal mode

This changes a cognition loop: how unfinished durable work is found after restart.

- **Capability.** After restart, unfinished GPU-booked work is found from `durable_admission_runs`. Unfinished unadmitted work is found from `durable_runner_open_runs`. Checkpoints are opened only for those ids. The service can serve in seconds instead of waiting on every saved thread.
- **Data.** New table `durable_runner_open_runs`: run id, workflow, start time, terminal. No prompts, no checkpoint blobs. Existing checkpoint rows are not deleted. `durable_admission_runs` is unchanged.
- **Privacy.** Orion and Juniper have no privacy boundary. The new columns hold no prompt text. `durable_admission_runs.request` stays closed to `orion_readonly`.
- **Trace.** Boot log no longer waits on `durable_runs_resume_on_boot` with `threads` in the tens of thousands. Resume still logs `durable_run_resume` with `run=` and `checkpoint_missing=`. `GET /runs/unfinished` still lists unadmitted unfinished ids. Admission still resumes `terminal IS NULL` rows. Tests count `aget_tuple` calls.
- **Danger.** If `start_run` cannot insert, the run is refused with a `failed` event. The insert is before the drive, and a missing table or a missing write right fails boot. The port is open during resume, so a start and a pickup claim the run id first: one driver per id. If the first deploy happens while an unadmitted run started on old code is in flight, that run would not be on the new list. Live unfinished unadmitted count is 0 now; ask again right before the pull. GPU-booked runs are not on this table and are not affected.
- **Rollback.** Revert the commit and redeploy. The new table can stay; old code would ignore it and walk checkpoints again. Do not drop the table without a yes. Prune stays dry-run either way.

## Cortex

Finding unfinished work is a restart reflex, not a chosen act and not a model call. It does not go through cortex. Driving the resumed run is the same graph path as today, which already uses cortex where a node asks a model.
