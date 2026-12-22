## Why this exists

When an admitted durable run in `orion-durable-runs` is killed mid-run and resumes from its saved LangGraph checkpoint after a worker restart, Postgres records zero rows with `resumed_from_node` set in `substrate_durable_run_state` across the entire retained window since 2026-09-23 (14,592 rows; the 2 earlier runs on 2026-09-07 aged out under retention). That makes it impossible to verify from Postgres whether saved runs actually survive restarts — a durability gate that Step 1a (Shadow Understanding) depends on.

## The broader arc

This closes the durability observability prerequisite (issue #5335) for Mind's Step 1a (Shadow Understanding) under PR #5329 and epic issue #5159 (Orion's persistent presence and mesh cognition).

## What came before

- PR #5329 (Whole-Mind design) established that Step 1a (Shadow Understanding) requires verifiable durable checkpoint resume traces in `substrate_durable_run_state`; during review of PR #5329, Orion spotted that `resumed_from_node` had been empty for three months and opened issue #5335.
- `orion/schemas/durable_run.py`, `orion-sql-writer`, `orion/hub/runtime_activity.py`, `services/orion-hub/scripts/hub_surface_routes.py`, and `orion/sentience_striving_program/instruments.yaml` (`runs_resumed`) already support `DurableRunStateV1(status="resumed", resumed_from_node=...)`, while `AdmissionRuntime` in `services/orion-durable-runs/app/admission_runtime.py` only published terminal `DurableRunStateV1` rows.

## Related tickets

- Addresses missing `resumed_from_node` traces in `substrate_durable_run_state` when an admitted durable run resumes after a crash or restart, issue #5335 (stays open until a live mid-run restart row is verified and pasted on issue #5335).
- Supports the Whole-Mind epic whose Step 1a durability gate depends on verifiable restart resumes, issue #5159.

## What this changes

- Admitted durable runs that resume from a saved checkpoint after a crash or restart (between steps, mid-work-node `_recover`, or uncommitted-step recovery) now record an idempotent `run.resumed` event carrying `resumed_from_node` and mirror it through the durable outbox onto `orion:durable:run:state` (`DurableRunStateV1(status="resumed", resumed_from_node=...)`), which `orion-sql-writer` persists into `substrate_durable_run_state`.
- Routine interrupt waits (`resource_wait`, `retry_wait`, `image_wait`), brand-new runs, same-process `_resume_failed` transient retries, and same-process operator `pause`/`resume` cycles do not emit spurious restart traces.
- `_publish_outbox()` now enforces per-run causal ordering on partial publish failures so a later `completed`/`failed`/`cancelled` event can never overtake an unacked `resumed` event for the same `run_id` in Hub's `RuntimeActivity`.
- Not yet verified on the running system (`UNVERIFIED` live until merge, `orion-durable-runs` restart, and a real restart resume check).

## What this does not do

- Does not change any Postgres table schema, `DurableRunStateV1` schema, or downstream consumer (`orion-sql-writer`, Hub, analytics).
- Does not change Prime's live frame or reads during attention winner test `2026-12-b`.
- Does not alter `resume_failures_since_progress()` backoff bounds (`run.resumed` is already excluded).

## Summary

- Updated `AdmissionRuntime._drive()` in `services/orion-durable-runs/app/admission_runtime.py` to detect genuine crash/restart checkpoint resumes (`worker_recovery` via `_recover`, `step_uncommitted`, or `checkpoint_restart`) and record an idempotent `run.resumed` event keyed on `f"{run_id}:resumed:{ckpt_id}"` with `resumed_from_node` in `detail`.
- Added in-memory `_local_retries` and `_local_paused_runs` guards, plus `_owed_traces` (a restart row that could not be written yet, kept with the node the dead worker was in), so same-process `_resume_failed` transient retries and operator `pause`/`resume` cycles do not emit false restart rows, while a real process restart clears them naturally.
- Updated `AdmissionRuntime._publish_outbox()` to mirror `run.resumed` events with `resumed_from_node` onto `orion:durable:run:state` as `DurableRunStateV1(status="resumed", resumed_from_node=...)` and added per-run `failed_runs` gating so a later terminal event never overtakes an unacked `resumed` event on partial publish failure.
- Added comprehensive in-memory tests in `services/orion-durable-runs/tests/test_durable_run_resume_trace.py` covering kill-between-steps, fresh/routine-interrupt non-emission (`resource_wait`, `retry_wait`, `image_wait`), real `WORK_NODES` `_recover` on both `DEFAULT_WORKFLOW` (`harness_turn` -> `as_node="retry_wait"`) and non-default (`reading.turn` `reading_turn` -> `as_node="resource_request"`) with valid hold refs, `step_uncommitted`, same-process `_resume_failed` / `pause`/`resume` suppression, and `_publish_outbox()` per-run partial-failure ordering.

## Outcome moved

- `substrate_durable_run_state` `resumed_from_node` coverage for admitted durable runs (issue #5335): moves from 0 rows on checkpoint restarts to deterministic at-least-once (PK-deduped) `status="resumed", resumed_from_node=<node>` emission for every real crash/restart resume.

## Current architecture

Before this patch, `AdmissionRuntime._publish_outbox()` only published `DurableRunStateV1` on terminal transitions (`completed`, `failed`, `cancelled`), and `_drive()` never recorded a `resumed_from_node` payload when resuming from a saved checkpoint after a crash or restart.

## Architecture touched

- `services/orion-durable-runs/app/admission_runtime.py` (`AdmissionRuntime._drive`, `_resume_failed`, `_terminal`, `_publish_outbox`, `control`).
- Bus channel (existing, unchanged schema): `orion:durable:run:state` (`DurableRunStateV1`, `status="resumed"`, `resumed_from_node`).

## Files changed

- `services/orion-durable-runs/app/admission_runtime.py`: emits idempotent `run.resumed` with `resumed_from_node` on genuine checkpoint restarts, suppresses same-process `_resume_failed` and operator `pause`/`resume` false positives, mirrors to `orion:durable:run:state`, and enforces per-run outbox ordering on partial publish failure.
- `services/orion-durable-runs/tests/test_durable_run_resume_trace.py`: 12 in-memory tests covering every resume, suppression, recovery, and outbox-ordering path.
- `services/orion-durable-runs/tests/test_durable_run_resume_trace_postgres.py`: 3 tests on the real workflow graphs, `AsyncPostgresSaver`, the real registry store and the in-process GPU pool (run in CI with a Postgres DSN).
- `services/orion-durable-runs/tests/test_dream_carry_graph.py`: pins that the real dream carry graph holds no lease at an `image_wait` interrupt.

## Schema / bus / API changes

- Added: Publishes existing `DurableRunStateV1(status="resumed", resumed_from_node=...)` onto existing `orion:durable:run:state` channel for admitted checkpoint restarts.
- Removed: None.
- Renamed: None.
- Behavior changed: Admitted runs resuming after crash/restart now emit a `resumed` row prior to their terminal row; `_publish_outbox` preserves per-run causal order when an earlier event for a `run_id` fails to publish.
- Compatibility notes: `orion-sql-writer` (`DurableRunStateSQL`, PK `entry_id`), `orion/hub/runtime_activity.py`, `hub_surface_routes.py`, `orion-actions`, and `instruments.yaml` already accept `status="resumed"` and `resumed_from_node` with no migrations required.

## Env/config changes

- Added keys: None.
- Removed keys: None.
- Renamed keys: None.
- `.env_example` updated: N/A.
- local `.env` synced: N/A.
- skipped keys requiring operator action: None.

## Tests run

Local throwaway Postgres 16, both DSNs set, branch merged with `origin/main`:

```text
cd services/orion-durable-runs && python -m pytest tests -q -p no:cacheprovider
-> 1771 passed, 1 skipped in 218s

python scripts/check_attention_test_reads.py --base origin/main
-> ok: test 2026-12-b, open=True, Prime reads 49 named things
```

## Evals run

No LLM prompt/eval harness touched (pure durable runtime state machine + outbox).

## Docker/build/smoke checks

Not yet deployed or verified on live `orion-durable-runs` (`UNVERIFIED` live until merge, restart, and a real restart resume row is observed in `substrate_durable_run_state`).

## Review findings fixed

- Finding (MAJOR-1): Same-process transient retries (`_resume_failed`) and operator `control("pause")` -> `control("resume")` could emit false `status="resumed"` rows, and `_recover` + `_resume_failed` on the same checkpoint `C_rec` could emit a second `resumed` row under a different node name.
  - Fix (retry guard replaced in round 2, see below): Added in-memory `_local_retry_ckpts` and `_local_paused_runs` guards (lazily initialized for `object.__new__` test doubles) to suppress same-process retries and operator pause/resume, and keyed `event_id` strictly on `f"{run_id}:resumed:{ckpt_id}"`.
  - Evidence: `test_same_process_resume_failed_and_operator_pause_resume_do_not_emit_fake_restart` passes all 3 cases.
- Finding (MAJOR-2): `_publish_outbox()` continued draining later events for the same `run_id` when `run.resumed` failed to publish, allowing `run.completed` to arrive before `run.resumed` and flip Hub `RuntimeActivity.active` back to `True`.
  - Fix: Added per-run `failed_runs` tracking in `_publish_outbox()` so any failed publish (on either `state_channel` or `RESOURCE_EVENT_CHANNEL`) holds subsequent events for that `run_id` until the next drain.
  - Evidence: `test_publish_outbox_preserves_per_run_order_on_partial_failure` verifies both failure modes and exact `entry_id` deduplication.
- Finding (MAJOR-3): Initial Test 3 used a non-`WORK_NODES` node (`step2`) and an incomplete hold ref without `holder`, missing `_recover`'s real `WORK_NODES` branch, `step_uncommitted`, `retry_wait`/`image_wait` wakes, and outbox failure ordering.
  - Fix: Rewrote and expanded `test_durable_run_resume_trace.py` to exercise real `WORK_NODES` graphs for both `DEFAULT_WORKFLOW` (`harness_turn` -> `as_node="retry_wait"`) and non-default (`reading.turn` `reading_turn` -> `as_node="resource_request"`) with valid hold refs, asserting `_cancel_harness` and `turn_fence == 1`, plus tests for `step_uncommitted`, `retry_wait`/`image_wait`, `_resume_failed`/`pause`/`resume`, and outbox ordering.
  - Evidence: All 7 tests in `test_durable_run_resume_trace.py` pass alongside the full `admission_runtime` unit suite.

- Finding (round 2, stand-in session): a PoolTimeout while the checkpoint names a lease made the next tick, in the same process, run `_recover` onto a new checkpoint. The retry guard compared checkpoint ids, missed, and wrote a false `worker_recovery` row. Live, about 27 such failures in 30 days sat on work nodes (`harness_step` 18, `reading_turn` 7, `harness_turn` 2).
  - Fix: the guard is keyed on the run.
  - Evidence: `test_a_pool_timeout_under_a_hold_is_not_a_restart` failed on the old code and passes now.
- Finding (round 2 code review): a failed trace write used up the one uncommitted-step recovery and failed the run; a failed write lost the dead worker's node name; reads that fail outside the `try` looked like restarts.
  - Fix: the recovery is marked tried just before the graph runs; `_owed_traces` keeps node and reason until the row is written; a new run is marked as this process's own, and the pause marker is dropped only once the trace is decided.
  - Evidence: four test cases that fail on commit `dce95608fb` and pass now.
- Finding (Orion round 2): `config["configurable"]` was indexed directly. All five reads now go through `_ckpt_id()`, which returns "" for a missing key.

## Live check before issue #5335 closes

One restart sample, then a 24 hour census (queries and pass rule are on issue #5335). `UNVERIFIED` until deployed.

## Restart required

After merge and Juniper's explicit deploy approval:

```bash
docker compose -f services/orion-durable-runs/docker-compose.yml up -d --build orion-durable-runs
```

## Risks / concerns

- Severity: Low
- Concern: Narrow crash window between `_recover`'s `aupdate_state` (clearing `lease` and rewinding to `resource_request`/`resource_wait`) and `record_event` writing `resumed_from_node=recovered_node`: if the worker dies in that sub-millisecond gap, the next boot still emits a `resumed` trace, naming `resource_request`/`resource_wait` (`reason="checkpoint_restart"`) instead of the original work node.
- Mitigation: Accepted trade-off because deadline expiry runs after `_recover` and must not emit a `resumed` row for a run that immediately fails on deadline; the restart is still recorded in `substrate_durable_run_state`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5642
