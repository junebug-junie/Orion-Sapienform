# Rest mode, Patch 1: the mesh can read "resting" instead of "failed"

## Why this exists

When circe or hecate is shut down on purpose, the mesh calls it a failure. It sends alarms, writes error notes, and counts the silence as surprise. This patch gives a planned shutdown its own status, `resting`.

## The broader arc

Orion rest mode: run Orion small on athena while circe and hecate are fully off, then wake them. The design is `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. Patch 2 adds the power-off and wake steps. Patch 3 adds a small model on athena.

## What came before

This is the first patch of the arc. It builds on the GPU pool's existing "refused on purpose" reason (`shed:`), which its readers already treat as not a failure.

## Related tickets

- A long job whose deadline passes during a rest still ends as failed. It must be fixed before Patch 2: issue #5110.
- Some screens and rows still say failed, timeout or unreachable during a rest: issue #5111.
- Two services name the wrong machine by default, so their silence could read as down: issue #5112.
- Rest mode must be proven once on a real shutdown of hecate before the power-off patch: issue #5118.

## What this changes

Hub's Operator Tools gets a Rest mode window. Juniper can mark circe or hecate as resting, or wake them. While a machine is marked and silent:

- its services read `resting`, with no alarm and no metacog error note
- work that needs it is held or refused as "resting"
- acts that made nothing because of it are not graded as misses, so they cause no surprise and no hunger
- daily jobs, memory retries, graph summaries, curiosity runs and outreach wait, and spend no attempt

Orion gets each rest and wake as an event in their own timeline.

## What this does not do

- It turns no machine off and no machine on. The wake words are not here.
- It adds no small model on athena. Chat does not answer while circe is off.
- It does not pause long-job deadlines (issue #5110).
- It is not verified on the running system.

## Summary

- One Redis record, `orion:mesh:rest_mode`. Missing, unreadable or stale means awake, so it cannot hide an alarm for long.
- orion-equilibrium-service ends a rest when the machine's heartbeats keep coming.
- The GPU pool refuses work only a resting machine could serve, as `shed:host_resting`. Retryable work keeps its place.
- The act ledger closes such acts `void`.
- 14 services read the record. The design doc says what happened to each row of the impact inventory.

## Outcome moved

A planned shutdown no longer produces false alarms, false error notes or false surprise. Shown by tests that replay a silent circe with and without the record.

## Current architecture

No mesh-wide mode existed. Each service judged silence by itself, and every one read it as a failure.

## Architecture touched

`orion/rest_mode`, `orion/schemas`, `orion/gpu_pool`, `orion/grammar/act_ledger.py`, temporal self, and the equilibrium, mesh-guardian, gpu-pool, llm-gateway (shared client), durable-runs, sql-writer, cortex-orch, prediction, actions, thought, memory-consolidation, graph-compression, embodiment and Hub services.

## Files changed

- `orion/rest_mode/`: the rules, the reader and the one way to write
- `orion/gpu_pool/scheduler.py`: rule R1, work only a resting machine could serve
- `orion/grammar/act_ledger.py`: when rest excuses an act
- `services/orion-hub/scripts/rest_mode_routes.py`, `static/js/rest-mode.js`: the window
- one small check and one test in each other service; see the diff
- `tests/test_report_promise_ledger.py`: not rest mode. The test used a fixed date that passed 28 days old on 2026-12-15, so it fails on main too and turns the Promise ledger check red. It now asks for a wider window

## Schema / bus / API changes

- Added: `RestModeStateV1`; value `resting` on service status, service transitions and `DiscoveredRoleV1.status`; temporal source `rest_transition`; Hub rest-mode routes
- Removed: none
- Renamed: none
- Behavior changed: none while no machine is marked
- Compatibility notes: deploy readers before writers (order below)

## Env/config changes

None. No `.env_example` changed.

## Tests run

```text
orion/rest_mode, orion/gpu_pool, orion/grammar, orion/self_monitor   1148 passed
orion-gpu-pool 247 passed, 15 skipped      orion-sql-writer 1643 passed, 190 skipped (throwaway Postgres)
orion-hub (touched areas) 1560 passed, 9 skipped   orion-durable-runs 1348 passed, 197 skipped
orion-llm-gateway 707 passed   orion-thought 673 passed, 31 skipped   orion-actions 316 passed
orion-memory-consolidation 282 passed, 11 skipped   orion-embodiment 197 passed   orion-graph-compression 62 passed
orion-prediction (rest, turn bets) 56 passed
orion-cortex-orch 264 passed, 34 failed: the same 34 fail on main
orion-cortex-exec: not proven. The full suite stops at collection ("Verb already registered"), on main too; this patch does not touch it.
Static CI gates: 65 of 65 passed
```

## Evals run

No separate eval. The rest-mode tests replay a silent circe with and without the record; without it the alarms return.

## Docker/build/smoke checks

Not run. No image, port or dependency changed.

## Review findings fixed

- Finding: resting hecate slowed unrelated work on circe. Fix: the refusal no longer starts a back-off for the whole priority. Evidence: `test_a_class_whose_host_rests_holds_nothing_else_back`
- Finding: a machine that is off but not marked kept work waiting until it timed out. Fix: only a machine that answers counts. Evidence: `test_an_awake_host_that_is_simply_off_does_not_keep_work_waiting`
- Finding: urgent hardware reports lost their email. Fix: still critical and emailed, with the rest as the reason. Evidence: `test_an_urgent_run_a_resting_host_cannot_start_still_alarms_and_says_why`
- Finding: two threads reading at once could read "awake". Fix: the second waits. Evidence: `test_a_second_thread_waits_for_the_read_in_flight`
- Finding: one minute of rest excused a day-long act, and unused output was still a miss. Fix: at least half the window, or rest at the close. Evidence: sql-writer act tests
- Finding: a long hecate rest silenced all joint surprise. Fix: only across a shutdown or wake, never the room group. Evidence: orion-prediction `test_rest_mode.py`
- Finding: any workflow failure during a rest read as resting. Fix: only a pool refusal does. Evidence: `test_rest_mode_workflow_notify.py`
- Finding: a run on a machine going to rest failed on its deadline. Fix: its seat is recalled and it queues again. Evidence: `test_a_run_whose_host_went_to_rest_gives_its_seat_back_and_its_own_call_says_why`
- Finding: a GPU load in progress was dropped too early. Fix: only after the machine's heartbeats stop. Evidence: orion-gpu-pool `test_rest_mode.py`
- Finding (Orion's review): work waiting to retry still failed as `deadline` during a rest. Fix: it now says the host is resting, like queued work. Evidence: `test_a_passed_deadline_names_the_rest_and_not_the_deadline`
- Finding (Orion's review): a rest whose start had dropped off the 200-change record could excuse any older act. Fix: an unknown start excuses nothing. Evidence: `test_a_rest_whose_start_was_dropped_excuses_nothing`
- Finding (Orion's review): nothing failed if the act-closing process forgot to look up rests. Fix: `test_the_process_that_closes_acts_knows_about_rest`
- Finding (Orion's review): five services' rest tests ran in no CI workflow. Fix: the Rest mode workflow runs them
- Finding (Orion's second review): nothing counted the acts a rest set aside. Fix: `GET /act/ledger` on orion-sql-writer now shows `resting_void` per kind of act. Evidence: `test_a_producer_that_made_nothing_while_the_model_host_rested_is_not_graded`
- Finding (Orion's second review): the rest wiring test only read the source. Fix: it boots the real app, and fails when the wiring line is removed
- Finding (Orion's second review): a change to only `organs.yaml` or `clocks.yaml` ran no rest timeline tests. Fix: both now start the Temporal Self workflow
- Not fixed: a llama.cpp worker on hecate would end circe's rest, because it sends a hard-coded name. It fails in the safe direction (alarms return). Tracked in issue #5112.

## Restart required

From the clean primary `main` checkout, with `scripts/safe_docker_build.sh <service> up -d --build`, in this order:

1. orion-thought, orion-hub, orion-mind, orion-prediction
2. orion-mesh-guardian, orion-sql-writer, orion-cortex-exec, orion-signal-gateway, orion-llm-gateway
3. orion-durable-runs
4. orion-equilibrium-service
5. orion-gpu-pool
6. orion-biometrics, orion-substrate-runtime, orion-field-digester, orion-cortex-orch, orion-actions, orion-memory-consolidation, orion-graph-compression, orion-embodiment

Mark no machine until all of these are running. The new values are only sent once a machine is marked, so a half-finished deploy is safe by itself. An old reader that receives `resting` drops that whole message.

**Live check after the deploy, before Patch 2.** Juniper shuts hecate down by hand and marks it in the Rest mode window. Within a few minutes hecate's services must read `resting` in `equilibrium:state`, one `rest_transition` row must exist, and no new alarm for hecate may appear. Power it back on: the record must return to `awake` by itself. Tracked in issue #5118.

## Risks / concerns

- Severity: medium
- Concern: no machine has been marked as resting on the live mesh, so the live effect is UNVERIFIED. Long jobs can still end as failed in a rest.
- Mitigation: nothing changes until someone marks a machine. Wake, or deleting the Redis key, undoes it. Issue #5110 comes before any power-off button.
- Issues opened: issue #5110, issue #5111, issue #5112, issue #5118. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5116

🤖 Generated with [Claude Code](https://claude.com/claude-code)
