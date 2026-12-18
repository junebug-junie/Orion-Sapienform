## Why this exists

A live session at the car can last as long as a background GPU job's deadline. If the long job keeps the card, the session has to share it with work that is not the car. If the job is simply killed at that deadline, it never picks up when the session ends.

## The broader arc

The body car arc: Orion has a car body and can ask for one small move while Juniper is there. The parent plan is `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Phase 7 keeps a live car session beside talk. This patch is the GPU yield that design named and then left for later: long jobs step aside for the whole live session and come back when it ends. The live car checks and the roaming loop are still later.

## What came before

- PR #4964 made the Hub read the car's real answer to a move.
- PR #4986 decided the session is a hold beside talk, and named this yield as the next patch.
- PR #5060 shipped that hold turned on. The pool does not use the hold's 60 second quiet-blip.
- PR #5022 designed looking and talking in one session. The explore-talk switch stays off until the attended checks.

## Related tickets

- Car acts bind to `world:body`, and nothing publishes that target, so a move still does not stamp it (issue #4767). This patch does not publish it. The yield reads body state. It does not command the car.
- Orion's chat turn still cannot call the move verb (issue #4932). This patch does not add that surface.
- There is still no physical stop latch on the car (issue #4449). This patch does not touch the motors.
- No labeled camera pairs have been captured for the motion witness (issue #4744). This patch does not capture them.
- The hermes speaker has been seen and has not been heard (issue #5067). This patch does not play audio.

## What this changes

While a car session is live and the body state is fresh, background, system, and starved GPU jobs let go of their slot and are not given a new one. Chat keeps its slot, so explore-and-talk can still speak. When the session ends, the time spent waiting is added back onto the deadline, and the job can run again. A credit that misses is tried again, and the job is not failed on the old deadline in the gap. None of this is on a running container. UNVERIFIED as live behavior.

## What this does not do

- It does not start or stop a motor. Unattended drive stays locked. The battery stays not fitted.
- It does not roam. The car cannot measure a place, so APPROACH stays out.
- It does not change the attention contest, the world:body hold, or the explore-talk switch.
- It does not close issue #4767, issue #4932, issue #4449, issue #4744, or issue #5067.
- It does not recall chat, urgent, perception, operator, or a child lease.

## Summary

- The GPU pool reads `orion:physical_body:state`. A fresh live session that has not expired yields. A stale, ended, pending, or missing session does not. The 60 second attention blip is not used.
- Sheddable holds are recalled with reason `body_session` and the urgent-preempt grace, then re-queued in place. New sheddable grants wait. A spared waiter does not drain a swap seat and does not block a child.
- On the falling edge the session length is added to each sheddable lease deadline. A failed credit is retried, a lease already extended is skipped, and until the credit lands the tick still treats the session as live so a past deadline is not an unavailable.
- Durable-runs records `run.yielded`, keeps the hold, and on the next grant adds the wait to `admission.deadline_at`. While that stamp is open, the driver, the node guard, and the turn timer do not fail the run on the old deadline. A restart finds that stamp by event name.
- A hold already waiting for the car counts as the seat a waiting urgent job is owed, so that job does not load another card on top of the pause.
- `GPU_POOL_BODY_SESSION_YIELD` defaults true. False is the rollback.

## Outcome moved

Long GPU work can step aside for a live car session and resume afterward, in code, without taking the slot chat uses to speak. The live pool does not do this until `orion-gpu-pool` and `orion-durable-runs` are rebuilt from this commit.

## Current architecture

The pool is the one lease queue. Urgent preemption already recalls a sheddable hold, waits a short grace, and re-queues it in place. Rest mode refuses to fail a lease for a deadline while a host is down, and credits nothing. A car session lasts up to 15 minutes, the same length as a usual durable-run deadline, so skipping the deadline only while the session is live still fails the run on the next tick. The attention hold may keep a quiet session for 60 seconds. The pool must not.

## Architecture touched

- `orion-gpu-pool` subscribes to body state and passes `body_session` into the scheduler. It does not command the car.
- `orion-durable-runs` treats reason `body_session` as an in-place pause and credits the wait onto the admission deadline at the next grant.
- Channel `orion:physical_body:state` gains consumer `orion-gpu-pool`. No new reply field. `GpuLeaseReplyV1` stays `extra=forbid`.
- No new physiology family. `embodiment.active` does not take a GPU slot.

## Files changed

- `orion/gpu_pool/body_session.py`: the yield rule and the deadline-credit math. The channel constant is local so the pool does not import the attention scorer.
- `orion/gpu_pool/scheduler.py`: no new sheddable grant, recall holds, spare a past deadline, and do not treat a spared waiter as demand.
- `orion/gpu_pool/lease_graph.py`: `mark_yield` and `extend_deadline` keep the lease where it is. A `body_session` abort re-queues in place.
- `orion/schemas/gpu_pool.py`: reason `body_session`.
- `services/orion-gpu-pool/app/runtime.py`, `main.py`, `settings.py`: listen, credit on the falling edge, retry a missed credit. Flag default true.
- `services/orion-durable-runs/app/admission_runtime.py`, `admitted_graph.py`, `pool_hold.py`: `HoldYielded`, the stamp, and no deadline failure while the stamp is open.
- `orion/bus/channels.yaml`: `orion-gpu-pool` is a reader of body state.
- `services/orion-gpu-pool/.env_example`, `docker-compose.yml`, `README.md`: the flag and the yield section.
- `docs/superpowers/specs/2026-12-18-body-session-gpu-yield.md`: the design. The Phase 7 spike's next-patch paragraph points here.
- Tests for the rule, the lease graph, the runtime credit, the durable-run stamp, and the channel consumer.

## Schema / bus / API changes

- Added: consumer `orion-gpu-pool` on `orion:physical_body:state`. Reason string `body_session`. Lease events `mark_yield` and `extend_deadline`. Run events `run.yielded` and `run.yield_resumed`.
- Removed: none.
- Renamed: none.
- Behavior changed: while a session is live, sheddable leases are not granted and granted sheddable holds are recalled. Deadlines for those leases move when the session ends.
- Compatibility notes: no new field on `GpuLeaseReplyV1`. Old readers ignore the new reason string. Flag false is the old schedule.

## Env/config changes

- Added keys: `GPU_POOL_BODY_SESSION_YIELD` (default true).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, `services/orion-gpu-pool/.env_example`.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-gpu-pool`, and `--check` exits 0: yes. The sync added `GPU_POOL_BODY_SESSION_YIELD=true` to the primary checkout's gpu-pool `.env`. Backup: `/home/athena/.orion/env-backups/orion-gpu-pool.env.20261218T043826Z`. `--check` exited 0. It recorded a dirty-HEAD note because the example change was still uncommitted. `GPU_POOL_PG_DSN` was already diverged and was left alone.
- skipped keys requiring operator action: none. `ORION_BUS_URL` was not set.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider \
  orion/gpu_pool/tests/test_body_session_yield.py \
  orion/gpu_pool/tests/test_scheduler.py \
  orion/gpu_pool/tests/test_owner_gap_share.py \
  orion/gpu_pool/tests/test_scheduler_urgent.py \
  orion/gpu_pool/tests/test_lease_graph.py
89 passed (yield + scheduler + owner gap), then 75 passed (urgent scheduler + lease graph).

cd services/orion-durable-runs
PYTHONPATH=<worktree> pytest tests/test_body_session_yield.py tests/test_urgent_preemption.py
56 passed. After Orion's review, the same two files plus the urgent scheduler file: 67 passed (scheduler) and 57 passed (durable).

pytest services/orion-gpu-pool/tests/test_runtime.py::test_a_live_car_session_steps_a_background_hold_aside_and_credits_the_deadline \
  services/orion-gpu-pool/tests/test_runtime.py::test_a_dropped_deadline_credit_is_retried_once_and_not_applied_twice
2 passed.

Earlier in the same branch, before the review fixes:
test_physical_body_bus_catalog.py included in a 37-passed run.
scripts/check_settings_defaults.py orion-gpu-pool --example-drift OK.
```

## Evals run

```text
No eval harness covers this scheduler rule. Not run.
```

## Docker/build/smoke checks

```text
Not run. The runtime tests drive PoolRuntime and AdmissionRuntime in process.
No image was built. No container was restarted.
```

## Review findings fixed

- Finding: a yielded durable run was still failed on the old `admission.deadline_at` in the driver, the node guard, and the turn timer, before the grant that moves the deadline.
  - Fix: while the yield stamp is open, those three checks do not fail the run and the turn timer is not clamped to the old deadline. The extension stays on the grant.
  - Evidence: `services/orion-durable-runs/tests/test_body_session_yield.py` (guard, execute, and `_drive`). 56 passed with the urgent-preemption file.
- Finding: a spared diffusion waiter was still demand, so it drained `agent-gpu2` and recalled urgent and operator holds that were supposed to stay. The same waiter could block a borrowing hold's next call.
  - Fix: spared leases are left out of drain demand, out of the swap waiting list, and out of the owner-gap count. The owner-gap count uses the placement order, which already drops spared leases.
  - Evidence: `test_a_spared_diffusion_waiter_does_not_drain_the_swap_seat` and `test_a_spared_owner_call_does_not_block_the_runs_next_call`. Scheduler and owner-gap tests passed (89).
- Finding: the credit clock was cleared before the deadline extends finished, so a rejected extend was not retried and the next tick could mark the lease unavailable.
  - Fix: the clock clears only after every selected lease is extended or given up after three rejects. A retry skips a lease already extended. Until the credit lands, the tick still schedules as a live session.
  - Evidence: `test_a_dropped_deadline_credit_is_retried_once_and_not_applied_twice`. Both runtime tests passed.
- Finding: a hold already pausing for the car did not count as the seat a waiting urgent lease was owed, so that lease could load a swap seat on top of the pause.
  - Fix: a recalling or re-queued `body_session` hold, including one whose call is still on the slot, pays that debt the same way `urgent_preempt` does.
  - Evidence: `test_a_car_session_pause_is_the_seat_an_urgent_lease_is_already_owed` and `test_a_requeued_car_session_hold_keeps_its_in_flight_call_as_that_pause`. Scheduler yield and urgent tests: 67 passed.
- Finding: a grant after the session could have left `reason=body_session` on a lease that was already back on a seat, so a read of that reason could not tell waiting from running.
  - Fix: a grant writes the event's reason, and a grant carries none, so the reason becomes empty. `extend_deadline` still keeps the reason while the lease is waiting.
  - Evidence: `test_a_grant_clears_a_car_session_reason`. The flap test asserts `reason is None` after each re-grant.
- Finding: a queued child of a sheddable hold could still be marked unavailable for its own deadline during the session.
  - Fix: the deadline spare includes that child. A child whose hold is not granted is `hold_not_granted`, not `deadline`. Children are still not recalled, and a waiting child is not relabeled `body_session`.
  - Evidence: `test_a_queued_child_does_not_miss_its_deadline_during_the_session`, `test_a_child_of_a_yielded_hold_is_hold_not_granted_not_a_deadline`, and `test_a_waiting_child_keeps_its_deadline_and_is_not_relabeled`. 19 passed.
- Finding: a deadline credit on a granted lease emitted a second `granted` pool event, with a false `waited_ms` that also fed the wait hop. A credit on a recalling lease emitted a second `recalled`. A yield mark on a queued lease emitted a second `queued`.
  - Fix: `mark_yield` and `extend_deadline` emit no pool event, like a heartbeat. The lease's checkpoint history keeps them.
  - Evidence: `test_a_deadline_credit_or_yield_mark_emits_no_second_status_event` fails without the fix and passes with it. Pool service tests: 258 passed, 15 skipped. `orion/gpu_pool/tests`: 851 passed.
- Finding: after a restart the open yield was read from the newest 40 events of any kind, so a long run could lose the stamp and fail on the old deadline mid-session.
  - Fix: the read asks for `run.yielded` and `run.yield_resumed` by name.
  - Evidence: `test_an_open_yield_is_read_by_event_name_past_a_40_row_window`. Durable yield and urgent-preemption tests: 57 passed.

## Restart required

```text
No restart from this worktree.

After this merges, from clean main synced with origin/main, rebuild
orion-gpu-pool and orion-durable-runs. The pool must be on this commit
to yield, and durable-runs must be on this commit to credit the run
deadline and to not fail a yielded run on the old one. An older
durable-runs still treats body_session as a lost hold.

Do not restart until Juniper asks. The car is not commanded by this patch.
```

## Risks / concerns

- Severity: low. A pool restart mid-session starts the credit clock at the next body state. The spec allows that.
- Severity: low. A gap longer than 12 seconds ends the yield. The next fresh state starts it again, so a flapping session recalls sheddable holds again. That churn is accepted. The pool does not keep the 60 second attention blip. No attempt is spent. The call that was in flight is thrown away. `test_a_flapping_session_recalls_again_and_spends_no_attempt` pins it over two flaps.
- Severity: low. The pool adds the whole session length to every live sheddable lease, including one that appeared near the end. The spec calls that a harmless gift.
- Severity: low. After three rejected extends the pool gives up on that lease and logs `gpu_pool_body_session_credit_gave_up`. The lease can then miss its deadline. A transient reject is retried.
- Severity: low. The run-side credit is the wait until the next grant, not the session length, so a long queue after the session adds more than the session. Not capped here. Issue #5398.
- Severity: low. Live behavior is UNVERIFIED. One armed session after a rebuild Juniper asks for is issue #5399.
- Severity: low. Open pull requests had no community overlap with this work (`graphify prs --conflicts`, 2026-12-18, before this branch was pushed).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5392
