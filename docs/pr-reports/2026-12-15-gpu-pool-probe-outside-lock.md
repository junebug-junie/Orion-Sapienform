# A machine that is off no longer slows every GPU call

## Why this exists

The GPU pool is the service that hands out turns on the graphics cards. Every 15 seconds it asks each model server "are you up?". It asked them one after another, and nobody could get or keep a turn while it waited. When hecate was off, that question took 3 seconds to fail, so every call waited up to 3 seconds each time.

On 2026-12-15 hecate was off until about 16:54 UTC, and again from about 17:26 to 17:54. In those times 489 rounds blocked everyone for 3 seconds, about 197 an hour. With hecate on, no round did. Calls still waited then, for another reason: see "What this does not do".

## The broader arc

Rest mode lets Juniper shut circe or hecate down without Orion treating it as a failure. A machine that rests should cost Orion nothing but that machine.

## What came before

- PR #5116 built rest mode. The pool then knew hecate was resting, but still waited on it.

## Related tickets

- Issue #4267 is this fault. It stays open until the live numbers below are in.

## What this changes

A machine that is off, marked as resting or not, no longer delays calls to the machines that are on.

## What this does not do

- It does not stop asking resting machines. A resting machine that still answers keeps serving until it is shut down.
- It does not fix the other cause of slow calls: the pool also holds the lock while it writes to its database. In the hour after hecate came back, 716 "I'm still here" calls waited 500 ms or more because of that. It is issue #5195.
- It is not verified on the running pool. It needs a deploy, then a day with hecate off.

## Summary

- The pool asks every model server at once, before it takes the lock that all calls share. It takes the lock only to store the answers.
- The read of the rest record moved out of the lock too. It can take 1 second when Redis is slow.
- Calls can now finish while the question is out, so an answer can be older than what just happened. One case matters: a card that just failed could be declared healthy from an answer given before the failure. The pool now ignores answers asked for before the failure.

## Files changed

- `services/orion-gpu-pool/app/runtime.py`: the change
- `services/orion-gpu-pool/tests/test_probe_outside_lock.py`: new tests
- `services/orion-gpu-pool/README.md`: what the tick does now

## Schema / bus / API / env changes

None. The `probe` entry is gone from the `phases` of the `gpu_pool_slow_lock op=tick` log line, because the lock is no longer held then.

## Tests run

- `pytest services/orion-gpu-pool/tests`: 255 passed, 15 skipped (no Postgres here)
- `pytest orion/gpu_pool/tests`: 830 passed
- Run against the old code before the review, the lock test and the fault test failed, as they should. Each "ignore older answers" test also fails when its part of the check is taken out. One new test only protects behaviour that was already right.

- `agent-deep` on hecate answered its three questions in 36 ms or less in all 40 tries, 32 of them while it was generating text

## Before the change

| UTC, 2026-12-15 | hecate | rounds that held the lock 2.9 s or more |
|---|---|---|
| 14:50 to 15:00 | off, not marked | 32 |
| 15:00 to 16:00 | off, not marked | 196 |
| 16:00 to 16:52 | off, not marked | 171 |
| 16:53 to 17:25 | on | 0 |
| 17:26 to 17:54 | off, marked as resting | 90 |
| 17:54 to 19:38 | on | 0 |

Total 489, about 197 an hour while hecate was off. Each one shows a `probe` time above 3,000 ms. The log does not name a machine, but two other records say when hecate came back: its first hardware reading that afternoon was at 16:54:08, and the pool confirmed `agent-deep` at 16:56:57 (`orion_biometrics_summary`, `gpu_pool_events`).

To count after the deploy: `docker logs -t orion-athena-gpu-pool 2>&1 | grep "gpu_pool_slow_lock op=tick"`, then the lines with `held_ms` of 2900 or more.

## Evals run

- `python services/orion-gpu-pool/evals/run_pool_day_eval.py`: PASS

## Review findings fixed

- Finding: when the same card fails twice, the check compared against the first failure, so an answer from between the two could still free a broken card. The old code had this fault too.
  - Fix: compare against the time of the current failure.
  - Evidence: `test_a_second_fault_is_not_cleared_by_a_probe_asked_between_the_two`
- Finding: nothing tested that a slow read of the rest record no longer blocks calls.
  - Fix: `test_lease_calls_do_not_wait_for_a_slow_rest_record`
  - Evidence: it passes; the whole suite passes
- Finding: the note at the top of `runtime.py` still said the whole tick runs under the lock.
  - Fix: reworded.
  - Evidence: the diff
- Finding (Orion): a failed card restored without an end time skipped the check for older answers.
  - Fix: fall back to the alert clock, which a restart sets to the boot time.
  - Evidence: `test_a_restored_fault_with_no_end_time_is_not_cleared_by_an_older_probe`
- Finding (Orion): nothing limited one whole question. A server that answers very slowly, a little at a time, could stop the pool's round for ever.
  - Fix: a limit for one server, then it counts as down. It follows `GPU_POOL_PROBE_TIMEOUT_SEC`: three requests plus 1 second, so 10 seconds today.
  - Evidence: `test_a_port_that_never_finishes_answering_cannot_stop_the_tick`

## Restart required

orion-gpu-pool, from the clean primary `main` checkout: `scripts/safe_docker_build.sh orion-gpu-pool up -d --build`. Ask Juniper first.

## Risks / concerns

- Severity: low. While a machine is off, the pool's own round still takes 3 seconds when it asks, so timeouts and swaps can act up to 3 seconds late. That was already so.
- Live proof owed on issue #4267, with hecate off: how often the pool's round holds the lock for 2.9 s or more (`gpu_pool_slow_lock op=tick`, `held_ms`). It must be near 0. The numbers before the change are in "Before the change" below.
- Waiting as a whole is judged on issue #5195. Since 14:50 UTC today, 2,047 of 13,113 heartbeats (15.6%) waited 500 ms or more, and this change alone may not bring that under 10%.
- Issues opened: issue #5195. Issues closed: none.
