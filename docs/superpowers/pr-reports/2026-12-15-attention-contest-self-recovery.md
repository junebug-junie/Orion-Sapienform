## Why this exists

Orion's attention contest stopped for 41 hours and nothing said so. The contest picks what Orion attends to. One call inside it never returned, so the loop waited forever. The loop that spreads and fades activation in the graph stopped at the same moment.

## The broader arc

The design is "the attention winner steers what Orion does next" (PR #5104, not merged yet). This is its first patch: the contest must stay alive before anything can depend on its winner. Patches 2 and 3 are not approved and are not here.

## What came before

PR #1198 added the history log that showed the stop. PR #3369 measured what the contest is good for. This patch keeps that contest running.

## Related tickets

The attention log stopped on 2026-12-10 while the contest was switched on (issue #5004). This stays open until the running service shows the fix. A win for someone arriving in the room never starts the camera look (issue #5119). It was found on the way and is not fixed here.

## What this changes

If a call hangs, the loop gives up on it, logs where it hung, and runs the next round. A round that wakes up late starts no new write. If a loop produces nothing for about 30 minutes (contest) or 60 minutes (dynamics), `/health` turns degraded and Juniper gets an alert card.

## What this does not do

It does not say what hung on 2026-12-10; nothing saved that. The next hang will name itself. It does not change how a winner is picked. It is not deployed, so recovery is UNVERIFIED on the running system. A round whose graph read failed no longer writes a history row, so it shows as a gap. The single current row is still updated from the old copy, and a read that skipped many edges still looks clean (issue #5128). The loops still cannot recover if the whole process freezes.

## Summary

- One FalkorDB read gives up after 30 s and one connect after 5 s. Before, there was no limit, and a hung read held a lock both loops need.
- A whole contest round is abandoned after 900 s and a dynamics round after 1800 s. After three hung rounds, new ones wait.
- A loop that exits while the service is up starts again after 5 s.
- An abandoned round checks before it counts a win, saves a row, queues a message, or writes a graph node. The stored contest row never goes back to an older one, and a skipped older write is logged.
- Each of the three publishes after a contest round has its own time limit and error handling.
- The time-out line carries the stack of the hung thread and of every other busy thread.
- `/health` and the health monitor report each loop's last real output, last tick time and stuck threads.
- The limit of three stuck threads is per loop for the life of the process; a loop restart does not reset it.
- Both Postgres connections made by this service's store and worker notice a server that vanished.

## Outcome moved

Failure mode: one hung call now costs at most one round, not the loop.

## Current architecture

Both loops awaited a thread with no time limit. The shared graph client had no read limit and held its snapshot lock across the read.

## Architecture touched

`orion-substrate-runtime`, and the shared `SubstrateDynamicsEngine.tick()`, which takes an optional `should_stop`.

## Files changed

- `services/orion-substrate-runtime/app/loop_guard.py`: the time limit and the restart
- `services/orion-substrate-runtime/app/worker.py`: both loops use it; checks before each write
- `services/orion-substrate-runtime/app/store.py`: Postgres connection limits; newest contest row wins
- `services/orion-substrate-runtime/app/health_monitor.py`, `app/main.py`: the stalled-loop alert and `/health` fields
- `services/orion-substrate-runtime/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: four settings
- `orion/substrate/dynamics.py`: `should_stop`, asked before each node write
- tests for these, one of them on real Postgres, and `.github/workflows/prediction-surprise-node-tests.yml` to run them

## Schema / bus / API changes

- Added: `graph_loops_ok` and `graph_loops` on `GET /health`; they count toward `ok`
- Removed: none
- Renamed: none
- Behavior changed: the single stored contest row ignores a write older than itself; a contest whose graph read failed adds no row to `substrate_attention_broadcast_log`
- Compatibility notes: `should_stop` is optional; other callers are unchanged

## Env/config changes

- Added keys: `SUBSTRATE_DYNAMICS_TICK_TIMEOUT_SEC`, `ORION_ATTENTION_BROADCAST_TICK_TIMEOUT_SEC`, `SUBSTRATE_FALKOR_SOCKET_TIMEOUT_SEC`, `SUBSTRATE_FALKOR_CONNECT_TIMEOUT_SEC`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes, `--check` passes
- skipped keys requiring operator action: none

## Tests run

```text
services/orion-substrate-runtime: pytest tests evals (without test_grammar_consumer_integration.py)
  701 passed, 6 skipped, 14 failed, 9 errors
  The first commits had the same 14 and 9, and those fail without this change too (compared by name).
test_attention_broadcast_upsert_postgres.py on a throwaway Postgres 15: passed. CI runs it too.
orion/substrate/tests + tests/test_cognitive_substrate_phase4_dynamics.py
  1451 passed, 52 skipped, 3 failed; the same 3 fail without this change.
Each fix from the review was removed in turn: its test failed every time.
```

## Evals run

```text
The service's evals ran in the first command. No eval covers a hung call; the tests do.
```

## Docker/build/smoke checks

```text
docker compose config: the four keys resolve.
Live Postgres EXPLAIN of the guarded contest upsert: accepted.
The save and the history insert ran on a throwaway Postgres 15 loaded with pg_dump --schema-only of the two live tables: passed.
psycopg2 accepts tcp_user_timeout.
No image was built: a build here could replace the image name the live service uses.
```

## Review findings fixed

A subagent reviewed the first commit and found no blocker. The second commit fixes its five findings. A second subagent review of that commit found three more, the last three below, fixed in the next commit.

- Finding: an abandoned dynamics round kept writing node pressure beside the new one.
  - Fix: `should_stop` before each node write.
  - Evidence: `test_a_tick_its_caller_gave_up_on_stops_writing`
- Finding: an abandoned contest could count a win or replace a newer row.
  - Fix: checks before the win, before the save and after it; newest row wins in SQL.
  - Evidence: four `test_a_contest_abandoned_*` tests and `test_a_late_contest_row_does_not_replace_a_newer_one`
- Finding: Postgres keepalives do not run while sent data is unacknowledged.
  - Fix: `tcp_user_timeout` of 60 s on both connections.
  - Evidence: `test_both_postgres_engines_notice_a_vanished_server`
- Finding: no test covered the publish limits or the flag set on cancel.
  - Fix: tests added.
  - Evidence: `test_an_intent_publish_that_never_returns_does_not_stop_dynamics`, `test_cancelling_a_tick_tells_the_thread_it_was_abandoned`
- Finding: one hung publish skipped the other two.
  - Fix: each is handled on its own.
  - Evidence: `test_one_publish_that_never_returns_costs_only_itself`
- Finding: an abandoned contest could still store the self-model row. That row is stamped with the current time, so Prime would read an old winner as the newest. The System One step had the same gap.
  - Fix: checks before each of those saves, before each queued message, and between the two steps.
  - Evidence: `test_a_self_model_abandoned_during_its_read_stores_and_queues_nothing`, `test_a_self_model_abandoned_during_its_save_queues_no_schema`, `test_a_contest_abandoned_during_the_self_model_skips_system_one`, `test_an_abandoned_system_one_call_stores_and_queues_nothing`
- Finding: a contest abandoned during the dwell write still wrote its history row.
  - Fix: a check between the two writes.
  - Evidence: `test_a_contest_abandoned_during_the_dwell_write_skips_the_history`
- Finding: nothing was logged when the "newest row wins" rule skipped a write. After a clock jump the row could freeze silently.
  - Fix: a `substrate_projection_older_write_skipped` warning. The row still waits for real time to catch up.
  - Evidence: `test_a_late_contest_row_does_not_replace_a_newer_one`

- Orion's first review (8 questions) led to the stack dump, the stalled-loop alert, the per-process thread limit, the real-Postgres test and the corrected "710 s" comment. A third subagent review of that commit found six gaps, all fixed:
- Finding: with FalkorDB down, the contest kept storing rows from an old graph copy and looked healthy.
  - Fix: a round whose graph read failed is not progress.
  - Evidence: `test_a_round_on_an_old_graph_copy_is_not_progress`
- Finding: 12 stack frames could show only library code.
  - Fix: 40 frames.
  - Evidence: `test_the_stack_reaches_our_own_code_below_a_deep_library_call`
- Finding: a long loop interval could raise a false alert.
  - Fix: the interval is added to the stall limit.
  - Evidence: `test_the_wait_between_ticks_is_not_a_stall`
- Finding: the outage that stalls a loop could also block the alert.
  - Fix: the loop check runs before the database checks, and the monitor has its own thread.
  - Evidence: `test_the_running_worker_alerts_on_a_stalled_graph_loop` covers the order; no test covers the thread.
- Finding: a late first history read could replace newer readings in memory.
  - Fix: an abandoned round drops what it read.
  - Evidence: `test_an_abandoned_round_writes_no_more_history`
- Finding: a late signal write could drop rows queued by a newer round.
  - Fix: it removes only the rows it wrote.
  - Evidence: `test_a_late_signal_write_keeps_rows_a_newer_round_queued`

- Orion's second review (6 questions) led to one fix:
- Finding: a FalkorDB store with no scan receipt counted as a good read, and the stores that never make a receipt said nothing about it.
  - Fix: no receipt from FalkorDB's store is not progress. Any other stored graph logs `substrate_graph_copy_age_unknown` once at start.
  - Evidence: `test_a_missing_scan_receipt_is_only_fine_for_a_store_that_never_makes_one`
- Orion's third review (4 questions) led to two changes:
- Finding: a round on an old graph copy still added a fresh-looking row to the attention history.
  - Fix: that round writes no history row and logs that it skipped it.
  - Evidence: `test_a_round_on_an_old_graph_copy_is_not_progress`
- Finding: after a stall, the stored alert did not carry its numbers as fields.
  - Fix: the card's context holds the loop, the age of its last output, the limit and the stuck threads.
  - Evidence: `test_the_running_worker_alerts_on_a_stalled_graph_loop`

A subagent reviewed these two changes and found two side effects of the gap, both only in a long FalkorDB outage. Neither is fixed here:

- A car drive could not be linked to the car session, because that link is read from the skipped row. None of the 3,108 rows of the last 7 days held a car session.
- The reverie gate can count the gap as calm. Any gap does this today (issue #5142).

## Restart required

After merge, from the clean primary `main` checkout, and only after telling Juniper:

```bash
scripts/safe_docker_build.sh orion-substrate-runtime up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a round that is slow but healthy could be abandoned. The longest normal contest gap in the week to 2026-12-15 was 436 s (limit 900 s); the longest dynamics gap was 746 s (limit 1800 s).
- Mitigation: the limits are settings, and each abandoned round is logged as `*_tick_timed_out`.
- Issues opened: issue #5119, issue #5128, issue #5137, issue #5138, issue #5139, issue #5141, issue #5142. Issues closed: none; issue #5004 closes on live evidence.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
