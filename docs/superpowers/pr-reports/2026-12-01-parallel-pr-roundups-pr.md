# Run Orion's PR review round-ups in parallel

## Summary

- Hub now runs up to 3 PR review round-ups at once instead of one. The number is a new setting, `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` (default 3, one per agent GPU seat). It ships on.
- Each tick checks every round in flight on its own, so one slow or failed round never holds up the others.
- A thread in a round in flight is never picked for another round. A thread is read at most once per 15-minute bucket, as before.
- Run ids: the bucket's first round keeps `session-roundup-<bucket>`. The k-th is `session-roundup-<bucket>-r<k>`. An id that was ever used (on a thread, on a turn, or as a run in durable-runs) is never used again, so a 409 can never adopt an old run for new threads.
- A test pins Juniper's rule: the round-up's GPU hold never lands on circe gpu3 (`fast`), and lands on gpu0 (`chat`) only while gpu0 is lent.

## Outcome moved

The queue of PR threads waiting for Orion's review should drain about 2-3x faster (3 seats instead of 1). On 2026-12-01, 9 threads were waiting and message-to-reply latency was 3-5 h. UNVERIFIED until Hub is deployed (issue #4133).

## Current architecture

`services/orion-hub/scripts/session_roundup_loop.py` ran one round at a time. Each tick it polled the one round in flight (threads with status `reading`), or, if none, started this bucket's single round (run id `session-roundup-<bucket>`). A second round in the same bucket was refused (`roundup_already_ran_this_hour`). Each round is one durable run (`session_roundup.orion_turn`) asking for one agent-class GPU hold (`preferred_lane=agent`, `llm.route.agent`, priority `system`).

## Architecture touched

- Hub round-up loop: the tick, round-id choice, budget shrink, overdue check, tick-duration warning.
- Run-id contract in `orion/schemas/session_roundup_run.py`: a slot suffix and a parser. Backward compatible: slot 1 is the old id, so rounds in flight at deploy are still found.
- No bus, schema-registry, migration, or durable-runs change.

## Files changed

- `orion/schemas/session_roundup_run.py`: `session_roundup_run_id(bucket, slot=1)` and `session_roundup_bucket(run_id)`.
- `services/orion-hub/scripts/session_roundup_loop.py`: parallel rounds, per-round polling with error isolation, `_free_roundup_id` (checks store and durable-runs), `roundup_exists` also checks turns, per-round budget record, `max_concurrent`, tick summary (`rounds`, `started_rounds`, `in_flight`, `left_held`), slow-tick warning.
- `services/orion-hub/scripts/main.py`: passes the setting.
- `services/orion-hub/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: the new key and updated text.
- `orion/session_threads/core.py`: receipt text no longer says "together ... after the earlier round-up ends".
- `scripts/orion_session_thread.py`, `services/orion-durable-runs/README.md`, `docs/superpowers/specs/2026-11-15-session-threads-design.md`: docs for the new ids.
- `services/orion-hub/tests/test_session_roundup_loop.py`: new tests; three old tests updated for the new behavior.
- `services/orion-hub/tests/test_session_roundup_gpu_seats.py`: new; gpu3/gpu0 seat rule on the real pool config and scheduler.
- `services/orion-hub/tests/session_thread_fakes.py`, `test_session_pr_backfill.py`: fake `roundup_exists` matches the SQL; one test pinned to 1 round.

## Schema / bus / API changes

- Added: run id form `session-roundup-<bucket>-r<k>` (k >= 2). Fits `SessionRoundupBriefV1.roundup_id` (max 64) and the session id (`orion_<run id>`).
- Removed: none.
- Renamed: none.
- Behavior changed: several round-ups per bucket; `GET /api/debug/session-threads` `last_tick` has new keys and `max_concurrent`.
- Compatibility notes: `scripts/report_promise_ledger.py` matches only the `orion_session-roundup-` prefix, so it counts the new ids. Nothing else parses round ids.

## Env/config changes

- Added keys: `HUB_SESSION_ROUNDUP_MAX_CONCURRENT=3` (orion-hub).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`: yes, `+HUB_SESSION_ROUNDUP_MAX_CONCURRENT='3'`. The Diverged list (weather, retro keys) is pre-existing and was not touched.
- skipped keys requiring operator action: none.

## Tests run

```text
cd services/orion-hub && ORION_MEMORY_EPISODE_TEST_DATABASE_URL=<throwaway postgres:16 container> \
  pytest tests/test_session_roundup_loop.py tests/test_session_pr_backfill.py tests/test_session_threads_core.py \
         tests/test_session_thread_routes.py tests/test_session_roundup_gpu_seats.py tests/test_session_threads_js.py
256 passed   (fake store AND real SQL)

cd services/orion-hub && pytest tests -q
5374 passed, 241 skipped, 4 failed, 4 errors
  The 4 failures + 4 errors (attention_loops_ui_smoke x2, check_async_routes_not_blocking,
  fcc_model_labels_api, consult_belief_store_sql x4) fail the same way on origin/main.

pytest tests/scripts/test_orion_session_thread_hooks.py tests/test_agent_contract_docs.py   101 passed
cd services/orion-durable-runs && pytest tests/test_session_roundup_graph.py                  6 passed
python3 scripts/check_integration_seam.py   OK
python3 scripts/check_env_template_parity.py   PASS
python3 scripts/check_env_key_single_source.py   OK
git diff --check   clean
```

New regression tests:
- `test_parallel_rounds_take_disjoint_threads_and_respect_the_cap`: 4 threads, cap 3: 3 rounds, disjoint threads, 4th waits; a reading thread with a new message is not re-selected; a freed seat starts the 4th.
- `test_max_concurrent_one_keeps_rounds_serial`.
- `test_restart_resubmits_each_round_in_flight_under_its_own_id`: same ids, threads and deadline; no third run.
- `test_one_failed_round_does_not_block_the_other`: one fails, one completes, one's read raises, in one tick.
- `test_two_sizing_refusals_in_flight_cut_the_budget_once`.
- `test_a_round_id_kept_only_on_turns_or_only_in_durable_runs_is_never_reused`.
- `test_durable_runs_down_starts_no_round`.
- `test_roundup_run_ids_per_slot_parse_back_to_their_bucket`.
- `test_the_roundup_class_has_no_gpu3_role`, `test_parallel_roundup_holds_never_land_on_gpu3_and_use_gpu0_only_when_lent`.

## Evals run

```text
None. The round-up has no eval harness; the lifecycle tests above run on real SQL.
The live measure (message -> reply latency, rounds overlapping) is the verify-live issue #4133.
```

## Docker/build/smoke checks

```text
Not run: no Dockerfile, dependency or compose structure change (one env line added).
Live smoke (scripts/smoke_session_threads.py) needs the deployed Hub: part of #4133.
```

## How the GPU pool places parallel round-ups (evidence)

- The class comes from `config/gpu_pool.yaml` `routes.agent` -> class `agent`, roles `[agent, agent-gpu2, agent-deep, chat]`. The `lanes`/`one_of` lines in `families.yaml` feed only the cost/bid model; the pool does not read them.
- Seats: `agent` = circe gpu1 (1 hold), `agent-gpu2` = gpu2 (`max_holds: 2`, only while loaded), `agent-deep` = hecate (borrowed, only while both hecate cards are lent), `chat` = circe gpu0 (borrowed, only while lent). So 3 rounds land on different seats except that two may share gpu2.
- Lending is enforced in `orion/gpu_pool/scheduler.py` `_Ctx.fits()`: a class that does not own a role is refused unless every lendable card of it is `lent`. Unlending recalls the borrower (`card_unlent`). A borrowed seat is also recalled when its owner has work (Prime/Juniper chat on gpu0), with a 600 s grace.
- `fast` (gpu3) is not in the agent class, gpu3 is not lendable, and every placement path loops only over the class's roles. The new test pins this on the real config and scheduler.
- When all seats are full, an extra hold waits in the pool queue (priority, then age); the round's own deadline fails it first.
- Live (durable_resource_events, last 2 days): round-up holds landed on agent 34, agent-gpu2 12, chat 6, never fast. All 6 chat placements were after gpu0 was lent at 2026-12-01 10:48 UTC.
- Hub serves hold-admitted turns concurrently (`curiosity_investigation.py` `_turn_request_loop` spawns a task per request; only non-hold turns take the local lock).

## Review findings fixed

- Finding: an old run could be adopted for new threads if a round's id left the store (all threads released) while its run existed in durable-runs.
  - Fix: `_free_roundup_id` also asks durable-runs; an id with a run is skipped; if durable-runs cannot be asked, no round starts.
  - Evidence: `test_a_round_id_kept_only_on_turns_or_only_in_durable_runs_is_never_reused`, `test_durable_runs_down_starts_no_round`.
- Finding: a round ended at once by `_submit` (refused, nothing left) still used a seat for the tick.
  - Fix: in-flight count re-read from the store after each submit.
  - Evidence: `test_threads_that_do_not_fit_stay_held_oldest_first` (a freed seat starts the next round at once).
- Finding: per-round `left_held` lists were wrong; released threads were missed in the log.
  - Fix: one `left_held` per tick, read from the store after all rounds started; one log line.
  - Evidence: same test, `test_max_concurrent_one_keeps_rounds_serial`.
- Finding: a tick applying several rounds under one lock can run past the tick interval.
  - Fix: `session_roundup_tick_slow` warning with the duration.
  - Evidence: code; no functional change.
- Finding: the turn half of `roundup_exists` was untested.
  - Fix: new test (fails if that half is removed).
- Finding: the idle reason was dropped when a round was polled.
  - Fix: kept under `idle` in the tick summary.
- Finding: user-facing text still said one turn / one round per hour.
  - Fix: receipt text, core docstring, CLI docstring, durable-runs README, design spec. The migration file comment was left alone (deploy gate).
- Finding: settings cap 8, constructor did not.
  - Fix: constructor clamps to 1..8.

## Restart required

```bash
# After merge, from the clean primary main checkout (per docs/agent-contract/docker-deploy.md):
scripts/safe_docker_build.sh orion-hub up -d
```

## Risks / concerns

- Severity: medium
  - Concern: 3 round-ups can hold gpu1, gpu2 and lent gpu0 for about 30 min each. Other system-priority agent work (curiosity, memory_distill on gpu1, Hub Agent) waits behind them. Juniper's chat is `interactive` and goes first in the queue.
  - Mitigation: set `HUB_SESSION_ROUNDUP_MAX_CONCURRENT=2` to keep one seat free, or 1 for the old behavior. No code change needed.
- Severity: low
  - Concern: a round that fails in a bucket is retried in the next bucket in the same tick its failure is seen (before, the next tick). Strike counting is unchanged.
  - Mitigation: still at most one read per thread per bucket; 3-strike cap unchanged.
- Severity: low (UNVERIFIED)
  - Concern: the seat investigation reported 23 `metacog` grants on `fast` (gpu3) tied to round-up turns, through cortex-exec side calls, not the hold. I could not reproduce that join.
  - Mitigation: issue #4131.
- Issues opened: #4131 (round-up metacog calls on gpu3?), #4133 (verify-live). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4134
