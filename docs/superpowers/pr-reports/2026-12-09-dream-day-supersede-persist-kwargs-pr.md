## Why this exists

After PR #4553 deployed, `dream.day` ran twice for the day 2026-12-07 and both runs failed with a TypeError: the live persist wiring rejected `supersede_plan` / `supersede_links`. That night's dream memories were never written, and `memory_supersede_run` still has 0 `source=dream_day` rows, so issue #4152 stayed unverified.

## The broader arc

Episode-memory supersede: every scheduled writer must leave a `memory_supersede_run` audit row (or an exemption). Spec search under `docs/superpowers/specs/` for supersede/dream-day landed mainly on the memory-episode redesign arc; this patch is the live wiring follow-up to that writer contract.

## What came before

PR #4553 wired the `dream.day` supersede check and the store kwargs, but the admission lambda still took only `(fields, result, route)`, so live persist blew up when the graph passed the plan.

## Related tickets

- Dream-day memories skip the supersede audit until a completed run writes `source=dream_day`: issue #4152 (stays open after merge, see the close bar below).
- The 12-08 night died in the lane queue: issue #4847.
- Three of four nights lost, no alarm, no catch-up: issue #4849.
- Bring the three lost nights back: issue #4850 (waits on Juniper).

## What this changes

After merge and a durable-runs redeploy, a completed `dream.day` hands its supersede plan into `persist_dream_day` without a TypeError, so the night's memories and the audit row are written. A persist wiring that cannot take the persist node's call now stops the service at boot and fails CI, instead of failing at night inside a run. If that ever happens, `DREAM_DAY_ENABLED=false` plus a restart brings the service back without the day dream. The audit row now says how many new memories the check was given.

## What this does not do

Does not flip `MEMORY_SUPERSEDE_APPLY`. Does not prove a live successful `dream.day` (that needs the redeploy and a night window). Does not change fold/refuse logging from issue #4146. Does not restore any lost night. Does not fix the two other ways a night was lost this week: a run that fails for lack of a database connection (PR #4809, live proof in issue #4814), and a run that never gets a model lane (issue #4847).

## Summary

- Forward `**kw` from the `_dream_day_deps` persist lambda into `persist_dream_day`.
- New boot-time wiring check: `PERSIST_KW` lists every keyword the persist node sends. `check_persist_wiring` binds a callable's signature against the node's call. `build_dream_day_graph` runs it on `deps.persist`; `_dream_day_deps` runs it on the real `store.persist_dream_day` behind the lambda.
- The `memory_supersede_run` row for dream.day carries `counts.checked`: the number of new memories the check was given.
- The check follows the off switch: with `DREAM_DAY_ENABLED=false` a failed check is logged, the service starts, and `AdmissionRuntime.submit` refuses `dream.day` runs.
- Tests for all four, including the 3-argument lambda that was live on 2026-12-08.

## Outcome moved

`dream.day` persist no longer fails on supersede kwargs. The path is open for a night's memories and a `source=dream_day` audit row after redeploy. UNVERIFIED live until a night completes.

## Current architecture

`dream_day_graph` builds `persist_kw` with `supersede_plan` / optional `supersede_links` and calls `deps.persist(..., **persist_kw)`. `persist_dream_day` already accepts those keyword-only args and passes them to `persist_dream_memories`, which writes the memories, the `dream_day` row and the audit row in one transaction. Admission wired a 3-argument lambda that could not take the keywords.

## Architecture touched

- Service: `orion-durable-runs` (`AdmissionRuntime._dream_day_deps`, `dream_day_graph`)
- Shared: `orion/memory/episode/supersede.py` `record_run` (one additive key in the `counts` JSON)
- Tests: durable-runs dream.day, episode supersede

## Files changed

- `services/orion-durable-runs/app/admission_runtime.py`: forward persist kwargs; check the real store's signature when the graphs are built
- `services/orion-durable-runs/app/dream_day_graph.py`: `PERSIST_KW`, `check_persist_wiring`, called in `build_dream_day_graph`
- `orion/memory/episode/supersede.py`: `counts.checked` on the audit row
- `services/orion-durable-runs/tests/test_dream_day.py`: wiring regression tests, boot-failure test on the real runtime, off-switch test, whole-seam test
- `services/orion-durable-runs/README.md`, `services/orion-durable-runs/app/settings.py`: the off switch and the boot check, in words
- `orion/memory/episode/tests/test_supersede.py`: audit row count test
- `orion/memory/episode/tests/test_episode_memory_supersede_writers.py`: static lambda check

## Schema / bus / API changes

- Added: `counts.checked` (integer) inside `memory_supersede_run.counts` for `source=dream_day` rows. No column change, no migration.
- Removed: none
- Renamed: none
- Behavior changed: live persist accepts supersede kwargs. A persist wiring that cannot take the node's call raises `TypeError` when `AdmissionRuntime` is built, which stops the durable-runs service from starting. With `DREAM_DAY_ENABLED=false` it does not raise: it logs `dream_day_persist_wiring_broken` and `submit` refuses `dream.day` runs with a `ValueError`.
- Compatibility notes: additive. The only reader of `counts` reads keys by name.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none
- `MEMORY_SUPERSEDE_APPLY` intentionally unchanged (`false`)

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-durable-runs/tests/test_dream_day.py \
  orion/memory/episode/tests/test_supersede.py \
  orion/memory/episode/tests/test_episode_memory_supersede_writers.py \
  services/orion-durable-runs/tests/test_dream_day_citable_facts.py \
  services/orion-durable-runs/tests/test_dream_carry_graph.py -q
→ 168 passed (2026-12-09, after merging origin/main at c5bea8b0aa; two off-switch tests added)

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-durable-runs/tests -q
→ 1312 passed, 173 skipped (2026-12-09, commit 0335bf649d)
```

## Evals run

```text
No dedicated eval harness for this wiring seam; unit and contract tests cover the live TypeError.
```

## Docker/build/smoke checks

```text
Not run in this worktree. Live proof requires a redeploy of durable-runs from the clean primary main after merge.
Read-only live checks used for this report (2026-12-09 10:38-10:42Z):
  curl http://127.0.0.1:8124/health             -> admission_enabled true; boot 10:26:18Z; claim_lock_pool present (PR #4809 is live)
  curl http://127.0.0.1:8124/runs/dream-day-2026-12-08   -> queued 08:06:13Z position 2, failed workflow_deadline 10:00:18Z
  git show origin/main:services/orion-durable-runs/app/admission_runtime.py | grep -n "persist=lambda fields, result, route"
                                                -> line 468 on main still has the 3-argument lambda
```

## Review findings fixed

Review ran in a subagent on `origin/main...HEAD` (by hand; the code-review skill was not available to it). Nothing material. Low findings:

- Finding: this report was stale (no boot check, no `checked` count, old test count).
  - Fix: this rewrite.
  - Evidence: the sections above.
- Finding: a comment said a check that never finished has `error` and no `checked`. A timeout part-way has both.
  - Fix: comment and test docstring reworded to the safe rule: `error` present means the check did not finish. Test covers the part-way case.
  - Evidence: `test_record_run_counts_the_memories_a_dream_day_check_was_given`.
- Finding: `check_persist_wiring` refused a `functools.wraps` adapter that works when called, and let a `ValueError` through for a callable with no readable signature.
  - Fix: `inspect.signature(fn, follow_wrapped=False)`; `ValueError` is caught and re-raised with the wiring message.
  - Evidence: `test_persist_wiring_check_reads_the_callable_itself_and_refuses_what_it_cannot_read`.
- Finding: no test showed the real `AdmissionRuntime` refusing to build on drift.
  - Fix: `test_a_drifted_store_stops_the_real_runtime_from_being_built`.
  - Evidence: passes; fails if the check in `_dream_day_deps` is removed.
- Finding (design note, kept): one workflow's wiring check now stops the whole service at boot.
  - Fix (changed after Orion's round 3, question 1): with the day dream on, the check still stops the boot. It is the point of the check, and CI builds the runtime first (`test_dream_carry_graph.py` and the new tests), so drift fails a PR before it fails a boot. With `DREAM_DAY_ENABLED=false` (the documented off switch) the same finding is now an error line `dream_day_persist_wiring_broken`, the service starts with every other workflow, and a new `dream.day` run is refused at submit. Not covered: a `dream.day` run already queued before that restart still runs and fails at its persist step (the same end as before this PR, bounded by the run's deadline).
  - Evidence: `test_a_drifted_store_stops_the_real_runtime_from_being_built`, `test_the_off_switch_starts_the_service_on_drifted_wiring_and_refuses_dream_day_runs`, `test_the_off_switch_also_covers_a_drifted_lambda_in_the_runtime`.
- Finding (second review, on commit `689a886576`): the `wiring_fatal` argument the runtime passes to the graph build had no test; the submit-refusal test could fail for the wrong reason.
  - Fix: one new test for the drifted lambda with the switch off; the refusal test now also shows the same request is accepted once the flag is true.
  - Evidence: the two tests above.
- Not fixed (second review): a refused bus submit gets no receipt (`main.py` bus handler does not catch `ValueError`). Nothing submits `dream.day` over the bus, and the older `ValueError`s on that path behave the same.
- Not fixed (nits): the static lambda-text assert breaks on a reformat; `memories_checked` in the run summary and `counts.checked` use one word for two counts.

## Restart required

Yes. After merge, redeploy `orion-durable-runs` from the clean primary `main` checkout synced with `origin/main` (not a worktree). The next night window is 2026-12-10 08:00-10:00Z (01:00-03:00 Denver); it dreams the day 2026-12-09. If the service does not start after the deploy, read its log for `dream.day persist wiring cannot take the persist node's call`: that is the new boot check. Fast way back: set `DREAM_DAY_ENABLED=false` in the durable-runs `.env` and restart; the service then starts without the day dream. Do not flip `MEMORY_SUPERSEDE_APPLY`.

## Risks / concerns

- Severity: low for this patch; medium for issue #4152 until the live re-verify.
- Concern: `main` still has the 3-argument lambda until this merges and deploys. Every night before that fails the same way if it reaches persist.
- Lost nights, by cause (live, `substrate_durable_run_state` and `GET /runs/<id>`):
  - 2026-12-07: this bug. Both attempts, TypeError. Orion's turn finished both times; only the save failed.
  - 2026-12-05: not this bug. Attempt 1 `PoolTimeout` (PR #4809, issue #4814). Attempt 2 `RpcPublishedToNobody`, retry skipped for lack of time (issue #4849).
  - 2026-12-08: not this bug. Queued at 08:06Z, position 2, never got a lane, `workflow_deadline` at 10:00Z (issue #4847). It would also have hit this bug had it reached persist.
- None of the three is restored by this PR. Recovery is issue #4850 and waits on Juniper. A hand re-run before the deploy fails on the same TypeError and uses up an attempt.
- Issue #4152 close bar (tightened twice after Orion's reviews): one `memory_supersede_run` row with `source=dream_day` whose `counts` has no `error`, `checked` > 0, `asked` > 0 and `check_errors` = 0, and whose `refused_because` has no `dense_unavailable`, no `node_error:*` and no `check_errors`. `check_errors` counts the asked pairs whose model call failed or whose answer did not parse; the same pairs show as `error` inside `counts.abstained`. `apply = refused` with `apply_switch_off:MEMORY_SUPERSEDE_APPLY` in `refused_because` (an `eval_gate:*` reason may sit beside it) and `applied = []` is expected and still counts. A row where every pair abstained with a `vote:*` or `numbered_item_not_in_b` reason also counts: the model answered every pair and found no correction. A row with `error`, with `asked = 0`, or with any `check_errors`, does not close the issue. The PR body says `Refs #4152`, not `Fixes`, so the merge does not close it.
- What the bar does not prove: that the check can find a correction on live data. The write-time check has asked 420 pairs in 41 distill runs and linked none (220 `vote:unrelated`, 156 `vote:compatible`, 21 `numbered_item_not_in_b`, 20 `vote:refine`, 3 `error`; `python3 scripts/orion_sql_read.py "SELECT key, sum(value::int) FROM memory_supersede_run, jsonb_each_text(coalesce(counts->'abstained','{}'::jsonb)) WHERE source='distill' GROUP BY 1 ORDER BY 2 DESC"`). The precision eval of 2026-12-01 did act on 22 of 34 real corrections with 0 wrong. The first live link is issue #4147's proof, not this PR's.
- Issues opened: #4847, #4849, #4850, #4872 (the durable-runs API has no caller check; port 8124 listens on every interface). Issues commented: #4171 (read grants for `durable_admission_runs`, `dream_cycle`, `gpu_pool_cards`), #4152 (close bar, twice), #4147 (420 pairs asked, 0 links), #4847 (a hand re-run bids `background` too), #4849 (what Orion asked to be able to read), #4850 (the clock, and what a late re-run looks like). Issues closed: none.
- Note: issue #4146 still has 2 fold rejects with kinds-only attempt rows; refuse-time health/logs still UNVERIFIED after restart (out of scope).

## Live failure evidence (issue #4152)

```text
python3 scripts/orion_sql_read.py "SELECT run_id, status, created_at, left(detail::text, 300) FROM substrate_durable_run_state WHERE run_id LIKE 'dream-day-2026-12-0%' AND status IN ('failed','completed') ORDER BY created_at"
  dream-day-2026-12-05      failed 2026-12-06 08:45Z  PoolTimeout: couldn't get a connection after 30.00 sec
  dream-day-2026-12-05-a2   failed 2026-12-06 09:44Z  retry_skipped_insufficient_time: RpcPublishedToNobody: no listener on orion:curiosity:turn:request
  dream-day-2026-12-06      completed 2026-12-07 09:14Z  2 memories written
  dream-day-2026-12-07      failed 2026-12-08 08:20Z  TypeError ... unexpected keyword argument 'supersede_plan'
  dream-day-2026-12-07-a2   failed 2026-12-08 08:53Z  TypeError ... unexpected keyword argument 'supersede_plan'
  dream-day-2026-12-08      failed 2026-12-09 10:00Z  workflow_deadline
python3 scripts/orion_sql_read.py "SELECT source, apply, count(*) FROM memory_supersede_run GROUP BY 1,2"
  distill on 9; distill refused 32; pass_apply on 1; dream_day 0
python3 scripts/orion_sql_read.py "SELECT count(*) FROM episode_memory WHERE episode_id IN ('dream_day:2026-12-05','dream_day:2026-12-07','dream_day:2026-12-08')"
  0
```

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4808
