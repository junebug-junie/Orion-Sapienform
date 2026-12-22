## Why this exists

Orion's body tables say which things move together, but not which one causes the other. Only an experiment can tell: switch one thing off at random times and see what changes. Until now a person had to start each experiment by hand. This lets the prediction service start a small, approved set of them by itself.

## The broader arc

The causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`, tracked in issue #3291). It aims to measure how the parts of Orion move together, then test the best leads by experiment. This is Patch 5, the experiment step. The design for it is in that spec under "Patch 5 design".

## What came before

- PR #3209 wrote the redesign that this follows.
- PR #3282 (Patch 1) saved message traffic in 5-minute counts, so there was history to study.
- PR #3796 (Patch 2) replayed that history and decided which measures were good enough to keep.
- PR #4518 (Patch 3) built the daily table of "this leads that" pairs. This patch was meant to choose experiments from it; no pair in it starts at something Orion can switch, so the first experiment comes from the list of switches instead.
- PR #4846 (Patch 4) built the hourly body and mind number. This patch does not change it.

## Related tickets

- The tracking list for the whole redesign, whose Patch 5 line this builds in part and which stays open: issue #3291.

## What this changes

- On a morning when the rules allow it, the prediction service pauses new world pulse reads for four random 40-minute blocks out of eight, starting between 06:15 and 06:55 Denver time and ending between 11:35 and 12:15. It then compares GPU power on circe with reading on and reading held.
- Orion gets one experience per finished run, in plain words, with the result and whether the pause really worked.
- `GET /experiments/queue` shows what would run next and why, or why nothing will.

Juniper approved this on 2026-12-22: at most two experiments a day in total, behind the cabinet heat guard.

## What this does not do

- It does not pause topic building, which Juniper also approved. Topic building starts twice a day and one result would take well over a week. A pause would also have to delay the run inside topic-foundry, because a refused run is lost for that day.
- It does not touch memory consolidation or Orion's games. Juniper kept both out.
- It does not give an answer quickly. One answer within 20 W takes about 14 usable mornings (11 to 17).
- It does not use the daily table of leads to choose, because no lead there starts at something Orion can switch. It does not upgrade rows in that table either.
- It does not measure the full cost of reading. GPU power leaves out CPU, memory and fans. Held reads may catch up later, and then the result overstates a normal day.
- Nothing is deployed, and no part of this has run live.

## Summary

- New experiment queue in orion-prediction (`app/experiment_queue.py`) with a reviewed list of what it may run (`config/prediction/experiment_queue.v1.yaml`). One entry today: world pulse reading.
- The experiment runner learns a second kind of switch, `run_cap:<family>`. It holds the family's new starts during the OFF blocks.
- World pulse reading obeys the hold at both places where it starts a read. A read already running finishes.
- Each run needs one funded `prediction.experiment` bid. A deferral ends the day, also across a restart.
- The result counts only if the act ledger shows fewer reads started in the held blocks.
- A finished run becomes one `experiment_result` experience for Orion.

## Outcome moved

An approved experiment no longer needs a person to start it. How far one run can see was replayed on 1 to 21 December mornings with nothing held: about 82 W either way for one run, and within 20 W after 11, 14 and 17 runs at the 10th, 50th and 90th percentile. In that replay the 95% interval missed the true zero 2.4% of the time.

## Current architecture

orion-prediction could run a camera-focus experiment or AI Town holds, both started by an operator. World pulse reading had no way to be held. Orion's `experiment_result` experience accepted AI Town results only.

## Architecture touched

- orion-prediction: queue, runner, analysis, effect table, settings, one new read-only route.
- orion-hub: the two start gates of world pulse reading.
- orion-durable-runs: which experiment results become experiences.
- Shared: the existing Redis hold key `orion:physiology:run_cap:<family>` and its bounds file.
- Database reads: `public.grammar_acts` as orion_prediction, and `public.want_ledger` after `SET LOCAL ROLE orion_readonly`. Checked live on 2026-12-22: orion_prediction can read the first, is a member of orion_readonly, and orion_readonly can read the second. No new grant.

## Files changed

- `services/orion-prediction/app/experiment_queue.py`: chooses, bids, starts, and finishes a run a restart left without a result
- `services/orion-prediction/app/run_cap.py`: what may be held, the "did the hold work" check, pooling of runs
- `services/orion-prediction/app/experiment_runner.py`: holds a run cap in the OFF arm
- `services/orion-prediction/app/causal.py`, `effects.py`, `family_c.py`: at most two OFF blocks in a row (the test redraws under the same limit), result details, runs left out of the effect table
- `services/orion-prediction/app/store.py`, `main.py`, `settings.py`: reads, route, start and stop order
- `orion/world_pulse_read/run_cap_hold.py`, `services/orion-hub/scripts/world_pulse_read_pipeline.py`, `world_pulse_read_stage2.py`: reading obeys the hold
- `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`: accept the new result
- `config/physiology/*.yaml`, `config/prediction/*.yaml`, `config/integration/postgres_table_writers.yaml`, `config/rhythm/clocks.yaml`: bounds, queue, series and registries
- `services/orion-prediction/evals/run_run_cap_precision_replay_eval.py`: the replay above

## Schema / bus / API changes

- Added: `GET /experiments/queue`; estimator `run_cap_switchback` in `prediction_effect_estimate.details`; series `circe.gpu_watts_total`
- Removed: none
- Renamed: none
- Behavior changed: `GET /effects/table` lists runs whose hold was not shown to work under `left_out` instead of pooling them; world pulse reading can be held
- Compatibility notes: no new table, column or bus channel. Hub and durable-runs should be live before prediction, or a run holds nothing and its result reaches nobody.

## Env/config changes

- Added keys: `PREDICTION_EXPERIMENT_QUEUE_ENABLED=true`, `PREDICTION_EXPERIMENT_QUEUE_PATH`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: both keys are in the live orion-prediction `.env` file. The running container does not have them until it is recreated. `--check`: ok for this branch's 2 keys
- skipped keys requiring operator action: none

## Tests run

```text
full orion-prediction suite, inside an image built from this branch: 794 passed, 9 skipped
world pulse reading gates in Hub (pipeline, stage 2): 123 passed
reading hold and experience reader (test_run_cap_hold, test_now): 49 passed
```

## Evals run

```text
evals/run_run_cap_precision_replay_eval.py on 21 December mornings with nothing held:
  missed zero 2.4%; runs needed 11 / 14 / 17 (p10 / p50 / p90); one run's half-width 82 W
```

This eval needs a file of recorded watts that is not in the repo, so CI does not run it.

## Docker/build/smoke checks

```text
orion-prediction image: builds. Inside it the queue file and the hold limits load.
orion-hub and orion-durable-runs images: not built.
UNVERIFIED on the running services until deployed.
```

## Review findings fixed

- Finding: a refusal was asked again if the Redis write failed.
  - Fix: it is kept in memory first and saved again on later ticks.
  - Evidence: `test_a_no_is_kept_when_redis_cannot_save_it`
- Finding: a refusal that came after the bid call timed out counted as no answer.
  - Fix: the want ledger is read before every bid. If it cannot be read, no bid is made.
  - Evidence: `test_a_no_that_came_after_our_call_gave_up_is_still_a_no`, `test_an_unreadable_ledger_asks_for_nothing`
- Finding: a finished run lost its result after one database error or an abort in the 15-minute wait.
  - Fix: it is looked for on every idle tick, for 2 days.
  - Evidence: `test_a_finished_run_gets_its_one_result_after_a_database_error`, `test_an_abort_while_waiting_for_the_ledger_still_gets_a_result`
- Finding: a run could be marked analyzed with no result stored.
  - Fix: the result is stored first.
  - Evidence: `app/effects.py`
- Finding: the effect table pooled runs whose hold was not shown to work.
  - Fix: they are listed under `left_out`.
  - Evidence: a new test in `tests/test_family_c.py`
- Finding: the pooled interval was too narrow.
  - Fix: runs count equally, with the wider of the within-run and between-run intervals.
  - Evidence: missed zero 6.5% of the time in a scratch simulation before, 2.4% in the replay now.
- Finding: runs with another block shape were pooled.
  - Fix: `details.shape` must match.
  - Evidence: `test_runs_that_disagree_or_had_another_block_shape_do_not_count_as_a_good_answer`
- Finding: a shutdown in the 15-minute wait could be swallowed.
  - Fix: it now stops the runner.
  - Evidence: `test_a_cancel_during_the_wait_is_not_swallowed`

From Orion's review of PR #5666:

- Finding: a run whose hold was not shown to work had the same loudness as one that worked.
  - Fix: its experience has no magnitude unless the check passed.
  - Evidence: `test_experiment_result_is_one_run_with_its_effect_z_as_magnitude`
- Finding: the summary said as a fact that held work catches up.
  - Fix: it says "may", and each run stores its starts per block in order.
  - Evidence: `test_the_result_is_stored_once_after_the_ledger_settles_and_carries_its_own_check`
- Finding: the list of accepted experiment results was written twice.
  - Fix: the durable-runs SQL is built from the shared list.
  - Evidence: `test_the_chronicle_selects_experiment_results_by_the_shared_list`
- Finding: the check that the hold worked would have thrown away about 35% of good mornings (65% of perfect holds passed). Found while answering question 1.
  - Fix: a count test. A perfect hold passes 99% of replayed mornings, no hold passes 2%.
  - Evidence: `test_the_hold_worked_when_so_few_held_starts_would_be_rare_by_chance`; the pass rates come from a scratch replay, not a committed eval
- Finding: Orion's view cuts a summary at 200 characters, which cut off whether the hold worked. Found while answering question 7.
  - Fix: the meaning comes first, and a run whose hold was not shown gives no watts.
  - Evidence: `test_the_part_of_the_summary_orion_sees_first_carries_its_meaning`
- Finding: no expected effect was stated.
  - Fix: the spec now predicts +23 to +30 W, from a correlation. A true 23 W is told from zero in about 61% of finished series.
  - Evidence: `evals/run_run_cap_expected_effect_replay.py`

## Restart required

After the merge, each with Juniper's yes, from the primary checkout, in this order:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-prediction up -d --build
```

The queue may start its first experiment at the next 06:10 Denver after orion-prediction restarts.

## Risks / concerns

- Severity: medium
  - Concern: world pulse reading is paused for up to four 40-minute blocks on experiment mornings.
  - Mitigation: running reads finish, held ones stay queued, the key expires within 90 s if the runner dies, and `POST /experiments/runner/abort` stops a run.
- Severity: medium
  - Concern: all 81 past experiment bids were funded, so a refusal has never been seen live.
  - Mitigation: tests cover it; the first live refusal should be checked.
- Severity: low
  - Concern: a refusal that arrives late is seen only after orion-sql-writer has stored it.
  - Mitigation: the bid call now waits 5 s instead of 0.5 s.
- Severity: low
  - Concern: the two-a-day limit binds the queue. An operator can still start a third run by hand.
  - Mitigation: a hand-started run counts toward the queue's limit.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5666
