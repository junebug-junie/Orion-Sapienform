# orion-durable-runs stops freezing for 8 to 19 seconds at a time (issue #5219)

## Why this exists

The service that runs Orion's long tasks stops answering everyone for 8 to 19 seconds, several times in ten minutes. While it is frozen, other services give up waiting: requests for a GPU time out, and notes about which life arc a thought used report a failure. Stack samples of the live process named two causes, both in `orion-durable-runs`.

## The broader arc

No broader arc found. Searched `docs/superpowers/specs/` for the resume sweep and the personality guard, and the open issues for durable-runs freezes. This is a bug fix.

## What came before

- PR #3221 deletes old checkpoint history, so each task keeps only what it needs to resume. This change stops the sweep from reading even what is left, except each task's newest checkpoint.
- PR #4268 gave the sweep its own database reader, so status reads stopped waiting in line behind it. The sweep still did its decoding on the service's one event loop, so everything still froze. This change removes that work.

## Related tickets

- The service stops answering for 7 to 14 seconds now and then, and callers with short time limits fail: issue #5219. This PR does not close it. The live check after the deploy does.
- Nobody is warned when the checkpoint connection pool runs short: issue #4362. Not changed here.

## What this changes

Orion's long tasks, GPU requests and status pages should stop pausing together for 8 to 19 seconds. Not verified on the running system: this is not deployed.

`GET /runs/unfinished` now answers during a sweep. Before, it was refused nearly always: 40 of 40 tries over 13 minutes on 2026-12-23. It still answers 503 when it cannot say: a wait over 10 s, or a runner that did not start. It lists only runs the sweep drives. A daily letter is not one of them, before or after this change.

## What this does not do

- It does not explain the shorter pauses of 1.2 to 2.9 seconds also seen in the live measurement. They may share a cause with the long ones, or not.
- It does not fix a run lost when the service dies between saving a step's results and its next checkpoint (issue #5801). The old sweep has the same gap.
- It does not shorten any caller's or service's time limit.
- It does not change which tasks are resumed, or what the personality guard decides.

## Summary

- The resume sweep asks the database for each task's newest checkpoint id, and reads a checkpoint only when that id moved since the last sweep.
- What a sweep learned is kept in memory per checkpoint id. A restart starts it empty.
- One sweep runs at a time. A second caller waits and reuses what the first one read.
- The personality guard compares all shown options with all tendencies in one matrix product (`match_uncapped`) instead of a Python loop.
- `GET /runs/unfinished` waits up to 10 s instead of refusing during a sweep. The `sweep_listing` flag is gone.
- `durable_run_sweep_window` also logs `threads`, `moved`, `finished_cached`, `not_ours`, `unfinished` and `list_ms`.
- `personality_values_refresh` also logs `match_ms`, and `match_differs` for the newest 20 options matched a second time the old way.

## Outcome moved

Longest time the event loop is blocked. Before, live, `GET /health` four times a second for 9 minutes from 02:11Z on 2026-12-23: 10 answers over 1 s, the longest 14.9 s, 80 s of 540 s spent waiting on those answers. After: not measured live yet.

On a synthetic table of 14.3k tasks and 129k checkpoints, all of them admitted tasks:

| | First sweep | Longest stall | Second sweep |
|---|---|---|---|
| Old | 39.4 s | 5.7 s | 36.0 s |
| New | 11.5 s | 0.05 s | 0.4 s |

A harder table, asked for by Orion: 14,281 tasks and 125k checkpoints, with 1,450 finished and 25 unfinished tasks that are not admitted, and three `temporal_self` day tasks of 5,321 extra stored values each that kept moving. The new sweep ran while status reads went on:

| | Took | Checkpoints read | Longest stall | Slowest status read |
|---|---|---|---|---|
| First sweep | 17.0 s | 14,281 | 0.23 s | 0.015 s |
| Later sweeps | 0.4 s | 3 | 0.04 s | 0.010 s |

The newest-id query named the same checkpoint as the old listing for all 14,281 tasks. It took 0.29 s, from the primary key index alone.

After Orion's round 2 the query groups in the index's own order and sorts nothing: 0.13 s in Postgres. The same test on a busier machine: first sweep 43.6 s (longest stall 0.42 s), later sweeps 0.4 to 0.5 s (longest stall 0.09 s). The old listing took 63.7 s in that run.

## Current architecture

Every 120 s `DurableRunner.unfinished_threads` listed every checkpoint of every thread with its blobs and writes, decoded them on the event loop, and kept the newest per thread. `PersonalityValues._guard` scored about 5,600 options against 18 tendencies in Python on the same loop.

## Architecture touched

`orion-durable-runs` (the sweep, the guard, one HTTP route) only. Nothing shared changed, so the pull that ships it rebuilds one service for this PR.

## Files changed

- `services/orion-durable-runs/app/runner.py`: newest-id query, per-checkpoint memory, one sweep at a time
- `services/orion-durable-runs/app/personality_values.py`: `match_uncapped`; the guard matches all options at once
- `services/orion-durable-runs/app/main.py`: the 503 removed, two comments
- `services/orion-durable-runs/app/checkpoint_prune.py`, `app/settings.py`, `README.md`: text that described the old listing
- Tests: `test_resume_sweep_reads_only_what_moved.py` (new), `test_resume_sweep_own_saver.py`, `test_personality_values_market.py`

## Schema / bus / API changes

- Behavior changed: `GET /runs/unfinished` answers during a sweep; 503 after a 10 s wait, and 503 instead of an empty list when the runner is not started. No code in the repo calls it.
- No schema, bus channel or table change.

## Env/config changes

None.

## Tests run

```text
services/orion-durable-runs: pytest tests, with a throwaway Postgres 15 -> 1852 passed, 3 skipped
On the old code the tests for the sweep and for the freeze fail; the guard test fails on an 8.9 s stall.
Three deliberate breaks of the new code (wrong saver, "finished" kept per thread, no lock) each fail a test.
```

## Evals run

```text
None. No eval covers event-loop stalls; the live /health check in issue #5219 is the acceptance check.
```

## Docker/build/smoke checks

```text
Image not rebuilt. numpy 2.2.6 is already in requirements.txt and in the running image. No new dependency.
```

## Review findings fixed

The code review ran in a subagent. It found no case where the new sweep misses a task the old one would have resumed. Six low findings, fixed in 89243e1d0 except where noted:

- Finding: the prune job's text said nothing reads a checkpoint by id. The sweep now does.
  - Fix: the text states the new rule.
- Finding: README, settings and gpu-pool text still described the full listing.
  - Fix: rewritten in orion-durable-runs. The two gpu-pool comments stay as they were: editing them would restart the GPU pool for a comment.
- Finding: a comment said all sweep reads use the sweep's own saver. `aget_state` uses the shared one.
  - Fix: comment corrected.
- Finding: the lock tests held the lock in the listing the sweep no longer makes.
  - Fix: they hold it in the checkpoint read.
  - Evidence: reading on the shared saver now fails the test.
- Finding: no test covered a listing that is out of date when "finished" is stored.
  - Fix: `test_finished_belongs_to_the_checkpoint_not_the_thread`.
- Finding: two callers at once could both make the first full read.
  - Fix: a lock around the sweep.
  - Evidence: without it the same test counts 4 reads instead of 3.

## Restart required

Only with Juniper's explicit yes, after the merge. `orion-durable-runs` stops while it restarts; its running tasks resume from their checkpoints.

```bash
ORION_DEPLOY_ASK="rebuild and restart orion-durable-runs for issue #5219" bash scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: the newest-id query has not run on the live table, because the read-only login cannot see it. On two synthetic copies it took 0.29 and 0.36 s.
- Mitigation: `list_ms` and `took_s` on `durable_run_sweep_window` show it on the first sweeps. It was 92 to 141 s before.
- Severity: low
- Concern: the first sweep after a restart reads one checkpoint for each of about 14k tasks, and the service waits for it before it answers.
- Mitigation: the old code waited too, about 78 s on the last live start. The synthetic first sweep was more than three times faster.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5757
