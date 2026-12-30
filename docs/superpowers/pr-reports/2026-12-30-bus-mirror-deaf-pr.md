## Why this exists

Orion's bus recorder (`orion-bus-mirror`) stops listening for seconds to over a minute, many times an hour. It then counts everything that waited at once, in the wrong five minutes. Since 2026-12-28 this has left the hourly number for how Orion's body and mind move together (`body_mind_coupling`) empty.

## The broader arc

The causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`). It wants to measure how tied together Orion is as a whole. The five-minute bus counts are its biggest input, and wrong counts make unrelated timers look related.

## What came before

- PR #3282 added the five-minute bus counts. This keeps their format and fixes when a message is counted.
- PR #4846 added the hourly whole-body numbers that read those counts. This repairs their input.
- PR #5651 named the body and mind pairs in that table. This does not touch the naming.

## Related tickets

- The recorder goes deaf for over 30 seconds many times a day since 2026-12-24: issue #5940. This fixes it, but the merge does not close it. It closes after 24 good hours on the running system.
- The graph database crashes while answering a large read. The ticket above suspected that as the cause, and it is not: issue #5896. It stays open.

## What this changes

- A message is counted the moment it arrives, however slow the disk or the graph database is.
- A five-minute row says `partial` after any dropped connection, however short, and after 5 seconds of silence instead of 30.
- If a store stays slow for minutes, the recorder logs how many writes it dropped. It drops writes, never counts.

## What this does not do

- It does not repair old rows. Rows since 2026-12-25 can be wrong even where `partial` is false, and nothing marks which.
- The hourly number does not come back at once. A bus channel needs 90% good buckets in the window it is read over.
- It does not make the nightly cleanup of the raw log faster. It only stops the cleanup from blocking the listener.
- It does not explain why this began on 2026-12-24.
- Nothing is deployed. The effect on the running system is not verified.

## Summary

- The listener (`mirror_one`) awaits no store. Counts, hops and thought-path steps happen in memory when the message is read.
- SQLite rows and graph writes each go through a bounded queue (`WriteQueue`, 10,000 items, about 3.5 minutes at 48 messages a second). A full queue drops the new write, counts it and logs it.
- Rows are committed in batches of up to 500.
- The cleanup deletes 500 rows at a time instead of 5,000.
- `partial` is set on any subscription failure, on silence over 5 s, and on a bucket that is published while the silence still lasts.
- On stop, open thought paths are published before the SQLite drain.

## The cause, with evidence

The hourly cleanup of the raw log (`_prune_old_bus_events`) deletes 5,000 rows per statement on the one SQLite connection that the listener also waited on. On the shared spinning disk one statement took 4 to 98 s. The cleanup then rests three times as long as the statement took (`yield_ratio=3.0`). That leaves a fingerprint in the raw log's receipt times:

| Check, 2026-12-30 | Result |
|---|---|
| Freezes over 3 s, 01:52 to 03:15Z, cleanup running | 54, a quarter of all time |
| Quiet time after a freeze, divided by the freeze | minimum 3.00, median 3.01, 90th percentile 3.03 |
| Longest silence after that cleanup ended at 04:39:08Z, to 05:15Z | 2.1 s, in 101,165 messages |
| Next cleanup due at 05:39:08Z, predicted beforehand | last message before the first freeze at 05:39:08.6Z, 5 freezes by 05:44Z |
| Messages created during a freeze | arrived afterward, up to 66 s late in that sample: counted late, mostly not lost |

The graph database ran throughout, also in the quiet hour, so it was not the cause. It could still have blocked the listener, so it moved to a queue too.

One real loss was seen: at 04:20:29Z, soon after a 98 s freeze, the subscription went silent for 46 s and was reopened. That the freeze caused it is likely, not shown.

## Outcome moved

A 60 s store stall now changes no bucket. Before, buckets were wrong by up to 200 of 200 messages.

## Current architecture

One coroutine read a message, waited for the SQLite commit, counted it, waited for one or more graph writes, and only then read the next.

## Architecture touched

`services/orion-bus-mirror` only. The shared bus code in `orion/core` is unchanged on purpose: a change there would restart many services.

## Files changed

- `services/orion-bus-mirror/app/main.py`: the queues, the listener, the stop order, the batch size
- `services/orion-bus-mirror/app/rate_rollup.py`: when a bucket is partial
- `services/orion-bus-mirror/app/settings.py`, `app/graph_writer.py`: comments only
- `services/orion-bus-mirror/README.md`: the same facts
- `services/orion-bus-mirror/evals/run_stalled_store_eval.py`: the load test
- `services/orion-bus-mirror/tests/`: a new file for the listener, and five changed ones

## Schema / bus / API changes

- Added, removed, renamed: none.
- Behavior changed: `partial` in `bus_traffic_rollup_5m` is true more readily. Readers already skip partial rows.

## Env/config changes

None.

## Tests run

```text
services/orion-bus-mirror/tests: 157 passed (148 before this change)
The five new listener tests as first written, against the old code: 4 failed, 1 passed
```

## Evals run

Real Redis pub/sub in a private container, real SQLite, real clock, 40 messages a second, one store stalled for 60 s:

```text
run_stalled_store_eval.py graph    old: 1547 of 3600 counted by the end, worst bucket -200    new: 3600 of 3600, every bucket exact
run_stalled_store_eval.py sqlite   old: 1551 of 3600 counted by the end, worst bucket -200    new: 3600 of 3600, every bucket exact
1500 messages a second, no stall   new: 30000 of 30000 counted and saved, worst bucket 1 off; graph writes dropped and logged
```

In the old runs the rest was still waiting when the run ended. In the new graph run, 1,652 graph writes were still waiting at the stop and were logged as unsaved.

## Docker/build/smoke checks

```text
rebuild_affected_services.py --plan --base origin/main: orion-bus-mirror, nothing else
The image was not built here. No new dependency.
```

## Review findings fixed

- Finding: a stop during a cleanup statement published open thought paths last, and could pass the 30 s stop limit.
  - Fix: they are published first, and the cleanup is cancelled before the queues drain.
  - Evidence: `test_a_stop_during_a_prune_publishes_the_open_paths_first`.
- Finding: a burst of 25,000 messages dropped 14,906 rows, because each row was its own commit.
  - Fix: up to 500 rows per commit.
  - Evidence: 30,000 at 1,500 a second, all saved.
- Finding: a broken disk wrote thousands of warning lines before the restart.
  - Fix: one line per batch.
  - Evidence: by the change above; not measured again.
- Finding: three behaviors had no test, and some comments were stale.
  - Fix: three tests added, comments corrected.
  - Evidence: 157 passed.

## Restart required

The pull after the merge rebuilds and restarts `orion-bus-mirror` only. It needs Juniper's yes. The last recreate, on 2026-12-30, left a 7 s hole in the recording. This one can take a few seconds longer, because the old process finishes first. The bucket it falls in is marked partial.

## Risks / concerns

- Severity: medium
- Concern: the cleanup barely keeps up. It deleted 54 rows a second while up to 48 new ones came in. If it falls behind, the raw log grows. This was so before, and smaller batches could cost a little more on this disk (not measured there).
- Mitigation: read `pruned N rows` in the log and the file size a day after the deploy.
- Severity: low
- Concern: a stop during a long store stall loses the writes still waiting after 5 s. Before, only the message in hand was lost.
- Mitigation: the number is logged. Counts are not affected.
- Severity: low
- Concern: after the deploy, `partial` could be set more often than expected if the live bus goes quiet for over 5 s.
- Mitigation: the check that closes the ticket is 24 hours with no more partial buckets than restarts and reconnects.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
