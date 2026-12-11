## Why this exists

If the field digester is down across an hour, or it gives up and stores that hour before the last bus bucket arrived, that hour stays wrong. Stored rows were insert-only, so a late bucket could not fix them.

## The broader arc

Causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`). Layer 2 is the hourly whole-body picture. This is the repair pass after the live hourly row shipped. Layer 3 and Φ are still later.

## What came before

PR #4846 made the field digester write one Layer 2 row per hour and the Hub show it. This follows that: the same row, scored again when an hour was missed or stored too early.

## Related tickets

The digester should go back and score a missed hour, and replace a degraded hour once the data is complete. issue #4886.

After 48 hours of live rows, close the proof with the query output. issue #4848. This pull request does not close that. The 48th hour is not in yet.

The remaining causal-geometry patches are tracked on issue #3291.

## What this changes

Once an hour, after the current hour is scored, the digester scores one older hour. It takes the oldest missing hour in the last 48 hours, and if there is no gap it takes the oldest degraded hour. A degraded hour is one that was stored before its last bucket arrived, or one missing more than a quarter of its bus or body buckets. When the new score is clean, the database writer overwrites that one row. The Hub then shows the repaired hour.

## What this does not do

It does not recompute a clean hour. It does not score hours from before the first row the table ever stored. It does not repair more than one old hour per cycle. It is not running on the live digester until that service and the database writer are restarted from main. It does not close issue #4848.

## Summary

- The hourly loop asks for one backlog hour after the current hour.
- A missing hour is published only when its window has closed.
- A degraded hour is published again only when the new row is clean.
- The database writer overwrites that row in place. A second clean delivery is still skipped.
- Hours before the table's first row are not treated as misses.

Fixes #4886.

## Outcome moved

A restart across an hour boundary no longer leaves a permanent hole. A row stored too early can be replaced once, when the late data is in.

## Current architecture

The field digester wakes two minutes past each hour, loads 30 days, scores the 24 hours that just ended, and publishes one `WholeBodyStructureV1`. The database writer inserts it and skips a duplicate `structure_id`. The last of four tries publishes even if the last bucket is missing, and writes a note. Nothing came back for an older hour.

## Architecture touched

- `orion-field-digester` hourly loop
- `orion/substrate/whole_body_structure_producer.py`
- `orion-sql-writer` insert of `whole_body_structure_hourly`
- No new bus channel, schema field, or env key

## Files changed

- `orion/schemas/causal_geometry.py`: the rule for a degraded hour (missing more than 72 buckets, or the "never stored" note)
- `orion/substrate/whole_body_structure_producer.py`: pick the backlog hour; refuse to publish one that is still degraded
- `services/orion-field-digester/app/worker.py`: one backlog score per cycle, without replacing the live hour's heartbeat
- `services/orion-sql-writer/app/models/whole_body_structure.py`: overwrite a degraded row when the new one is clean
- `services/orion-sql-writer/app/worker.py`: call that overwrite on a duplicate key
- tests for the picker, the worker, and the real write path
- this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a duplicate `structure_id` is still skipped, except when the stored row is degraded and the new row is not. The same primary key is kept. The Hub reads the updated columns.
- Compatibility notes: no migration. Old rows stay until a clean replacement arrives.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/substrate/tests/test_whole_body_structure_producer.py services/orion-sql-writer/tests/test_whole_body_structure_sql_shape.py -q
24 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-field-digester/tests/test_worker_structure_producer.py -q
10 passed
```

## Evals run

```text
No eval harness for this behavior. The contract is deterministic and covered by the tests above.
```

## Docker/build/smoke checks

```text
Not run. The live containers are still on the old image. Restart only after this merges, from the clean main checkout.
```

## Review findings fixed

- Finding: hours before the first stored row would have been treated as misses, so the pass would have spent cycles scoring the time before Layer 2 existed.
  - Fix: the backlog starts at the earliest `window_end` in the table, and at the last 48 hours when that first row is older than that.
  - Evidence: `test_hours_before_the_first_stored_row_are_not_gaps`
- Finding: delete-and-insert of the same primary key collided with the writer's session cache.
  - Fix: overwrite the stored row's columns instead.
  - Evidence: `test_a_degraded_hour_is_replaced_once_by_a_clean_row` (run with SQLAlchemy warnings as errors)

## Restart required

After merge, from the clean primary checkout on main:

```bash
scripts/safe_docker_build.sh orion-field-digester up -d --build
scripts/safe_docker_build.sh orion-sql-writer up -d --build
```

## Risks / concerns

- Severity: low
- Concern: one stuck degraded hour is retried until it is clean, and other degraded hours wait for later cycles. A hour whose last bucket never arrives stays degraded and is retried about every other cycle.
- Mitigation: only one extra load per hour, and a clean row is never rewritten. The two live degraded hours (01:00 and 18:00 UTC on 10 December) are the first candidates once this is restarted.
- Severity: medium
- Concern: not on the live digester until the restart above.
- Mitigation: issue #4848 stays open. Do not treat this patch as live until those containers are rebuilt.

## PR link

(opened with this report)
