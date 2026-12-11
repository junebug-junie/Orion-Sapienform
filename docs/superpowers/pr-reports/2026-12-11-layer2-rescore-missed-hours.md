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

Once an hour, after the current hour is scored, the digester scores one older hour. It takes the oldest missing hour in the last 48 hours, and if there is no gap it takes the oldest degraded hour. A degraded hour is one that was stored before its last bucket arrived, or one missing more than a quarter of its bus or body buckets. When the new score is clean, the database writer overwrites that one row. A clean row is also overwritten when a later clean score is missing fewer buckets. The Hub then shows the repaired hour. A hour that could not be published is left alone for six hours, then tried once.

## What this does not do

It does not recompute a clean hour whose hole count is the same or worse. It does not score hours from before the first row the table ever stored. It does not repair more than one old hour per cycle. It does not repair a bus bucket that was stored as partial: that row is insert-only, and the loader skips it. It is not running on the live digester until that service and the database writer are restarted from main. It does not close issue #4848. It does not apply the read grant. That script waits for Juniper.

## Summary

- The hourly loop asks for one backlog hour after the current hour.
- A missing hour is published only when its window has closed.
- A degraded hour is published again only when the new row is clean.
- The database writer overwrites that row in place when the new row is clean, or when a clean row is missing fewer buckets. A second delivery with the same holes is still skipped.
- A stuck hour is not loaded again for six hours.
- A degraded publish stamps `meta:window_published_degraded` in the row counts. The old note still counts, so rows already stored still match.
- Hours before the table's first row are not treated as misses.

Fixes #4886.

## Outcome moved

A restart across an hour boundary no longer leaves a permanent hole, as long as the late bucket was never stored. A row stored too early can be replaced when a later score is clean or has fewer holes. A bucket already stored as partial cannot be filled in later.

## Current architecture

The field digester wakes two minutes past each hour, loads 30 days, scores the 24 hours that just ended, and publishes one `WholeBodyStructureV1`. The database writer inserts it and skips a duplicate `structure_id`. The last of four tries publishes even if the last bucket is missing, and writes a note. Nothing came back for an older hour.

## Architecture touched

- `orion-field-digester` hourly loop
- `orion/substrate/whole_body_structure_producer.py`
- `orion-sql-writer` insert of `whole_body_structure_hourly`
- No new bus channel, schema field, or env key

## Files changed

- `orion/schemas/causal_geometry.py`: the rule for a degraded hour (the stamp, missing more than 72 buckets, or the "never stored" note), and when a new row should replace a stored one
- `orion/substrate/whole_body_structure_producer.py`: pick the backlog hour; stamp a degraded publish; refuse to publish one that is still degraded
- `services/orion-field-digester/app/worker.py`: one backlog score per cycle, without replacing the live hour's heartbeat; wait six hours before loading a stuck hour again
- `services/orion-sql-writer/app/models/whole_body_structure.py`: overwrite the row when the new one should replace it; take a Postgres advisory lock on that hour first
- `services/orion-sql-writer/app/worker.py`: call that overwrite on a duplicate key, including Postgres error 23505
- `scripts/sql/2026-12-11_grant_orion_readonly_whole_body_structure.sql`: read grant for Orion. Not applied.
- tests for the picker, the worker, the real write path, and the grant text
- this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a duplicate `structure_id` is still skipped, except when the new row is a real improvement. A degraded stored hour is replaced by a clean one. A clean stored hour is replaced only when the new row is clean and is missing fewer buckets. The same primary key is kept. The Hub reads the updated columns. A degraded publish now also sets `meta:window_published_degraded` to 1 inside `source_row_counts`.
- Compatibility notes: no migration. Old rows have no stamp. They still match on the note and on a hole count over 72.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/substrate/tests/test_whole_body_structure_producer.py services/orion-sql-writer/tests/test_whole_body_structure_sql_shape.py tests/test_orion_readonly_whole_body_structure_grant_sql.py -q
28 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-field-digester/tests/test_worker_structure_producer.py -q
11 passed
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
- Finding: Orion's review. One stuck hour cleared the skip set and was loaded again every cycle.
  - Fix: remember when the hour was deferred, and do not load it again for six hours.
  - Evidence: the third tick of `test_a_hour_that_is_not_ready_does_not_block_the_next_degraded_hour` does not load again. `test_a_stuck_hour_is_tried_again_after_the_cooldown` loads it after six hours.
- Finding: Orion's review. A clean row just under 72 missing buckets could never improve.
  - Fix: replace a clean row when the new row is clean and missing fewer buckets. A still-degraded row never overwrites.
  - Evidence: `test_a_clean_hour_is_replaced_when_the_new_row_has_fewer_holes` and `test_degraded_is_the_never_stored_note_or_more_than_a_quarter_of_the_buckets`
- Finding: Orion's review. The skip memory still accepted a set, which production never stores. The tests were the only caller of that shape.
  - Fix: the tests store a dict of hour to time. The set branches are gone.
  - Evidence: `test_a_hour_that_is_not_ready_does_not_block_the_next_degraded_hour` and `test_a_stuck_hour_is_tried_again_after_the_cooldown`
- Finding: Orion's review. The replace had no lock, and the Postgres 23505 path had no test. The "never stored" sentence was the only flag.
  - Fix: take `pg_advisory_xact_lock` on Postgres before the update. Stamp `meta:window_published_degraded`. Keep the note check so rows already stored still match.
  - Evidence: `test_replace_locks_the_row_on_postgres`, `test_postgres_unique_violation_reaches_the_replace`, and the never-stored publish test asserts the stamp.

## Restart required

After merge, from the clean primary checkout on main:

```bash
scripts/safe_docker_build.sh orion-field-digester up -d --build
scripts/safe_docker_build.sh orion-sql-writer up -d --build
```

The read grant is a separate operator step. It is not applied by those restarts:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < scripts/sql/2026-12-11_grant_orion_readonly_whole_body_structure.sql
```

## Risks / concerns

- Severity: low
- Concern: a hour whose last bus bucket is already stored as partial can never close. The backlog will load it again every six hours for as long as the process runs.
- Mitigation: it is one load, not one per cycle. Checked live at 09:10 UTC on 11 December 2026: the last buckets of the two noted hours (00:55 and 17:55 UTC on 10 December) are both `partial = true` in `bus_traffic_rollup_5m`. The loader skips partial rows, and that table is insert-only, so a later complete bucket cannot replace them. Waiting will not repair those two hours. Filed as issue #4994.
- Severity: medium
- Concern: not on the live digester until the restart above. The read grant is not applied.
- Mitigation: issue #4848 stays open. Do not treat this patch as live until those containers are rebuilt. Juniper applies the grant. That step is issue #4995. This pull request does not apply it. The grant file is on the live read-only gate, so an unapplied grant fails that check instead of staying quiet.
- Opened: issue #4993 (hours older than 48 hours stay invisible), issue #4994 (a partial rollup bucket cannot be repaired), issue #4995 (apply the read grant), issue #5019 (the first live replace line).
- Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4972
