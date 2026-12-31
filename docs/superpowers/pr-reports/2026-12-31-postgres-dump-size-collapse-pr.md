# Postgres dump size: a collapsed dump is refused, not kept

## Summary

The nightly database backup judged a Postgres dump healthy by two exit codes alone. A
cluster that has lost most of its tables still dumps cleanly, so the near-empty copy was
stored as that night's good copy, `latest` moved onto it, and retention then aged out the
older copies that still held the data. `capture_postgres` now weighs the finished dump
against the largest of the last three same-named copies and refuses the night below one
quarter of it.

## What was wrong

`scripts/backup/orion_backup_databases.py` ran `pg_dumpall | zstd` and checked both exit
codes separately. That check exists for a real reason (a compressor exits 0 after
compressing a truncated stream) and it catches a dump that *failed*. It says nothing about
a dump that succeeded against an emptied or wrong store:

- `pg_dumpall` returns 0 for a cluster with no tables and for a container that is a fresh
  install rather than the cluster being backed up.
- The night was then recorded as a success, so `run_target_backup` moved the `latest`
  symlink onto the new copy and ran retention against it.
- On a success, retention is not gated the way it is on a failure (`run_target_backup`
  keeps old copies when the capture failed and the disk has room). So the collapse
  consumed the retention budget and aged out the copies that still held the record. Those
  cannot be rebuilt: they are the last copies.

The same failure mode in Orion's own folders is already checked by `_warn_if_emptied`,
which compares live file counts against the highest count in recent copies. That check only
warns, and warns correctly: the folders are still on disk, so a warning is enough to get a
human to look before anything is lost. The Postgres path has no second copy of the truth
outside the retention pool, which is why this check refuses instead of warning.

## What this changes

`capture_postgres` calls the new `_dump_collapse_error` after the exit-code checks:

- It compares the finished `pg_dumpall.sql.zst` against the largest of the last
  `BASELINE_COPIES` (3) copies carrying that same artifact name, mirroring
  `_warn_if_emptied` so one loss stays visible for several nights rather than only the
  first.
- Below `POSTGRES_DUMP_COLLAPSE_RATIO` (0.25) it raises, and the exception carries both
  sizes and what to check next. The partial file is unlinked; the whole incomplete
  snapshot directory is removed by `run_target_backup`, which is already how every other
  capture failure is handled.
- With no same-named earlier copy to weigh against, it logs that the size could not be
  compared and lets the night pass. A size cannot be judged against nothing, and the check
  must not be the reason a new node, or the first dump after a format change, never gets a
  first copy.
- Every dump now logs `dump size: N compressed bytes against M ...`, so a passed night
  carries the same numbers as a refused one.
- `ORION_BACKUP_ALLOW_DUMP_COLLAPSE=1` takes the collapsed copy anyway for that run and
  logs a warning naming both sizes. That exists so a real, intended purge does not strand
  the job on a baseline it can never meet again.

The artifact name is now `POSTGRES_DUMP_NAME` instead of a literal, because the baseline
comparison depends on comparing like with like: the dump has been uncompressed, gzip, then
zstd, and a size compared across a format switch would read a compressor change as data
loss.

## Why refuse rather than warn

The consequence is asymmetric. A refused night writes nothing, leaves `latest` on the
newest copy that still holds the data, and prunes nothing while the disk has room; it
notifies as a failure and asks for an ack. A stored collapse moves `latest` onto the empty
copy and spends retention on it, and the older copies are gone with no way to restore them.
The retention rule at `run_target_backup` already records that four Postgres copies were
deleted this way on 2026-12-12..15, which is why a failed night no longer prunes.

The cost of the stricter rule is a false failure after a legitimate large shrink, which is
visible (both sizes in the message, a size line every night) and reversible (the env
override).

## Tests

`tests/test_orion_backup_databases.py`:

- a dump a fortieth the size of the earlier copy is refused, names both sizes, and leaves no
  partial file;
- a dump at 1500/4000 of the earlier copy still passes, so a large cleanup is not mistaken
  for data loss;
- with no earlier copy the night passes and the log says the size was not compared;
- the env override keeps the copy and leaves a `WARNING` naming the knob;
- through `run_target_backup`: a collapsed night fails, prunes nothing, leaves the older
  copy's bytes intact and leaves `latest` pointing at it — this is the assertion that pins
  the actual harm, since `keep_successful=1` would have removed the older copy on success.

`_patch_dump_pipeline` gained a `payload` argument, which writes the compressor's output to
its stdout (the destination file production code hands it). It defaults to `None`, which is
what every pre-existing test expects: the fake compressor wrote nothing before, so the
dump file stayed 0 bytes. 69 passed, 2 skipped (both skips are the host-has-no-`zstd`
guards), unchanged from before this branch apart from the five new tests.

## Not verified on the running system

- The size check has never run against a real cluster dump. The backup disk is not mounted
  inside this container, so no copy's real size was read while writing this, and the
  ratio was chosen from the shape of the failure rather than from measured history.
- Whether the current nightly runs would pass the check depends on the sizes of the last
  three real copies, which I could not read from here.
- The check catches a collapse in one night. A store that loses a quarter of itself every
  night for four nights is not caught by a per-night comparison; this job has no notion of
  a floor the dump should never fall below, and adding one would need a number that does not
  go stale.
