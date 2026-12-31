# Postgres dump size: a collapsed dump is refused, not kept

## Summary

The nightly database backup judged a Postgres dump healthy by two exit codes alone. A
cluster that has lost most of its tables still dumps cleanly, so the near-empty copy was
stored as the night's good copy, `latest` moved onto it, and retention then aged out the
older copies that still held the data. `capture_postgres` now weighs each finished dump
against what this node's own dumps have weighed, and refuses the night when the result is
too small to be a copy of a cluster.

## What was wrong

`scripts/backup/orion_backup_databases.py` ran `pg_dumpall | zstd` and checked both exit
codes separately. That check exists for a real reason (a compressor exits 0 after faithfully
compressing a truncated stream) and it catches a dump that *failed*. It says nothing about a
dump that succeeded against an emptied or wrong store:

- `pg_dumpall` returns 0 for a cluster with no tables, and for a container that is a fresh
  install rather than the cluster being backed up. `zstd` returns 0 for an empty stream and
  writes a 13-byte frame -- the code already documents that frame.
- The night was then recorded as a success, so `run_target_backup` renamed the snapshot in,
  pointed `latest` at it, and ran retention against it.
- On a success, retention is not gated the way it is on a failure. So the collapse consumed
  the retention budget and aged out the copies that still held the record. Those cannot be
  rebuilt: they are the last copies.

The same failure mode in Orion's own folders is already checked by `_warn_if_emptied`, which
compares live file counts against the highest count in recent copies. That check only warns,
and warns correctly: the folders are still on disk, so a warning is enough to get someone to
look before anything is lost. The Postgres path has no second copy of the truth outside the
retention pool, which is why this check refuses instead of warning.

## What this changes

`capture_postgres` calls the new `_dump_collapse_error` after the exit-code checks, so a dump
that genuinely failed keeps its own reason instead of being blamed on its size.

- **Ratio.** Below `POSTGRES_DUMP_COLLAPSE_RATIO` (0.25) of the largest of the last
  `BASELINE_COPIES` (3) same-named copies, the night is refused. This is
  `_warn_if_emptied`'s rule and inherits its reason: one loss stays visible for that many
  nights instead of only the first.
- **Floor.** Below `POSTGRES_DUMP_MIN_BYTES` (4096 compressed bytes), once any earlier copy
  exists, the night is refused whatever the baseline says. Without a floor the ratio can
  blind itself: a window of 13-byte empty frames makes its own quarter-threshold 3 bytes, and
  the check would never fire again.
- **Baseline.** Copies carrying `POSTGRES_DUMP_NAME` form the window, because the artifact has
  been `pg_dumpall.sql`, then `.sql.gz`, then `.zst`, and a size compared across a format
  change could read a compressor switch as data loss. A night with no same-named copy falls
  back to the largest copy under any `pg_dumpall.sql*` name -- that is the night a future
  rename would otherwise leave blind, and the two switches on this box moved the size by
  about half, inside the 4x this ratio allows. With no copy at all (a new node's first dump)
  the size is logged and the night passes: a size cannot be judged against nothing, and the
  check must not be why a new node never gets a first copy.
- The name is now a constant rather than a literal, because that like-with-like rule is
  load-bearing.
- Refusal unlinks the partial file; `run_target_backup` removes the staging directory as it
  does for every other capture failure. `latest` is untouched, and retention runs only as it
  already does for a failed night.
- Every dump logs `dump size: N compressed bytes against M ...`, so a passed night carries
  the same numbers as a refused one. The two log paths that could mislead are separated: an
  unreadable baseline says the copies are here and their sizes could not be read, rather than
  claiming no copies exist.
- `ORION_BACKUP_ALLOW_DUMP_COLLAPSE=1` takes a collapsed copy anyway. It has to be set for as
  many runs as it takes to write three new copies, because a refused night writes nothing and
  so never advances the window it is judged against -- and unset afterwards, since the unit
  reads `EnvironmentFile=-/etc/orion-backup-databases.env` and leaving it there keeps the
  check off permanently. Each run that takes it logs a warning naming both sizes.

## Why refuse where the folder check only warns

The consequences differ. A wiped folder is still on the live disk, so a warning is enough and
`_warn_if_emptied` deliberately never raises, because a failed check must not cost the night
its copy. The Postgres path has no copy of the truth outside the retention pool. A refused
night writes nothing, leaves `latest` on the newest copy that holds the data, and prunes
nothing while the disk has room; a stored collapse replaces the newest restore point and
spends retention on the empty copy. The retention rule at `run_target_backup` already records
that four Postgres copies were deleted this way on 2026-12-12..15, which is why a failed night
stopped pruning.

Two honest costs. The false-failure cost is a legitimate large purge, which is visible (both
sizes in the message, a size line every night) and reversible (the env override, for as many
nights as the window takes to turn over). And a refused night on a nearly-full disk *does*
still prune: a failed night deletes aged-out copies when free space is below
`MIN_FREE_FRACTION`, down to `min_keep` (7). The survivors are the pre-collapse copies, so the
harm this check exists to stop is still avoided, but nothing here promises a refused night
keeps every old copy, and the message says the condition instead of claiming the blanket.

## Tests

`tests/test_orion_backup_databases.py`, ten new:

- a dump a fortieth of the earlier copy is refused, names both sizes, leaves no partial file;
- a dump at 15000/40000 passes, so a large cleanup is not mistaken for data loss;
- a dump under the floor but over the ratio is refused, and one at exactly the floor is kept
  (the floor is independent of the baseline, which is the point of it);
- a night whose only earlier copies are under the old `.gz` name is judged against them and
  says it compared across an older artifact name;
- a night whose earlier copies exist but whose sizes cannot be read (a dangling symlink) says
  the sizes could not be read, and is not judged on size;
- a night with no earlier copy passes and logs its own size and why it was not compared;
- two consecutive refused nights both fail, pinning that the window does not advance, which is
  why the override is not a one-night thing;
- the override keeps the copy and leaves a `WARNING` naming the knob;
- through `run_target_backup`: the night fails, `retention_actions == []`, the older copy's
  bytes are intact and `latest` still resolves to it. This is the assertion that pins the
  actual harm, since `keep_successful=1` would have removed the older copy on a success.

`_patch_dump_pipeline` gained a `payload` argument that writes the compressor's output to the
destination handle production code opened -- the size check judges that file, so a test about
dump size has to say how big the dump came out. It defaults to `None`, which is what every
pre-existing test expects: that fake never wrote anything, leaving the dump at 0 bytes. The
`zstd --version` pre-flight goes through `subprocess.run`, not `Popen`, so the payload is
written exactly once.

    pytest tests/test_orion_backup_databases.py -q   ->  74 passed, 2 skipped

The two skips are the host-has-no-`zstd` guards, the same two that skip on this branch's base.

## Limits, and what a review round changed

A sub-agent reviewed this change adversarially and four of its findings changed the code: the
floor (its finding that the ratio could blind itself), the fallback to older artifact names
(its finding that the check was built to skip the exact night a rename leaves blind), the two
baseline log lines that told an operator to hunt for deleted copies, and the claim in the
refusal text that retention "keeps the older ones", which is false on a tight disk.

What is still true after that round:

- **Sustained decay is not caught.** The window looks back three nights, so a store losing up
  to roughly a third of itself every night is never below a quarter of the largest recent
  copy, and 14-night retention would take the real copies meanwhile. There is no absolute
  floor for the cluster as a whole, because any number in bytes would go stale.
- **The check goes live the first deployed night** with a ratio that has never been measured
  against a real copy: the backup disk is not mounted in my container, so no copy's real size
  was read while writing this. The floor sits far below the one recorded dump size (a nightly
  dump wrote 21,421,039,616 compressed bytes on 2026-12-30 before it was cut off, quoted on
  PR #6104 from this script's own timeout message), so a false failure there needs a real drop
  of more than 75%.
- **The alert's "newest good Postgres copy" can itself name an accepted collapse**: it reads
  the newest snapshot directory, and a directory being there does not mean it holds data. That
  is the notification's wording, not this check's, and is untouched here.
- Nothing here proves a restore, measures a whole dump's duration, or makes a timed-out dump
  succeed.
