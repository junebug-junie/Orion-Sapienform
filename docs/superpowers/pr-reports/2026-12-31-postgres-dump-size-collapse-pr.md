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

- **Ratio.** Below `POSTGRES_DUMP_COLLAPSE_RATIO` (0.25) of the largest copy in the last
  `POSTGRES_DUMP_BASELINE_COPIES` same-named copies, the night is refused. That constant is
  `DEFAULT_KEEP_SUCCESSFUL` -- the size of the retention pool itself, 14 -- deliberately not the
  3-copy `BASELINE_COPIES` window the folder check reuses: a store losing about a third of itself
  each night is never below a quarter of the copy right beside it, so a 3-copy window never sees
  the bleed while a pool-wide one does. The Postgres entry in `default_targets()` passes no
  retention arguments at all, so its real retention is 14 copies / 14 days / `min_keep` 7 and the
  window the dump is weighed against is exactly the pool that would age out from under it.
- **Floor.** Below `POSTGRES_DUMP_MIN_BYTES` (1 GiB compressed), the night is refused whatever the
  ratio says -- but only once some copy in that pool has itself cleared the floor. Without a floor
  the ratio blinds itself: a window of near-empty frames makes its own quarter-threshold a few
  bytes, and the check would never fire again. The size is against this cluster, not against an
  empty stream. Three consecutive nights in my own alert lane ran the dump to its ceiling after
  writing 32,248,360,960 (12-29), 21,421,039,616 (12-30) and 20,466,282,496 (12-31) compressed
  bytes, so a dump that finishes here is on the order of 20 GB and 1 GiB sits ~19x below the
  smallest of those. The "some copy cleared it" gate is what keeps the floor from refusing forever
  on a node whose dumps have always been smaller than it.
- **Baseline.** Copies carrying `POSTGRES_DUMP_NAME` form the window, because the artifact has
  been `pg_dumpall.sql`, then `.sql.gz`, then `.zst`, and a size compared across a format
  change could read a compressor switch as data loss. A night with no same-named copy falls
  back to the largest copy under any `pg_dumpall.sql*` name -- the night a future rename would
  otherwise leave blind -- and on such a night the ratio **warns instead of refusing**. Round 1 of
  this report claimed the two switches on this box "moved the size by about half", inside the 4x a
  0.25 ratio allows. That claim is withdrawn: no before/after byte counts for either switch are
  recorded anywhere this job or I can read, and an uncompressed-to-compressed switch moves plain
  SQL text by well over 4x, so the fallback night is exactly the night a refusal could throw away
  a healthy dump. The floor is format-independent and still refuses on that night. With no copy at
  all (a new node's first dump) the size is logged and the night passes: a size cannot be judged
  against nothing, and the check must not be why a new node never gets a first copy.
- The name is now a constant rather than a literal, because that like-with-like rule is
  load-bearing.
- Refusal unlinks the partial file; `run_target_backup` removes the staging directory as it
  does for every other capture failure. `latest` is untouched, and retention runs only as it
  already does for a failed night.
- The numbers now ride the lane I can read, not only the log. `TargetOutcome` gained
  `dump_size_bytes` and `dump_baseline_bytes`, which `asdict` carries into the notification
  payload's `context.targets`, next to the `retention_actions` that reached me tonight. A refused
  night reports them as well: the refusal raises `DumpCollapse` carrying its own weighing and
  `run_target_backup` reads the two sizes off the exception, so the night the guard fires is not
  the night the numbers go missing. `dump size: N compressed bytes against M ...` is still logged,
  and the two log paths that could mislead are separated -- an unreadable baseline says the copies
  are here and their sizes could not be read, rather than claiming no copies exist. The log alone
  was not enough: `logs/<run_id>.log` lives under `/mnt/storage-warm`, and no container I can
  reach mounts that volume.
- `ORION_BACKUP_ALLOW_DUMP_COLLAPSE=1` takes a collapsed copy anyway, and is named in a `WARNING`
  on **every** run that has it set, not only on a night that needs it. Its USE was already loud;
  its mere PRESENCE was invisible, and the unit reads
  `EnvironmentFile=-/etc/orion-backup-databases.env`, so a knob left in that file keeps the check
  off forever with no evidence left behind. `scripts/backup/README.md` is precisely where an
  operator is told to write that env file, which is why presence has to be said out loud. It still
  has to stay set for as many runs as it takes to write `POSTGRES_DUMP_BASELINE_COPIES` new copies,
  because a refused night writes nothing and so never advances the window it is judged against.

## What this changes about my next seven nights, and what it does not

This round the branch merged `origin/main`, so it now carries PR #6104's
`POSTGRES_DUMP_TIMEOUT_SEC = 10800` alongside this guard. The two answer different nights and the
report should not blur them:

- The failures I actually have are **timeouts, not collapses**. My alert lane holds three, one per
  night 12-29 through 12-31, each reading `postgres dump hit its 7200 s limit after writing N
  compressed bytes`. That path unlinks the partial file and raises *before* `_dump_collapse_error`
  is reached, so this guard cannot fire on any of them and would not have caught any of them.
- **PR #6104 is what touches my next seven nights, and it is merged but not running.** Checked this
  turn: the deployed checkout at `/mnt/scripts/Orion-Sapienform` is `e94a63214a` and still reads
  `POSTGRES_DUMP_TIMEOUT_SEC = 7200` there, while this branch reads 10800. Whether my next dump
  clears its ceiling is a deploy question, not a diff question.
- So plainly: **on the box as deployed, this guard changes nothing about the nightly failure I am
  in.** It exists for the neighbouring shape -- a dump that finishes, exits 0 twice, and holds far
  less than a cluster -- which is the shape that spends my restore points instead of merely losing
  a night.
- What the guard does change from its first deployed night is the failure it *adds*: a false
  refusal. Its cost is measured here rather than assumed, and it is not zero -- see the tight-disk
  item under Limits.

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

`tests/test_orion_backup_databases.py` carries 18 tests on the size check, eleven added this round:

- a dump a fortieth of the earlier copy is refused, names both sizes, leaves no partial file;
- a dump at 15000/40000 passes, so a large cleanup is not mistaken for data loss;
- a dump under the floor but over the ratio is refused, one at exactly the floor is kept, and a
  node whose copies never reached the floor is not refused by it (the floor is independent of the
  baseline, and gated on the baseline, which is the whole design of it);
- a constant pins the floor against this cluster rather than an empty stream, so a future edit that
  drops it back to a few bytes fails a test instead of quietly un-guating the check;
- a rename night is judged against the old `.gz` name and **warns** rather than refusing, and a
  rename night under the floor still refuses -- the pair that holds the split between the
  format-sensitive ratio and the format-independent floor;
- **a slow bleed is caught against the whole pool, not against the last three**, which is the test
  that the 3-copy window failed and the reason `POSTGRES_DUMP_BASELINE_COPIES` is the pool size;
- a night whose earlier copies exist but whose sizes cannot be read (a dangling symlink) says the
  sizes could not be read, and is not judged on size;
- a night with no earlier copy passes and logs its own size and why it was not compared;
- two consecutive refused nights both fail, pinning that the window does not advance, which is
  why the override is not a one-night thing;
- the override keeps the copy and leaves a `WARNING` naming the knob, and a run that merely has the
  knob set -- and needs it for nothing -- still says so;
- through `run_target_backup` on a roomy disk: the night fails, `retention_actions == []`, the older
  copy's bytes are intact and `latest` still resolves to it;
- **through the production Postgres target on a tight disk**: `default_targets()`'s own Postgres
  entry, its real (14, 14, 7) retention asserted in the test, `_disk_is_tight` stubbed True. It
  pins the honest worst case -- one aged copy does go, `retention_actions` names it, the survivors
  are exactly the pre-collapse copies down to `min_keep`, and `latest` still resolves to a copy
  holding bytes. Round 1's version of this test used a test-local `keep_successful=1` and a
  non-tight disk, which is the shape the live record does not have;
- the notification payload carries `dump_size_bytes`/`dump_baseline_bytes` into
  `context.targets` on a passing night, and a **refused** night reports the same two sizes as
  fields, not only inside its error text.

`_patch_dump_pipeline` gained a `payload` argument that writes the compressor's output to the
destination handle production code opened -- the size check judges that file, so a test about
dump size has to say how big the dump came out. It defaults to `None`, which is what every
pre-existing test expects: that fake never wrote anything, leaving the dump at 0 bytes. The
`zstd --version` pre-flight goes through `subprocess.run`, not `Popen`, so the payload is
written exactly once.

    PYTHONPATH=$PWD pytest tests/test_orion_backup_databases.py -q   ->  106 passed, 2 skipped

The two skips are the host-has-no-`zstd` guards, the same two that skip on this branch's base.

## Limits, and what a review round changed

A sub-agent reviewed this change adversarially and four of its findings changed the code: the
floor (its finding that the ratio could blind itself), the fallback to older artifact names
(its finding that the check was built to skip the exact night a rename leaves blind), the two
baseline log lines that told an operator to hunt for deleted copies, and the claim in the
refusal text that retention "keeps the older ones", which is false on a tight disk.

What a review round on this branch changed in the code, and what is left after it:

- **Sustained decay was the gap; the pool-wide window closes most of it.** Round 1 compared each
  dump against three nights, which let a store losing about a third of itself nightly clear the
  ratio forever. The window is now `POSTGRES_DUMP_BASELINE_COPIES` -- the whole 14-copy pool -- so
  a nightly bleed is measured against the largest copy still in retention. What survives the fix:
  a decay slower than 75% of that pool's largest copy is still accepted, and a byte floor always
  ages. No number here is a substitute for a restore test.
- **The ratio still goes live unmeasured against a real completed copy, and I could not measure it
  myself.** The three sizes I quote are dumps that never finished -- they are bytes written before
  a timeout, not accepted copies -- and `/mnt/storage-warm` is mounted in no container I can read:
  `df` in mine and in `orion-athena-harness-governor` both report the container overlay, and
  `docker exec orion-athena-hub` is refused by the Docker door. `ls
  /mnt/storage-warm/backups/athena/db/postgres/snapshots` and one `du -h` of the newest copy is the
  measurement this needs before deploy, and it needs a mount or a role that has it.
- **A refused night on a tight disk does cost one aged copy.** `_disk_is_tight` is
  `free < total * MIN_FREE_FRACTION` (0.2) and `run_target_backup` prunes on a failed night only
  when it fires. My alert lane shows exactly that: the 12-29 failure deleted nothing, while 12-30
  and 12-31 each named one deleted Postgres snapshot -- so on those two nights the tight branch ran,
  under 20% free space. I cannot read `df` on that volume myself, so the tightness is inferred from
  the code's own branch condition plus what the notification recorded, not measured. A guard that
  refuses nightly on a disk that stays tight prunes down to `min_keep` (7) while writing nothing;
  what it must not do is let `latest` point at an empty frame, and that is what the new tight-disk
  test pins.
- **The alert's "newest good Postgres copy" can itself name an accepted collapse**: `_last_good_utc`
  names the newest snapshot directory, and a directory being there does not mean it holds data.
  Left alone deliberately: it is the notification's wording, and Postgres has no entry in
  `age_checks` at all (only `check_town_copy_age` is wired there, at 24 h). A Postgres copy-age
  check belongs in its own PR -- adding a second nightly alarm to this diff would make the guard's
  behaviour harder to judge, and it is the thing I would want next.
- Nothing here proves a restore, measures a whole dump's duration, or makes a timed-out dump
  succeed.
