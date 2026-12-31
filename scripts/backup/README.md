# Local `/mnt/scripts` backup and nightly database backups

Nightly hard-linked snapshots of `/mnt/scripts` into `/mnt/storage-warm`, with
local evidence and optional Orion failure alerts.

This folder is the operator-facing home for the runner. Full design:
[`docs/superpowers/specs/2026-05-09-local-mnt-scripts-backup-design.md`](../../docs/superpowers/specs/2026-05-09-local-mnt-scripts-backup-design.md).
Ops runbook (install/restore):
[`docs/operations/local-mnt-scripts-backup.md`](../../docs/operations/local-mnt-scripts-backup.md).

## Why this exists

`/mnt/scripts` and `/mnt/storage-warm` are host mounts (UUID/`fstab` per node).
There is no portable “copy the disk layout” backup. What we need is a
**local-first file-restore** copy of the scripts tree onto warm storage, with:

- restorable plain directories (not a opaque backup repo)
- incremental storage via hard links
- failure evidence that survives even when Orion is down
- no hardcoded disk UUIDs in the runner

## Design (short)

| Choice | Decision |
|--------|----------|
| Mechanism | `rsync -aHAX --numeric-ids --delete` with `--link-dest` after the first success |
| Destination | `/mnt/storage-warm/backups/<node-name>/mnt-scripts/` |
| Consistency | Best-effort live copy (v1 does **not** stop Orion services) |
| Retention | Keep the latest **14**, drop anything older than **14 days**, never go below **7** |
| Staging | Write to `snapshots/.incomplete-<run-id>/`, rename to `snapshots/<run-id>/` only on success |
| Identity | `<run-id>` = UTC timestamp to the second + PID (avoids same-second collisions) |
| Locking | Exclusive `backup.lock` under the backup root (dry-run skips the lock) |
| Alerts | On failure, optional POST to Orion Notify `/attention/request` |

Rejected for v1: `restic`, filesystem-native snapshots (Btrfs/ZFS/LVM), active
cross-node replication, bootable volume images, automatic restore.

## Layout on disk

```text
/mnt/storage-warm/backups/<node-name>/mnt-scripts/
  snapshots/<run-id>/          # completed snapshot (hard-linked tree)
  snapshots/.incomplete-.../   # in-flight or leftover (cleaned on next run start)
  latest -> snapshots/<run-id> # symlink updated only after success
  status/latest.json
  status/runs/<run-id>.json
  logs/<run-id>.log
  manifests/<run-id>.json
  backup.lock
```

## Files in this folder

| File | Role |
|------|------|
| `orion_backup_mnt_scripts.py` | CLI runner (stdlib + `rsync`) |
| `__init__.py` | Makes `scripts.backup` importable for tests |
| `README.md` | This document |

Systemd templates live under `deploy/systemd/`:

- `orion-backup-mnt-scripts.service`
- `orion-backup-mnt-scripts.timer` (03:15 **host local** time, `Persistent=true`)

Tests: `tests/test_orion_backup_mnt_scripts.py` (from repo root).

## Prerequisites

```bash
findmnt /mnt/scripts
findmnt /mnt/storage-warm
rsync --version
```

The backup root parent must be writable by the user that runs the job
(`/mnt/storage-warm` is often root-owned — use `sudo` for real mounts, matching
the systemd service).

## Usage

All commands from the **repo root**.

### Dry run (no copy, no lock)

```bash
sudo PYTHONPATH=. ./venv/bin/python scripts/backup/orion_backup_mnt_scripts.py --dry-run
```

Prints JSON with `base_root`, `previous_snapshot`, and the planned `rsync_command`.

### Manual run

```bash
sudo PYTHONPATH=. ./venv/bin/python scripts/backup/orion_backup_mnt_scripts.py
```

Inspect:

```bash
readlink -f /mnt/storage-warm/backups/$(hostname)/mnt-scripts/latest
jq . /mnt/storage-warm/backups/$(hostname)/mnt-scripts/status/latest.json
```

### Fixture / non-mount smoke

```bash
tmpdir="$(mktemp -d)"
mkdir -p "$tmpdir/source" "$tmpdir/target"
echo hello > "$tmpdir/source/hello.txt"
PYTHONPATH=. ./venv/bin/python scripts/backup/orion_backup_mnt_scripts.py \
  --source "$tmpdir/source" \
  --storage-warm "$tmpdir/target" \
  --node-name smoke-node \
  --no-require-mounts
```

### CLI flags

| Flag / env | Meaning |
|------------|---------|
| `--source` | Default `/mnt/scripts` |
| `--storage-warm` | Default `/mnt/storage-warm` |
| `--node-name` | Default hostname |
| `--keep-successful` | Default `14` |
| `--no-require-mounts` | Skip mount-point checks (fixtures / smoke) |
| `--dry-run` | Plan only; no lock, no rsync |
| `--notify-url` / `ORION_BACKUP_NOTIFY_URL` | Orion Notify attention endpoint. Default `http://localhost:7140/attention/request` for a real run; none with `--no-require-mounts`; an empty value turns it off |
| `--notify-token` / `ORION_BACKUP_NOTIFY_TOKEN` | Optional token header |
| `ORION_BACKUP_UNIT_TIMEOUT_SEC` | Only for a host whose **installed** unit differs from the copy in this checkout: state its `TimeoutStartSec` here, in systemd's own forms (`5h`, `90min`, `18000` -- all accepted). Without it the script reads `TimeoutStartSec` out of `deploy/systemd/orion-backup-databases.service`, which is a checkout and not what systemd kills the run with (Orion's container can read neither `systemctl` nor `/etc/systemd`). This ceiling is what the dump and every container stop/copy/start window are priced against, so an override that is ignored is worse than none. The shipped unit's `EnvironmentFile=-/etc/orion-backup-databases.env` is where the line goes -- stating it needs no unit reinstall |

### Install the nightly timer

```bash
sudo cp deploy/systemd/orion-backup-mnt-scripts.service /etc/systemd/system/
sudo cp deploy/systemd/orion-backup-mnt-scripts.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now orion-backup-mnt-scripts.timer
systemctl list-timers orion-backup-mnt-scripts.timer
```

If you previously installed units that pointed at
`scripts/orion_backup_mnt_scripts.py`, re-copy the service file and
`daemon-reload` so `ExecStart` uses `scripts/backup/...`.

Optional `/etc/orion-backup-mnt-scripts.env`:

```bash
ORION_BACKUP_NOTIFY_URL=http://localhost:7140/attention/request
ORION_BACKUP_NOTIFY_TOKEN=<token-if-required>
```

### Restore a file or directory

```bash
ls -1 /mnt/storage-warm/backups/$(hostname)/mnt-scripts/snapshots
sudo rsync -aHAX --numeric-ids \
  /mnt/storage-warm/backups/$(hostname)/mnt-scripts/snapshots/<run-id>/<relative-path> \
  /mnt/scripts/<restore-target>
```

Do not restore over live service trees without deciding whether services should
stop first. Do **not** copy another node’s `/etc/fstab` UUIDs — remount with the
destination node’s own disk IDs, then restore files.

## Failure behavior

1. Evidence JSON is written under `status/` and `manifests/` **before** notify.
2. `latest` is left pointing at the last successful snapshot.
3. Leftover `.incomplete-*` dirs are removed at the **start** of the next run.
4. If the run fails, the runner POSTs a critical
   attention request (`source_service=orion-backup`, `reason=backup_failed`).

## Tests

```bash
PYTHONPATH=. ./venv/bin/python -m pytest tests/test_orion_backup_mnt_scripts.py -q
```

---

## Nightly backups of the databases and Orion's own files (Postgres, FalkorDB, Chroma, orion-files)

`orion_backup_databases.py` -- a separate tool from the `/mnt/scripts` backup
above, because a live database data directory is not safe to `rsync`: files
mutate mid-copy (confirmed live 2026-07-24 -- a plain tar of Convex's
`db.sqlite3` failed with "file changed as we read it" while the backend was
running). Each target uses its own consistency-safe capture instead of a raw
file copy:

| Target | Capture method | Why |
|--------|-----------------|-----|
| Postgres | `docker exec -u postgres ... pg_dumpall`, piped through `docker exec -i ... zstd -3 -q -T0` to the destination file | Logical dump, always consistent regardless of concurrent writes; streamed rather than buffered in memory since a full cluster dump has been observed at 1.2GB+ live and only grows. zstd replaced `gzip` on 2026-11-05: with the cluster at 105GB the single-threaded host-side `gzip -6` (~105 MB/s measured) was the slowest stage in the pipeline and nightly runs started timing out against `POSTGRES_DUMP_TIMEOUT_SEC` (failed Nov 3/5, passed Nov 4 -- straddling the ceiling). zstd -3 measures ~695 MB/s on a raw stream and compresses *better* (101MB vs 200MB on a live sample); it runs inside the postgres container because the athena host has no zstd binary. Deliberately two separate `docker exec` processes piped at the OS level, not one `sh -c 'pg_dumpall | zstd'`: a shell pipe would collapse both exit codes into the pipeline's tail and hide a failed dump behind zstd's 0. The compressor's `docker exec` **must carry `-i`** -- without it Docker never forwards stdin, zstd reads an empty stream and exits 0 on a 13-byte frame while pg_dumpall's client dies of SIGPIPE (reproduced live 2026-11-05). Verification status: the full `capture_postgres` wiring ran end-to-end against a throwaway `postgres:15` container from the same image (dump -> `.zst` artifact -> `zstd -dc` restores to a valid cluster dump); the 695 MB/s figure is zstd's raw-stream rate, and docker attach copies ~620 MB/s per hop measured -- **end-to-end timing against the live 105GB cluster is UNVERIFIED until the next nightly run**. Ceiling history: 7200s was outgrown at 128 GB on 2026-12-29 and 2026-12-30 (issue #6063); only the 2026-12-30 night has a recorded byte count (21,421,039,616 compressed bytes, still growing when killed): 2026-12-29's was never recorded, because each night's manifest is readable only by root, so that one number says nothing about both nights. A full dump's duration is still unmeasured -- what is known is that the newest good copy is 2026-12-28 12:00 UTC, which shows a dump did finish under 7200s four days earlier, and that issue #6063 does not know whether 2026-12-29 was one slow night or the growth passing the ceiling. Per-night durations live in `/mnt/storage-warm/backups/$(hostname)/db/postgres/logs/<run-id>.log` and `/mnt/storage-warm/backups/$(hostname)/db/logs/<run-id>.log`, neither readable from Orion's container (no mount for the backup store). Raised to 10800s on 2026-12-31, leaving 3600s under `TimeoutStartSec=4h` for the other stores; the next bump needs a unit reinstall (sudo) or a method change — parallel dump, or leaving rebuildable bulk (`substrate_perception_embedding_baseline`, 36 GB of 128 GB, rebuildability unverified) out of the cluster dump |
| FalkorDB | `redis-cli BGSAVE`, poll `INFO persistence` for `rdb_bgsave_in_progress`/`rdb_last_bgsave_status`, then copy the resulting `dump.rdb`, and the logins `users.acl` (hashes, root only; a missing one is a warning) | Atomic point-in-time RDB snapshot; polling the explicit status fields (not just watching `LASTSAVE` change) avoids both false-negatives from `LASTSAVE`'s 1-second resolution and false-failures on a save that legitimately takes longer than a short fixed timeout |
| Chroma | `docker stop`, plain copy of the host bind-mount path, `docker start` | Chroma's per-collection index segments mutate on write with no CLI-accessible checkpoint API available here; an earlier version of this tool tried a live `sqlite3 .backup` for the metadata file only and left the segment files raw-copied, which doesn't actually solve the consistency problem for those files (and can leave a stale `-wal`/`-shm` sidecar next to a `.backup` output, corrupting restore) -- stopping for the copy window is simple and actually consistent. Three guards on the window, added 2026-12-31 in PR #6104 because raising the Postgres ceiling moved this window later into the night: the window is refused outright when the unit's `TimeoutStartSec` has less than `MIN_STOPPED_WINDOW_SEC` left (the container is never stopped with no room to bring it back); while a container is down a SIGTERM restarts it before the process dies; and a `docker start` that does not bring it back **raises**, so a store left stopped fails its target instead of being filed as captured. The third closes the oldest hole: the start used to log a WARNING and return, so a dark Chroma still counted as a successful night and a new snapshot was promoted for a store that was not running. The second one matters because `docker stop` is a durable stop -- a unit kill at `TimeoutStartSec` skips the `finally` that runs `docker start`, and `restart: unless-stopped` will not bring the container back, so the run would leave Chroma dark until someone walked over to the cabinet |

The `-u postgres` matters: since 2026-12-12 the database accepts a local login as
`postgres` only from the `postgres` OS user. Plain `docker exec` runs as root and gets
"Peer authentication failed". That failed the Postgres part of this backup on
2026-12-12, 12-13, 12-14 and 12-15.

### Orion's own files (`orion-files`)

One `orion-files.tar.gz` per night from `/mnt/orion-fcc`, the disk Orion writes to.
It holds `projects/`, `attachments/`, `dig/`, `docs/`, `look/`, `notes/`,
`reference-library/`, `self/` and `state/`, plus `body/` and `wiki/` once they exist. The target
fails if any of the first nine is missing or the disk is not mounted, so a lost
folder is never stored as a good backup. A folder that is
still there but was emptied gives a warning (see "Warnings"). Repo clones, worktrees, `past/` (repo exports that expire),
`scratch/` and `tmp/` are left out. It is a live copy: if a file changes while it is
read, the copy is kept and a warning goes in the status JSON and the message.

### Orion's memory notes (`orion-memory`)

One `orion-memory.tar.gz` per night with the `projects/*/memory` folders from the
governor's `/root/.claude` volume. Session transcripts (4.5 GB) and login files are
left out.

Restore one project (as root, into an empty folder first):

```bash
mkdir -p /tmp/orion-restore
sudo tar -C /tmp/orion-restore -xzpf /mnt/storage-warm/backups/<node>/db/orion-files/latest/orion-files.tar.gz projects/<project-id>
```

### Restoring a Postgres dump

The cluster dump is zstd-compressed on the way to disk (`pg_dumpall.sql.zst`):

```bash
docker exec -i orion-athena-sql-db zstd -dc \
  < /mnt/storage-warm/backups/<node>/db/postgres/latest/pg_dumpall.sql.zst \
  | docker exec -i -u postgres orion-athena-sql-db psql -U postgres
```

(`zstd` is not installed on the athena host — it ships in the postgres image, hence the `docker exec` on the decompress side. If you have zstd locally, `zstd -dc < file.zst | docker exec -i ...` works too.)

Snapshots written between 2026-09-02 and 2026-11-04 are gzip-compressed
(`pg_dumpall.sql.gz`) — use `gunzip -c` instead. Snapshots written before
2026-09-02 are uncompressed `pg_dumpall.sql` — pipe those straight from `cat`.
All three formats restore the same way otherwise. Both exit codes in the dump
pipeline are checked separately, because a compressor exits 0 after faithfully
compressing a *truncated* stream; trusting only the tail of the pipe would
store a partial dump as a healthy snapshot.

**Postgres dump size:** both exit codes being 0 says the dump ran, not that the
cluster held anything. A store that has lost its tables dumps fast, exits 0 twice,
and would be kept as the night's good copy — `latest` moves onto it and retention
ages out the older copies that still held the data. So `capture_postgres` weighs the
finished dump two ways and **refuses** the night if either rule fires:

- below `POSTGRES_DUMP_COLLAPSE_RATIO` (25%) of the largest copy in the last
  `POSTGRES_DUMP_BASELINE_COPIES` — the whole retention pool (14), deliberately not the
  3-copy `BASELINE_COPIES` window used for folders: a store losing about a third of
  itself a night clears three quarters of the copy it is compared to each night, so a
  3-copy window never sees the bleed and a pool-wide one does;
- below `POSTGRES_DUMP_MIN_BYTES` (1 GiB compressed), but only when some copy in that
  pool has itself cleared the floor. The floor is sized against this cluster rather than
  against an empty stream: three nights ran the dump to its ceiling after writing
  32,248,360,960 / 21,421,039,616 / 20,466,282,496 compressed bytes, so a completed dump
  here is at least ~20.4 GB and 1 GiB sits ~19x below that. The gate is what stops the
  floor refusing forever on a node whose dumps have always been smaller than it.

Refused rather than warned, because a failed night stores nothing and leaves `latest`
alone, while a stored collapse costs the restore points that cannot be rebuilt. The one
exception is the exception the job already had: a failed night deletes aged-out copies
when free space is under `MIN_FREE_FRACTION`, so on a nearly-full disk a refused night
still prunes down to `min_keep` — read from the alert lane, the failed Postgres nights of
2026-12-30 and 12-31 each deleted one aged copy while writing none (12-29 deleted none).

The window is copies carrying the same artifact name, because the dump has been
uncompressed, then gzip, then zstd and a size compared across a format switch could
read a compressor change as data loss. A night with no same-named copy falls back to the
largest copy under any `pg_dumpall.sql*` name, and on such a night the ratio **warns
instead of refusing**: no before/after byte counts for those switches are recorded
anywhere this job can read, and an uncompressed-to-compressed switch moves SQL text by
more than the 4x the ratio allows, so the rename night could otherwise discard a healthy
dump. The absolute floor is format-independent and still refuses. With no copy at all (a
new node's first dump) the size is logged and the night goes ahead: a size cannot be
judged against nothing.

Because a refused night writes nothing, the window does not turn over on its own: after
a real, intended purge, set `ORION_BACKUP_ALLOW_DUMP_COLLAPSE=1` for as many runs as it
takes to write `POSTGRES_DUMP_BASELINE_COPIES` new copies, and unset it afterwards — the
unit reads `EnvironmentFile=-/etc/orion-backup-databases.env`, so setting it there keeps
the check off forever. For that reason the knob is named in a warning on **every** run
that has it set, not only on a night that takes a collapsed copy because of it. And every
night, passed or refused, carries `dump_size_bytes`, `dump_baseline_bytes` and
`dump_baseline_note` in the notification's `context.targets` and in
`status/latest.json`, so the numbers can be read without mounting the disk that holds
`logs/<run_id>.log`.

**Postgres orphan cleanup:** before every dump attempt, and again if the dump
times out, the script runs `SELECT pg_terminate_backend(pid) FROM
pg_stat_activity WHERE application_name IN ('pg_dump', 'pg_dumpall') ...`
inside the container. This exists because `subprocess.run(cmd,
timeout=POSTGRES_DUMP_TIMEOUT_SEC)` only kills the local `docker exec` client
on timeout -- `docker exec` does not forward that signal into the container,
so the server-side dump backend kept running orphaned, holding
`AccessShareLock` on every table well past the script's own declared failure.
Confirmed live 2026-08-16/17/18: three consecutive nights left an orphan
running for 1+ hour, blocking all schema-init DDL repo-wide and, via
Postgres's FIFO lock-queue fairness, every plain read queued behind that DDL
too. If you're debugging an unrelated Postgres issue and notice this script's
log lines mention terminating a backend, that's expected routine cleanup, not
a sign of a new bug.

Chroma is a non-critical service (an internal vector store, not a user-facing
production data path), so the downtime during the 05:00 Mountain backup window is an acceptable trade for actual
consistency -- unlike Postgres/FalkorDB above, which stay fully up via their
own online-backup mechanisms.

Measured live 2026-07-24 against the real ~19.5GB Convex dataset: **about 4
minutes** of unavailability, not "a few seconds" as an earlier draft of this
doc assumed -- most of that is Convex's own cold-start cost after any
restart (bootstrapping 8 tables/21 indexes, then a vector/search index
backfill), not the copy itself. `docker inspect`'s health status correctly
reports `unhealthy` for the full duration; that's expected and resolves on
its own once `SearchIndexBoostrapWorker finished!` appears in the container
logs. Confirm this before assuming something broke.

Layout mirrors the `/mnt/scripts` backup, one level down per target:
`/mnt/storage-warm/backups/<node-name>/db/<target>/{snapshots,latest,status,logs,manifests}`,
plus a shared `db/backup.lock` and `db/status/latest.json` for the whole run.
Each target is pruned independently, since a text SQL dump and a ~20GB
Convex copy have very different reasonable retention windows.

### Retention policy

Three bounds, all on `prune_successful_snapshots`:

| Knob | Default | What it bounds |
|------|---------|----------------|
| `keep_successful` | 14 | Maximum snapshot **count** |
| `max_age_days` | 14 | Maximum snapshot **age** |
| `min_keep` | 7 | Floor: never delete below this, at any age |

A count is not a window. With one run per night `keep=14` looks like "14 days
retained", but every failed run stretches the retained set further back in
time. Confirmed live 2026-09-02: the postgres target held exactly 14 snapshots
spanning **17 days** (2026-08-13..2026-08-29, with a 4-day hole from the
08-16/17/18 failures) while falkordb and chroma -- which had not failed --
held 14 spanning exactly 14. `max_age_days` is what makes the window real.

`min_keep` is the floor that outranks the age window, and it is what makes it
safe to prune on a **failed** run. Retention used to be gated on the success
path, which meant a failure streak released no space at all -- the exact
condition under which the next run needs space most. The 2026-08-30..09-02
postgres failures sat on a 100%-full `/mnt/storage-warm` for four nights
without releasing a byte. The floor guarantees a long outage can never age out
every restore point.

In the database job, a failed target deletes old copies only when the disk has less
than 20% free. A failed night writes nothing, so on a roomy disk keeping them costs
nothing. Between 2026-12-12 and 12-15 the old rule deleted four Postgres copies on
nights that wrote none. The `/mnt/scripts` job still deletes by age on a failed night.

### Warnings

A run that kept its copies but logged a `WARNING` (a container that did not restart, a
file that changed mid-read, a folder with less than half the files it had last time)
sends a `warning` card that needs an ack, not a quiet `info`. `orion-files` writes
`file-counts.json` beside the archive for that last check. The next night compares with
the highest count in the last 3 copies, so an emptied folder warns on 3 nights. The
check never fails the backup: if it cannot run, that is a warning too.

### Manual run

```bash
sudo PYTHONPATH=. ./venv/bin/python scripts/backup/orion_backup_databases.py
sudo PYTHONPATH=. ./venv/bin/python scripts/backup/orion_backup_databases.py --only postgres falkordb
```

Root is required for the real run: the backup root under `/mnt/storage-warm`
is root-owned (same as the `/mnt/scripts` backup above). The systemd service below runs as root by default (no `User=` override),
matching this.

### Install the nightly timer

```bash
sudo cp deploy/systemd/orion-backup-databases.service /etc/systemd/system/
sudo cp deploy/systemd/orion-backup-databases.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now orion-backup-databases.timer
systemctl list-timers orion-backup-databases.timer
```

Runs at 05:00 Mountain time (`OnCalendar=*-*-* 05:00:00 America/Denver`; the host
clock is UTC, so this is 12:00 UTC in winter and 11:00 UTC in summer). Moved from
03:45 UTC on 2026-11-05: that is evening in Mountain time, and a running `pg_dump`
holds post-pull migrations and the deploys that need them. It no longer sits next to
the `/mnt/scripts` backup's 03:15 UTC slot, so the two jobs never contend for disk I/O.

### Notifications

Unlike the `/mnt/scripts` backup above (failure-only), this tool notifies on
**every run** via `--notify-url`/`ORION_BACKUP_NOTIFY_URL` (same env var
names, so it can share `/etc/orion-backup-databases.env`) -- a silent
success and a silent failure otherwise look identical from the outside.
Failures are `severity: critical` with `require_ack: true`; successes are
`severity: info` with `require_ack: false`, so a healthy run doesn't demand
attention, but a real record still lands in Orion Notify's `/attention`
history either way. A failure message says what failed, what was backed up fine
and when the newest good copy was taken, then quotes the tool's own error last.
Point it at Orion Notify's `/attention/request` endpoint
(confirmed live on port 7140):

```bash
sudo tee /etc/orion-backup-databases.env <<'EOF'
ORION_BACKUP_NOTIFY_URL=http://localhost:7140/attention/request
EOF
```

### Tests

```bash
PYTHONPATH=. ./venv/bin/python -m pytest tests/test_orion_backup_databases.py -q
```

### Known gaps (not yet covered)

- **Fuseki**: intentionally not included -- it's mid-decommission (see the
  Fuseki removal campaign), so a recurring nightly backup of a store being
  actively killed didn't seem worth building. A one-off manual archival
  snapshot before final teardown is a `docker exec ... tar` away if wanted,
  but isn't wired into this tool.
- **bus-mirror**: not a backup target -- it's a recording of about one day of
  bus traffic, model prompts included, not a database (see `services/orion-bus-mirror/README.md`).
  It stays out only while `MIRROR_DATA_DIR` is outside `/mnt/scripts`.

## Nightly checked copy of the AI Town

`orion_backup_ai_town.py` saves the live town, which runs on circe, onto athena. The town
keeps running while it does. Each night it:

1. asks circe for a Convex export and the server's settings, copies both here, and removes
   circe's copy;
2. checks that each file's SHA-256 here equals the one taken on circe;
3. loads the export into a throwaway server of the same version as the live one, exports it
   again, and checks that every table is identical, that the saved world has residents, and
   that there are at least 1,000 documents (an emptied town exports cleanly too). It also
   compares row counts with the kept copies: any table that lost over half its rows since the
   newest one gives a warning, and a town with under half the history of the fullest one (not
   counting the tables it trims on purpose) is refused. The first run compares with the count
   from the copy made by hand on 2026-12-24. Last, it refuses an export that mixes two moments:
   the town numbers its inputs, and the last one must match the town's own counter. (Only a
   warning when no input is waiting: `recoverFrozenEngine` leaves it that way. A new input the
   export missed looks the same then.);
4. keeps the copy, then writes its time to circe:
   `/mnt/telemetry/orion-circe/ai-town/backup-checked.txt`.

A copy that fails a check is not kept and its time is not written. The first run took 8.5
minutes (2026-12-25). It proves the data restores. It does not prove a full town starts from it.

**Where:** `/mnt/storage-lukewarm/backups/<node>/db/ai-town/`, laid out like the database copies,
with the same retention (14 copies, 14 days, never below 7). `server-images/` holds the exact
server version, because the registry no longer has it. The copy made by hand on 2026-12-24 is
in `/mnt/storage-lukewarm/backups/ai-town/`, and nothing here deletes it.

**When a loss was meant** (a reset, or a rule that trims history), every later copy is refused until
Juniper accepts it. The refusal prints the command. It writes the time and the rows left into `count-loss-from`
beside `snapshots/`, and loss is measured from there. No code edit, and the older copies stay. A rule
change that removes rows should say so in its pull request, so this is done with it.

**Keep the world from before a rule change.** Retention only deletes folders named by date, so a
copy under another name stays for good. Before Orion's first rule change goes live, on athena, in
`/mnt/storage-lukewarm/backups/<node>/db/ai-town/snapshots`:
`cp -a "$(ls -d [0-9]* | tail -1)" before-first-rule-change`

**An old copy stops a town deploy.** `services/orion-ai-town/scripts/pre_rebuild.sh` reads the
time on circe and refuses when it is missing or over 24 hours old. Take a fresh copy with the
manual command below, then deploy again. The copy needs the town's backend running: if it is
stopped, first run `scripts/safe_docker_build.sh orion-ai-town up -d --wait backend` on circe.
A deploy that skips `pre_rebuild.sh` misses this check.

**An old copy raises an alarm.** The database job above fails its run and sends the critical
card when the newest town copy is missing, over 24 hours old, or no longer the file that was checked. It runs from a systemd timer,
not from this job's crontab, so it notices when the town job never started.

Install (athena's crontab, no root needed; 10:00 UTC is two hours before the database job in
winter and one in summer):

```cron
0 10 * * * cd /mnt/scripts/Orion-Sapienform && PYTHONPATH=. PATH=/usr/local/bin:/usr/bin:/bin venv/bin/python scripts/backup/orion_backup_ai_town.py >> logs/orion-backup-ai-town.log 2>&1 # orion-backup-ai-town
```

Manual run, from the primary checkout:

```bash
PYTHONPATH=. venv/bin/python scripts/backup/orion_backup_ai_town.py
```

There is no override for a stale copy. Going without one is Juniper's call.

`server-images/` is never pruned. One file is about 200 MB, and there is one per server version.

Restoring into the live town replaces its world, so it needs Juniper's yes. Take a fresh copy
of the current world first if the server still answers. An export holds the tables and stored
files. It does not hold the functions, the settings (`server-settings.env` has those) or work
the server had scheduled. After the import, push the functions with `post_rebuild.sh`, and wake
the world as step 7 of `compact_convex_data.sh` does. On circe, with the chosen `export.zip`
copied into `upstream/`:

```bash
bash services/orion-ai-town/scripts/run_convex.sh import --replace-all -y export.zip
```

Tests: `PYTHONPATH=. venv/bin/python -m pytest tests/test_orion_backup_ai_town.py -q`
