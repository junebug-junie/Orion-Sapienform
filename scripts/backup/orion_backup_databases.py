#!/usr/bin/env python3
"""Nightly backups for the live database backends (Postgres, FalkorDB, Chroma)
and Orion's own files on /mnt/orion-fcc.

Reuses the same shape as orion_backup_mnt_scripts.py (staged snapshot dir,
atomic rename on success, retention, status/manifest JSON, failure notify)
but each target has its own consistency-safe capture method instead of a
single rsync, because a live database data directory is not safe to rsync
while it is being written -- confirmed live: a plain tar of Convex's
db.sqlite3 failed with "file changed as we read it" while the backend was
running. See scripts/backup/README.md for the full per-target rationale.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from scripts.backup.orion_backup_mnt_scripts import (
    DEFAULT_MAX_AGE_DAYS,
    DEFAULT_MIN_KEEP,
    DEFAULT_NOTIFY_URL,
    _update_latest_symlink,
    _utc_iso,
    _write_json_atomic,
    acquire_lock,
    cleanup_incomplete_snapshots,
    parse_snapshot_age_utc,
    prune_successful_snapshots,
    send_crash_notification,
    snapshot_timestamp,
)

DEFAULT_STORAGE_WARM = Path("/mnt/storage-warm")
DEFAULT_KEEP_SUCCESSFUL = 14
# The AI Town copy is made by its own job (orion_backup_ai_town.py, athena's crontab).
# This job only checks its age: a job that never starts cannot report itself.
TOWN_BACKUP_DISK = Path("/mnt/storage-lukewarm")
TOWN_COPY_MAX_AGE_HOURS = 24
DEFAULT_SUBPROCESS_TIMEOUT_SEC = 300
# pg_dumpall duration grows with the live database's size (17GB and climbing as of
# 2026-07-30; the last 5 nightly runs took 166s/168s/233s/266s/312s+, finally
# exceeding DEFAULT_SUBPROCESS_TIMEOUT_SEC and failing the whole backup run on
# 2026-07-30). A logical dump has no natural upper bound the way a fixed-size
# snapshot does, so this gets its own generous timeout instead of sharing the
# 300s default used for fast operations elsewhere in this script.
#
# Bumped 1800s -> 5400s (tripled) on 2026-08-18: the database kept growing
# past what the 1800s ceiling above was sized for and nightly runs started
# failing on this timeout again. deploy/systemd/orion-backup-databases.
# service's TimeoutStartSec was widened in the same change so the outer
# service-level timeout doesn't just become the next place this fails.
#
# Bumped 5400s -> 7200s on 2026-11-05 alongside the gzip -> zstd switch:
# with the cluster at 105GB, nightly runs straddled the 5400s ceiling and
# failed 2 of the last 3 nights (Nov 3/5) with "gzip timed out after 5400".
# The real fix is the compressor (see capture_postgres), but the ceiling
# gets headroom too, and TimeoutStartSec in the systemd service was widened
# to 4h in the same change -- same coupling as 2026-08-18.
#
# Bumped 7200s -> 10800s on 2026-12-31 (issue #6063): at 128 GB the cluster
# outgrew 7200s two nights running (2026-12-29, 2026-12-30). Only the 2026-12-30
# night has a recorded byte count -- it wrote 21,421,039,616 compressed bytes and
# was still growing when killed (issue #6063, 2026-12-31 comment); the 2026-12-29
# night's count was never recorded, because each night's manifest is readable only
# by root, so that one number is not evidence about both nights. A full dump's
# true duration is therefore still unmeasured: the newest good copy is from
# 2026-12-28 12:00 UTC, which shows a dump did finish under 7200s four days ago,
# and issue #6063 records that it is not known whether 2026-12-29 was one slow
# night or the growth passing the ceiling. 10800s is a guess, not a measurement.
# This ceiling has now been outgrown three times (1800 -> 5400 -> 7200). The
# unit's TimeoutStartSec still covers the new value with 3600s of margin for
# falkordb/chroma/orion-files, so no unit reinstall (sudo) is needed for this
# bump -- but that margin is thin, and it is asserted in
# tests/test_orion_backup_databases.py rather than left to this comment: the NEXT
# bump must widen TimeoutStartSec in the same change, or stop being a bump -- dump
# in parallel, or leave rebuildable bulk (substrate_perception_embedding_
# baseline alone is 36 GB of the 128 GB, rebuildability unverified) out of
# the nightly cluster dump.
POSTGRES_DUMP_TIMEOUT_SEC = 10800

# The unit's own ceiling sits above every ceiling in this file: at
# TimeoutStartSec systemd sends SIGTERM to this process and the run dies
# wherever it happens to stand, however much headroom the step running at the
# time thinks it has. The number is read from the unit file in this checkout
# rather than repeated here, so a change to one half of the coupling shows up as
# a failing test (test_dump_ceiling_and_stopped_window_fit_the_shipped_unit)
# instead of a silently shrinking margin.
#
# Read this limitation with the same care: the unit file in a checkout is not
# the unit systemd installed, and Orion's container can read neither
# `systemctl` nor /etc/systemd (issue #6104 review, question 2). A host whose
# installed unit differs sets ORION_BACKUP_UNIT_TIMEOUT_SEC so the margin this
# script reports is the margin the host actually has.
UNIT_FILE = Path(__file__).resolve().parents[2] / "deploy" / "systemd" / "orion-backup-databases.service"
UNIT_TIMEOUT_START_SEC_FALLBACK = 14400
# systemd's clock starts when the unit starts; this one starts when the
# interpreter got here, so a remaining budget measured from process start is a
# little generous. The slack below pays for that, and is the reason
# MIN_STOPPED_WINDOW_SEC is not exactly two subprocess timeouts.
UNIT_CLOCK_SLACK_SEC = 60
PROCESS_START_MONOTONIC = time.monotonic()
# The least this script will accept in the unit's remaining budget before it is
# willing to stop a container for a copy: `docker stop` and `docker start` each
# get DEFAULT_SUBPROCESS_TIMEOUT_SEC, plus the slack above. What happens between
# them -- the copy -- has never been timed for Chroma's data dir, so this is a
# floor on the stop/start pair and NOT a bound on the whole window. A kill
# mid-copy is covered by the SIGTERM guard in capture_stopped_container_tree,
# not by this number.
MIN_STOPPED_WINDOW_SEC = 2 * DEFAULT_SUBPROCESS_TIMEOUT_SEC + UNIT_CLOCK_SLACK_SEC


def systemd_timespan_sec(value: str) -> int | None:
    """Seconds for the time forms these unit files use; None for anything else.

    Accepts a bare count of seconds and the suffixes this repo's unit files and
    systemd's own notation use -- `30s`, `90min`, `4h`. `infinity`, a compound
    `1h 30min` and anything unparseable return None rather than a guess, because
    every value this coupling has been sized against has been finite.
    """
    value = value.strip()
    if value.isdigit():
        return max(1, int(value))
    for suffix, factor in (("min", 60), ("h", 3600), ("s", 1)):
        if value.endswith(suffix) and value[: -len(suffix)].isdigit():
            return max(1, int(value[: -len(suffix)]) * factor)
    return None


def unit_timeout_start_sec(unit_file: Path | None = None) -> int:
    """The unit's own ceiling in seconds, from the unit file in this checkout.

    Never raises: a night that cannot find its unit file still has to run, so an
    unreadable or unparseable file falls back to the value the unit ships with.

    Read this together with the comment on UNIT_FILE: the file in a checkout is
    not the unit systemd installed, and Orion's container can read neither
    `systemctl` nor /etc/systemd (issue #6104, question 2). A host whose
    installed unit differs says so in ORION_BACKUP_UNIT_TIMEOUT_SEC, which is
    read by the SAME rules as the unit file -- so `5h` works there as well as
    `18000`. It has to: the value a person types into an env file is systemd's
    own notation, and an override this script silently ignored would have the
    host report the checkout's ceiling as if it were the installed one, which is
    the exact mistake the override exists to prevent. The shipped unit's
    `EnvironmentFile=-/etc/orion-backup-databases.env` is where that line goes,
    so stating it needs no unit reinstall.
    """
    override = os.environ.get("ORION_BACKUP_UNIT_TIMEOUT_SEC")
    if override:
        parsed = systemd_timespan_sec(override)
        if parsed is not None:
            return parsed
        # A malformed override costs the night nothing: use the unit file.
    path = UNIT_FILE if unit_file is None else unit_file
    try:
        text = path.read_text()
    except OSError:
        return UNIT_TIMEOUT_START_SEC_FALLBACK
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("TimeoutStartSec="):
            continue
        parsed = systemd_timespan_sec(stripped.split("=", 1)[1])
        return parsed if parsed is not None else UNIT_TIMEOUT_START_SEC_FALLBACK
    return UNIT_TIMEOUT_START_SEC_FALLBACK


def unit_margin_after_dump_sec(unit_timeout_sec: int | None = None) -> int:
    """What the dump ceiling leaves for every other store in the same unit."""
    ceiling = unit_timeout_start_sec() if unit_timeout_sec is None else unit_timeout_sec
    return ceiling - POSTGRES_DUMP_TIMEOUT_SEC


def unit_budget_remaining_sec(unit_timeout_sec: int | None = None) -> float:
    """Seconds left in the unit's ceiling for this run, measured from process start."""
    ceiling = unit_timeout_start_sec() if unit_timeout_sec is None else unit_timeout_sec
    return ceiling - (time.monotonic() - PROCESS_START_MONOTONIC)

# The dump's own name, and the line below which a completed dump is refused as a copy of
# the cluster. Name it once: the artifact has already been pg_dumpall.sql, then
# pg_dumpall.sql.gz, then zstd, and the collapse check weighs a night against copies that
# carry this same name wherever it can (see _dump_collapse_error).
POSTGRES_DUMP_NAME = "pg_dumpall.sql.zst"
# How many earlier copies a night is weighed against. Deliberately NOT BASELINE_COPIES (3),
# which is the emptied-folder window in capture_orion_files: a 3-copy window cannot see a
# store that loses about a third of itself every night, because each night still clears
# three quarters of the copy it is compared to. The whole retention pool is used instead, so
# a slow bleed stays visible until the copy it started from ages out of retention.
POSTGRES_DUMP_BASELINE_COPIES = DEFAULT_KEEP_SUCCESSFUL
# A dump under this share of the largest copy in that pool fails the target instead of being
# kept. Both pipeline exit codes can be 0 while the cluster holds nothing: a store that
# lost its tables dumps fast, exits 0 twice, and -- if kept -- moves `latest` onto the
# near-empty copy while retention ages out the older copies that still held the data.
# Those cannot be restored, which is why this one check refuses rather than warns: a refused
# night writes nothing and leaves `latest` where it was. It does not keep the older copies
# for free on this box -- read from my own alert lane on 2026-12-31, the failed Postgres
# nights of 12-30 and 12-31 each deleted one aged copy while writing none (0 on 12-29), which
# is the MIN_FREE_FRACTION branch in run_target_backup firing. min_keep is the floor under it.
POSTGRES_DUMP_COLLAPSE_RATIO = 0.25
# And an absolute floor, fired only when some copy in that pool has itself cleared the floor.
# Sized against this cluster from the alert lane, read 2026-12-31: three nights ran the dump
# to its ceiling after writing 32,248,360,960 / 21,421,039,616 / 20,466,282,496 compressed
# bytes, so a completed dump here is at least ~20.4 GB and 1 GiB sits ~19x below that. The
# first version of this constant was 4096 bytes -- about five million times below this
# cluster's dumps, so it could only ever catch an empty stream (zstd writes a 13-byte frame
# for one and exits 0). The floor is gated on a baseline that clears it because a node whose
# dumps have always been smaller than this has lost nothing, and this check must not be the
# reason such a node can never keep a copy.
POSTGRES_DUMP_MIN_BYTES = 1024 * 1024 * 1024
# What to weigh against on the night an artifact-name change leaves no same-named copy. The
# dump was pg_dumpall.sql, then .sql.gz, then .zst. No before/after byte counts for those
# switches are recorded anywhere I can read -- no container in reach mounts
# /mnt/storage-warm/backups -- and an uncompressed-to-compressed switch moves SQL text by
# well over the 4x this ratio tolerates, so a cross-format baseline warns rather than
# refuses. The absolute floor still applies on such a night: it does not depend on what
# format the other copies were written in.
POSTGRES_DUMP_LEGACY_GLOB = "pg_dumpall.sql*"
POSTGRES_DUMP_COLLAPSE_OK_ENV = "ORION_BACKUP_ALLOW_DUMP_COLLAPSE"
# The nightly postgres dump is expected to land one copy per night. check_postgres_copy_age
# fails the run when the newest copy is older than this, so a job that quietly stops
# producing postgres copies is caught even though the capture itself can only report what it
# tried. One day of slack matches TOWN_COPY_MAX_AGE_HOURS; the newest copy's age is measured
# from the run start stamped in its folder name, so this fires on the second straight missed
# night, not the first.
POSTGRES_COPY_MAX_AGE_HOURS = 24

ORION_FILES_ROOT = Path("/mnt/orion-fcc")
# Folders on Orion's own disk that hold the only copy of something Orion made
# (issue #4475). Every folder that exists today is required: if one vanished and
# the night still passed, retention would age out the last copies that held it.
# body/ is optional only because nothing has written it yet. Repo clones, worktrees,
# scratch and tmp on the same disk are left out: code work is pushed to GitHub, and
# the clones are large. So is past/, which holds repo exports that can be rebuilt
# and expire after a day.
ORION_FILES_REQUIRED = (
    "projects", "attachments", "dig", "docs", "look", "notes",
    "reference-library", "self", "state",
)
ORION_FILES_OPTIONAL = ("body", "wiki")


FILE_COUNTS_NAME = "file-counts.json"
BASELINE_COPIES = 3
# Below this share of free space, a failed run still deletes aged-out copies.
MIN_FREE_FRACTION = 0.2


@dataclass(frozen=True)
class TargetOutcome:
    name: str
    status: str
    snapshot_path: str | None
    error_summary: str | None
    retention_actions: list[str]
    # When the newest good copy was taken. Set on failure only: it is what tells
    # the reader of the alert how much would be lost today.
    last_good_utc: str | None = None
    # A kept copy can still carry a problem, such as a file that changed mid-read.
    warnings: list[str] | None = None
    # The dump's own size and the baseline it was weighed against, on every night -- not
    # only on a refused one. send_backup_notification puts these in `context.targets`, which
    # is the lane I can actually read (notify_requests); the per-run log at
    # logs/<run_id>.log sits under /mnt/storage-warm, which no container of mine mounts.
    dump_size_bytes: int | None = None
    dump_baseline_bytes: int | None = None
    # How that baseline was chosen -- same artifact name or an older one, how many copies,
    # or why there was nothing to weigh against. Without it the number above can be read as
    # more comparable than it is.
    dump_baseline_note: str | None = None


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    status: str
    node_name: str
    started_at_utc: str
    finished_at_utc: str
    storage_warm_path: str
    targets: list[dict[str, Any]]
    log_path: str
    manifest_path: str
    notification_attempt: dict[str, Any] | None


def _target_root(storage_warm: Path, node_name: str, target_name: str) -> Path:
    return storage_warm / "backups" / node_name / "db" / target_name


def _run(
    cmd: list[str], *, log: list[str], timeout: int = DEFAULT_SUBPROCESS_TIMEOUT_SEC
) -> subprocess.CompletedProcess:
    log.append("$ " + " ".join(cmd))
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def validate_environment(storage_warm: Path, *, require_mount: bool = True) -> None:
    """Fail loudly before writing anything if storage-warm isn't actually
    mounted -- otherwise a missing mount silently falls through to whatever
    filesystem backs the parent directory (root, in production), which is
    exactly the phantom-mount failure mode this whole backup system exists
    to protect against."""
    if not storage_warm.exists():
        raise RuntimeError(f"storage-warm path does not exist: {storage_warm}")
    if require_mount and not storage_warm.is_mount():
        raise RuntimeError(f"storage-warm path must be a mount point: {storage_warm}")
    if not os.access(storage_warm, os.W_OK | os.X_OK):
        raise RuntimeError(f"storage-warm path is not writable: {storage_warm}")


def _chmod_tree_owner_only(root: Path) -> None:
    """Backup artifacts (a full Postgres cluster dump, in plaintext) must not
    be world- or group-readable by default -- restrict after writing rather
    than relying on umask alone, since this runs as root and the resulting
    files would otherwise inherit whatever the process umask happens to be."""
    for path in root.rglob("*"):
        if path.is_dir():
            path.chmod(0o700)
        else:
            path.chmod(0o600)
    root.chmod(0o700)


# --- per-target capture -----------------------------------------------------

def _postgres_exec(container: str, pg_user: str) -> list[str]:
    """docker exec as the OS user that matches the database user.

    Since 2026-12-12 the container's pg_hba.conf has `local all postgres peer`:
    a local login as postgres is accepted only from the postgres OS user. Plain
    `docker exec` runs as root and is refused ("Peer authentication failed"),
    which failed this backup on 2026-12-12 through 2026-12-15.
    """
    return ["docker", "exec", "-u", pg_user, container]


def _terminate_stale_pg_dump_backends(*, container: str, pg_user: str, log: list[str]) -> None:
    """Best-effort: terminate any pg_dump/pg_dumpall backend still alive inside
    the container, from this run or a prior one.

    `subprocess.run(cmd, timeout=...)` on a `docker exec ... pg_dumpall` command
    only kills the local `docker exec` client process when it times out --
    `docker exec` does not forward that signal into the container, so the
    server-side dump backend keeps running orphaned. Confirmed live
    2026-08-16/17/18: three consecutive nights left an orphaned `pg_dump`
    backend (application_name=pg_dump, per pg_stat_activity) holding
    AccessShareLock on every table for 1+ hour past this script's own 30-minute
    timeout, which blocked all schema-init DDL repo-wide -- and, via Postgres's
    FIFO lock-queue fairness, every plain read queued behind that DDL too, not
    just writes.

    Runs as a query against pg_stat_activity, not the locked user tables, so it
    is not itself blocked by the lock storm it is trying to clear. Never
    raises -- a failed cleanup attempt must not mask the real capture error (on
    the timeout path) or block a normal run (on the pre-flight path).

    Blast radius: this terminates ANY pg_dump/pg_dumpall backend in the
    container, not just ones this script started -- acceptable on this
    dedicated Orion Postgres container, but it would also kill a concurrent
    manual admin dump if one happened to be running.
    """
    cmd = [
        *_postgres_exec(container, pg_user), "psql", "-U", pg_user, "-d", "postgres", "-tAc",
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
        "WHERE application_name IN ('pg_dump', 'pg_dumpall') AND pid <> pg_backend_pid();",
    ]
    try:
        proc = _run(cmd, log=log, timeout=30)
    except subprocess.TimeoutExpired:
        log.append("WARNING: stale pg_dump backend cleanup itself timed out")
        return
    if proc.returncode != 0:
        log.append(f"WARNING: stale pg_dump backend cleanup failed: {proc.stderr.decode(errors='replace')[:300]}")
    else:
        terminated = [line for line in proc.stdout.decode(errors="replace").splitlines() if line.strip()]
        if terminated:
            log.append(f"terminated stale pg_dump backend(s): {terminated}")


def _require_container_zstd(*, container: str, log: list[str]) -> None:
    """Fail fast if the container has no zstd.

    Same reasoning as the old host-side `shutil.which("gzip")` check: the dump
    is only useful if it can actually be compressed, and finding that out after
    pg_dumpall has already opened a cluster-wide read wastes the whole dump.
    Checked inside the container because that is where zstd runs -- the athena
    host has no zstd binary (confirmed live 2026-11-05).
    """
    try:
        proc = _run(["docker", "exec", container, "zstd", "--version"], log=log, timeout=30)
    except subprocess.TimeoutExpired as exc:
        # A wedged daemon hangs docker exec; without this the bare
        # TimeoutExpired escapes instead of the RuntimeError the caller's
        # manifest path expects, same as _terminate_stale_pg_dump_backends guards.
        raise RuntimeError(
            f"zstd probe in container {container} timed out (wedged docker daemon?)"
        ) from exc
    if proc.returncode != 0:
        # Not "zstd binary not found": a stopped or restarting container also
        # fails this probe ("No such container" / "is not running"), and naming
        # only the missing-binary cause sends the operator to the wrong fix.
        raise RuntimeError(
            f"zstd probe failed in container {container} (rc {proc.returncode}): "
            f"{proc.stderr.decode(errors='replace')[:300]}"
        )


@dataclass(frozen=True)
class DumpWeighing:
    """What the dump-size guard saw, whether or not it refused.

    Carried out of the capture on every night, so a passed night holds the same two numbers
    as a refused one and they reach notify_requests as `context.targets` instead of living
    only in the run log on a disk I cannot read.
    """

    size_bytes: int
    baseline_bytes: int | None
    baseline_note: str
    error: str | None = None


class DumpCollapseError(RuntimeError):
    """A dump refused for its size. Carries the weighing so the refusal path can put the
    same two numbers in the notification that a passed night does -- the refused night is
    the one where they are worth reading, and a raise cannot also return them."""

    def __init__(self, message: str, weighing: DumpWeighing) -> None:
        super().__init__(message)
        self.weighing = weighing


def _dump_metrics(weighing: DumpWeighing) -> dict[str, Any]:
    """The dump-size fields this weighing contributes to a TargetOutcome."""
    return {
        "dump_size_bytes": weighing.size_bytes,
        "dump_baseline_bytes": weighing.baseline_bytes,
        "dump_baseline_note": weighing.baseline_note,
    }


def _dump_collapse_error(dest_file: Path, *, snapshots_dir: Path, log: list[str]) -> DumpWeighing:
    """Why this dump is too small to keep as a copy of the cluster, if it is.

    Checking both exit codes says the dump ran to its end. It does not say the cluster had
    anything in it: a store that lost its tables dumps fast, exits 0 twice, and reads as a
    healthy snapshot -- zstd writes a 13-byte frame for an empty stream and exits 0. The
    damage follows the recorded success: `latest` moves onto the near-empty copy and the
    older copies that still held the data age out of retention. So this fails the target
    rather than warning about it. A failed night stores nothing and leaves `latest` alone,
    and run_target_backup keeps the old copies on a failure, deleting aged-out ones only
    when the disk is tight -- which is the one condition under which a refused night does
    still lose copies, so no message here claims otherwise. That branch was live on this box:
    read from my alert lane on 2026-12-31, the failed Postgres nights of 12-30 and 12-31 each
    deleted one aged copy while writing none, and 12-29 deleted none.

    Two rules, both against what this node's own dumps have weighed:

    - below POSTGRES_DUMP_COLLAPSE_RATIO of the largest of the last
      POSTGRES_DUMP_BASELINE_COPIES copies. That window is the whole retention pool, not the
      3-copy BASELINE_COPIES window used for folders: a store losing about a third of itself
      a night clears three quarters of the copy it is compared to every night, so a 3-copy
      window never sees it and a pool-wide one does.
    - below POSTGRES_DUMP_MIN_BYTES, but only when some copy in that pool has itself cleared
      the floor. The gate keeps the floor from stranding a node whose dumps have always been
      smaller than it; it does not weaken the case the floor exists for, because a refused
      copy never enters the pool, so a window of collapsed copies cannot quietly become the
      baseline that excuses the next one.

    Copies carrying POSTGRES_DUMP_NAME form the window, because the artifact was
    uncompressed, then gzip, then zstd and a size compared across a format switch could read
    a compressor change as data loss. A night with no same-named copy falls back to the
    largest copy under any pg_dumpall.sql name, and on such a night the ratio warns instead of
    refusing: no before/after byte counts for those switches are recorded anywhere I can read,
    and an uncompressed-to-compressed switch moves SQL text by more than the 4x this ratio
    allows, so the rename night could otherwise refuse a healthy dump. The floor is not format
    dependent and still refuses. With no copy at all, nothing here fails: a size cannot be
    judged against nothing, and the check must not be the reason a new node never gets its
    first copy.

    The window turns over only as new copies are written, so a real, intended purge needs the
    env override on each of the next POSTGRES_DUMP_BASELINE_COPIES runs, not one.
    """
    size = dest_file.stat().st_size if dest_file.exists() else 0
    priors = sorted(snapshots_dir.glob(f"[0-9]*/{POSTGRES_DUMP_NAME}"))[-POSTGRES_DUMP_BASELINE_COPIES:]
    across_formats = False
    if not priors:
        priors = sorted(snapshots_dir.glob(f"[0-9]*/{POSTGRES_DUMP_LEGACY_GLOB}"))[-POSTGRES_DUMP_BASELINE_COPIES:]
        across_formats = bool(priors)
    sizes: list[int] = []
    unreadable = 0
    for prior in priors:
        try:
            sizes.append(prior.stat().st_size)
        except OSError as exc:
            unreadable += 1
            log.append(f"WARNING: could not read the size of the copy in {prior.parent.name}: {exc}")
    if not sizes:
        why = (
            f"{unreadable} earlier copies are here and none of their sizes could be read"
            if unreadable
            else "no earlier dump beside this one to weigh it against"
        )
        log.append(f"WARNING: dump size {size} bytes not compared: {why}, so this night is not judged on size")
        return DumpWeighing(size_bytes=size, baseline_bytes=None, baseline_note=why)
    biggest = max(sizes)
    note = (
        f"largest of {len(sizes)} copies in the last {POSTGRES_DUMP_BASELINE_COPIES}"
        + (" under an older artifact name" if across_formats else " under this artifact name")
    )
    log.append(f"dump size: {size} compressed bytes against {biggest} in the {note}")
    # The floor only means something beside a copy that cleared it. A pool of small copies is
    # not evidence that this cluster lost anything -- it may never have held more.
    floor_applies = biggest >= POSTGRES_DUMP_MIN_BYTES
    under_floor = floor_applies and size < POSTGRES_DUMP_MIN_BYTES
    under_ratio = size < biggest * POSTGRES_DUMP_COLLAPSE_RATIO
    if across_formats and under_ratio and not under_floor:
        # Only the ratio is uncomparable across a format switch. The floor is an absolute
        # number of bytes, so a rename night cannot be a hole an empty dump walks through.
        log.append(
            f"WARNING: {size} bytes is under {POSTGRES_DUMP_COLLAPSE_RATIO:.0%} of {biggest}, but every copy beside it "
            "is under an older artifact name, so those two sizes are not comparable; this night is kept on a warning. "
            "Re-read it against a copy written under the current artifact name before taking either side."
        )
        return DumpWeighing(size_bytes=size, baseline_bytes=biggest, baseline_note=note)
    if not (under_floor or under_ratio):
        if not floor_applies:
            log.append(
                f"WARNING: the largest copy beside this one is {biggest} bytes, under the "
                f"{POSTGRES_DUMP_MIN_BYTES}-byte floor, so the floor cannot judge this node's dumps and only the "
                "ratio was checked"
            )
        return DumpWeighing(size_bytes=size, baseline_bytes=biggest, baseline_note=note)
    measured = f"{biggest} bytes in the {note}"
    if under_floor and under_ratio:
        against = f"under the {POSTGRES_DUMP_MIN_BYTES}-byte floor and under {POSTGRES_DUMP_COLLAPSE_RATIO:.0%} of the {measured}"
    elif under_floor:
        against = f"under the {POSTGRES_DUMP_MIN_BYTES}-byte floor, though it clears the ratio against the {measured}"
    else:
        against = f"under {POSTGRES_DUMP_COLLAPSE_RATIO:.0%} of the {measured}"
    reason = (
        f"postgres dump wrote {size} compressed bytes, {against}. This reads as a store that lost its contents "
        "rather than a cluster that shrank: the copy is refused, so `latest` stays on the newest copy that still "
        "holds the data, and retention leaves the older copies alone unless the disk is tight (a failed night "
        "deletes aged-out copies only below MIN_FREE_FRACTION free space). Before running again, check that this "
        "run names the container holding the databases and that those databases are still there. If the cluster "
        "really did lose that much, take the copy anyway by setting "
        f"{POSTGRES_DUMP_COLLAPSE_OK_ENV}=1 for as many runs as it takes to write "
        f"{POSTGRES_DUMP_BASELINE_COPIES} new copies -- "
        "the window this compares against turns over only as new copies land -- and unset it afterwards: this "
        "job reads an EnvironmentFile, so leaving it there keeps the check off forever."
    )
    if os.environ.get(POSTGRES_DUMP_COLLAPSE_OK_ENV, "").strip().lower() in {"1", "true", "yes"}:
        log.append(f"WARNING: {POSTGRES_DUMP_COLLAPSE_OK_ENV} is set, so the collapsed dump is kept anyway: {reason}")
        return DumpWeighing(size_bytes=size, baseline_bytes=biggest, baseline_note=note)
    return DumpWeighing(size_bytes=size, baseline_bytes=biggest, baseline_note=note, error=reason)


def capture_postgres(dest_dir: Path, *, container: str, pg_user: str, log: list[str]) -> dict[str, Any]:
    """pg_dumpall inside the running container -- logical dump, always
    consistent regardless of concurrent writes, unlike a raw data-dir copy.

    Streams stdout straight to the destination file instead of buffering it
    in memory: a full cluster dump has been observed at 1.2GB+ live and only
    grows, so capturing it as a Python bytes object first would double peak
    memory for no reason.

    Returns the size the dump wrote and the baseline it was weighed against, so a
    passed night carries those numbers into the notification too, not only a refused one.
    """
    # The escape hatch's USE is loud and its presence is not. This job reads an
    # EnvironmentFile, so a knob left set turns the size check off quietly on every night
    # after. Say it once per run, before anything else can fail: a dump that dies at its
    # ceiling never reaches _dump_collapse_error, and without this the knob would be
    # invisible in the one lane I can read.
    if os.environ.get(POSTGRES_DUMP_COLLAPSE_OK_ENV, "").strip().lower() in {"1", "true", "yes"}:
        log.append(
            f"WARNING: {POSTGRES_DUMP_COLLAPSE_OK_ENV} is set for this run, so a collapsed dump would be kept "
            "without a refusal. Unset it once the runs that need it are done -- this job reads an EnvironmentFile, "
            "so leaving it there keeps the check off forever."
        )
    # Say so on the night the coupling breaks, not only in the failure text: a
    # dump ceiling the unit cannot carry does not fail here, it fails later, in
    # whichever store happens to be running when systemd kills the process.
    margin = unit_margin_after_dump_sec()
    if margin < MIN_STOPPED_WINDOW_SEC:
        log.append(
            f"WARNING: POSTGRES_DUMP_TIMEOUT_SEC={POSTGRES_DUMP_TIMEOUT_SEC} leaves {margin} s of this unit's "
            f"{unit_timeout_start_sec()} s TimeoutStartSec for the other stores, under the {MIN_STOPPED_WINDOW_SEC} s "
            "a stopped-container copy needs. Widen TimeoutStartSec in the same change (needs sudo), or the other "
            "stores become the next thing this fails on."
        )
    # Clear any backend orphaned by a prior run's timeout before starting a new
    # dump -- see _terminate_stale_pg_dump_backends for why this can happen.
    _require_container_zstd(container=container, log=log)
    _terminate_stale_pg_dump_backends(container=container, pg_user=pg_user, log=log)
    dest_dir.mkdir(parents=True)
    dest_file = dest_dir / POSTGRES_DUMP_NAME
    cmd = [*_postgres_exec(container, pg_user), "pg_dumpall", "-U", pg_user]
    # -i is load-bearing, not decoration: without it Docker never forwards
    # stdin to the in-container zstd, which then reads an empty stream, writes
    # a 13-byte empty frame, and exits 0 while pg_dumpall's client dies of
    # SIGPIPE (rc -13). Reproduced live on athena 2026-11-05.
    # -T0 lets zstd use the container's cores; measured ~620 MB/s per docker
    # attach hop, so the stream copy is not the bottleneck (detoast is), but
    # parallel compression is free headroom either way.
    comp_cmd = ["docker", "exec", "-i", container, "zstd", "-3", "-q", "-T0"]
    log.append("$ " + " ".join(cmd) + " | " + " ".join(comp_cmd) + f" > {dest_file}")
    dump: subprocess.Popen | None = None
    comp: subprocess.Popen | None = None
    # pg_dumpall's stderr goes to a temp file rather than a pipe: it is being
    # read only after the compressor finishes, and a pipe deep enough to fill
    # its buffer would deadlock the dump against a compressor still waiting on
    # stdin.
    with tempfile.TemporaryFile() as dump_err_file:
        try:
            with dest_file.open("wb") as fh:
                dump = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=dump_err_file)
                try:
                    # zstd runs *inside* the container, not on the host: athena
                    # has no zstd binary on PATH (confirmed live 2026-11-05),
                    # but the postgres image ships one. Two separate docker-exec
                    # processes piped at the OS level -- deliberately not one
                    # `sh -c 'pg_dumpall | zstd'` inside the container, because
                    # that would collapse both exit codes into the pipeline's
                    # tail and lose pg_dumpall's failure (see below).
                    comp = subprocess.Popen(
                        comp_cmd, stdin=dump.stdout, stdout=fh, stderr=subprocess.PIPE
                    )
                finally:
                    # Drop our own handle so the compressor sees EOF when pg_dumpall exits.
                    dump.stdout.close()
                # One deadline shared across both waits, not two full
                # timeouts in series: communicate() plus wait() at
                # POSTGRES_DUMP_TIMEOUT_SEC each would allow 2x10800s, which
                # exceeds the service's TimeoutStartSec=4h and lets a hung
                # pg_dumpall client after compressor EOF eat the whole unit
                # window before systemd kills it, starving falkordb/chroma.
                dump_started = time.monotonic()
                _, comp_err = comp.communicate(timeout=POSTGRES_DUMP_TIMEOUT_SEC)
                remaining = POSTGRES_DUMP_TIMEOUT_SEC - (time.monotonic() - dump_started)
                dump.wait(timeout=max(1, round(remaining)))
        except BaseException as exc:
            # Not just TimeoutExpired: if starting the compressor raises
            # (FileNotFoundError, or OSError on fork), pg_dumpall is already
            # running and would be left behind entirely. Killing the local
            # docker-exec client is not enough on its own -- see
            # _terminate_stale_pg_dump_backends for why the server-side backend
            # survives it and holds locks on every table, which is the
            # documented 2026-08-16/17/18 lock storm.
            for proc in (comp, dump):
                if proc is not None:
                    proc.kill()
            _terminate_stale_pg_dump_backends(container=container, pg_user=pg_user, log=log)
            partial = dest_file.stat().st_size if dest_file.exists() else 0
            dest_file.unlink(missing_ok=True)
            if isinstance(exc, subprocess.TimeoutExpired):
                raise RuntimeError(
                    f"postgres dump hit its {POSTGRES_DUMP_TIMEOUT_SEC} s limit after writing {partial} compressed "
                    "bytes; if it was still growing, raise POSTGRES_DUMP_TIMEOUT_SEC -- but check the coupling "
                    f"first: TimeoutStartSec={unit_timeout_start_sec()} in "
                    "deploy/systemd/orion-backup-databases.service (the checkout's copy; the installed unit is what "
                    f"kills this run) leaves {unit_margin_after_dump_sec()} s for the other stores, and widening it "
                    "needs sudo. The duration of a full dump is still unmeasured: see issue #6063."
                ) from exc
            raise
        dump_err_file.seek(0)
        dump_err = dump_err_file.read()
    # Both exit codes are checked, and pg_dumpall's on its own account: the
    # compressor exits 0 after faithfully compressing a *truncated* stream, so
    # a dump that died halfway would otherwise be stored as a healthy snapshot
    # and only be discovered at restore time.
    failures = []
    if dump.returncode != 0:
        failures.append(
            f"pg_dumpall failed ({dump.returncode}): {dump_err.decode(errors='replace')[:500]}"
        )
    if comp.returncode != 0:
        failures.append(f"zstd failed ({comp.returncode}): {comp_err.decode(errors='replace')[:500]}")
    if failures:
        # Sweep here too, not only on the exception path: a compressor that
        # exits early kills the local docker-exec client while the *server-side*
        # pg_dump backend survives it and holds locks on every table until the
        # next night's pre-flight sweep -- the documented 2026-08-16/17/18 lock
        # storm. A non-zero returncode without an exception (e.g. SIGPIPE -13)
        # is exactly that case.
        _terminate_stale_pg_dump_backends(container=container, pg_user=pg_user, log=log)
        dest_file.unlink(missing_ok=True)
        raise RuntimeError("; ".join(failures))
    # Exit codes 0 twice is not evidence the cluster still holds anything -- see
    # _dump_collapse_error. Checked last, so a dump that genuinely failed keeps its own
    # reason instead of being blamed on its size.
    weighing = _dump_collapse_error(dest_file, snapshots_dir=dest_dir.parent, log=log)
    if weighing.error:
        dest_file.unlink(missing_ok=True)
        raise DumpCollapseError(weighing.error, weighing)
    return _dump_metrics(weighing)


def capture_falkordb(
    dest_dir: Path,
    *,
    container: str,
    data_dir_in_container: str,
    log: list[str],
    bgsave_deadline_sec: int = 300,
) -> None:
    """BGSAVE first for an atomic point-in-time RDB snapshot, then copy the
    resulting dump.rdb out -- do not rsync/cp a live RDB file mid-write.

    Polls `INFO persistence` for rdb_bgsave_in_progress/rdb_last_bgsave_status
    rather than just watching LASTSAVE change: LASTSAVE has 1-second
    resolution and BGSAVE always updates it on completion (even with zero
    dirty keys), but INFO's explicit in-progress/status fields remove any
    ambiguity and let a large save run past a short fixed timeout.
    """
    dest_dir.mkdir(parents=True)
    proc = _run(["docker", "exec", container, "redis-cli", "BGSAVE"], log=log)
    if proc.returncode != 0:
        raise RuntimeError(f"BGSAVE failed: {proc.stderr.decode(errors='replace')[:500]}")
    deadline = time.monotonic() + bgsave_deadline_sec
    while True:
        info = _run(["docker", "exec", container, "redis-cli", "INFO", "persistence"], log=log).stdout.decode(
            errors="replace"
        )
        fields = dict(
            line.split(":", 1) for line in info.splitlines() if ":" in line and not line.startswith("#")
        )
        if fields.get("rdb_bgsave_in_progress") == "0":
            if fields.get("rdb_last_bgsave_status") != "ok":
                raise RuntimeError(f"BGSAVE finished with status={fields.get('rdb_last_bgsave_status')!r}")
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"BGSAVE did not complete within {bgsave_deadline_sec}s")
        time.sleep(1)
    proc = _run(
        ["docker", "cp", f"{container}:{data_dir_in_container}/dump.rdb", str(dest_dir / "dump.rdb")],
        log=log,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"docker cp of dump.rdb failed: {proc.stderr.decode(errors='replace')[:500]}")
    # The logins (password hashes). Without them a restore brings the graphs back and locks their readers out.
    # A missing file is a warning, not a failed backup: the graphs above are saved.
    logins = dest_dir / "users.acl"
    try:
        proc = _run(["docker", "cp", f"{container}:{data_dir_in_container}/users.acl", str(logins)], log=log)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode(errors="replace")[:200])
        logins.chmod(0o600)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        log.append(f"WARNING: FalkorDB's logins (users.acl) not copied: {exc}")


def container_mount_source(container: str, destination: str, *, log: list[str]) -> Path:
    """Host folder the running container actually mounts at `destination`.

    The backup follows the live mount rather than a hardcoded path, so moving a
    store's data dir (Chroma -> /mnt/graphdb/chroma, 2026-10-11) can't leave the
    nightly backup copying a stale or missing folder.
    """
    proc = _run(["docker", "inspect", "-f", "{{json .Mounts}}", container], log=log)
    if proc.returncode != 0:
        raise RuntimeError(f"docker inspect failed: {proc.stderr.decode(errors='replace')[:500]}")
    for mount in json.loads(proc.stdout.decode() or "[]") or []:
        if mount.get("Destination") == destination and mount.get("Source"):
            return Path(mount["Source"])
    raise RuntimeError(f"{container} has no mount at {destination}")


# The container this process stopped for a copy, held while it is down. A signal
# handler takes no arguments, so the guard reads this dict. Updated in place
# because the handler must see changes made after it was installed.
_STOPPED_FOR_COPY: dict[str, Any] = {}


def _restart_container_on_sigterm(signum: int, frame: Any) -> None:
    """Do not let a systemd kill leave one of my containers stopped.

    At TimeoutStartSec systemd sends SIGTERM, and the default action is to die
    where we stand. Dying inside the copy window below means the `finally` that
    runs `docker start` never runs, and the container stays down: `docker stop`
    is a durable stop, so `restart: unless-stopped` does not bring it back, and
    nothing else in this run notices. For Chroma that is my recall going dark
    until someone walks over to the cabinet, which is worse than the failed
    night the kill was going to report anyway.

    Raising here rather than exiting inside the handler is deliberate: the raise
    unwinds into that `finally`, which is the one place that knows how to start
    the container back up (with its logging and its own failure path intact).

    What the shipped unit actually does on a kill shapes the rest of this guard.
    deploy/systemd/orion-backup-databases.service sets neither KillMode nor
    TimeoutStopSec, so it runs on systemd's defaults: `KillMode=control-group`
    signals every process in the unit, and after the stop timeout (systemd's
    default 90 s) the whole group gets SIGKILL. Two consequences, both load
    bearing: the `docker stop` client running when the signal lands is killed
    with us (which is why the window is guarded from before the stop, not after
    it), and the `docker start` this guard needs is spawned afterwards, so it is
    not part of that signal and can run to completion. Nothing sends a second
    SIGTERM after the first -- SIGKILL is what follows -- so the branch below
    that stands down mid-restart serves whoever else can signal a process:
    `systemctl stop`, a manual kill, a supervisor. And a SIGKILL landing
    mid-start would end the start without putting the container back: the 90 s
    systemd gives the stop is this restart's real budget, not a backstop.
    """
    if _STOPPED_FOR_COPY.get("restarting"):
        # The restart is already running. Interrupting a restart is exactly how
        # a container stays stopped, so a signal arriving during it stands down
        # and lets the start finish.
        return
    raise SystemExit(128 + int(signum))


def _restart_after_copy(container: str, log: list[str]) -> bool:
    """`docker start` a container this capture stopped. True only if it came back.

    The `restarting` flag goes up before the call so a SIGTERM arriving
    mid-restart is ignored (see _restart_container_on_sigterm) instead of
    unwinding out of the one step that puts my Chroma back.

    Returns whether the container is confirmed running again rather than raising:
    the caller may already be unwinding a copytree failure, and raising from here
    would replace that error with this one. The caller decides what to do with
    the answer, and a container left down is never allowed to look like a
    successful night.
    """
    _STOPPED_FOR_COPY["restarting"] = True
    restarted = False
    try:
        start_proc = _run(["docker", "start", container], log=log)
        if start_proc.returncode != 0:
            # Surface this loudly rather than swallowing it under whatever
            # copytree exception (if any) is already propagating -- a
            # container that didn't come back up is worse than a failed
            # backup.
            log.append(
                f"WARNING: docker start failed to restart {container} after backup; {container} IS DOWN now "
                f"and needs `docker start {container}` by hand. Nothing else in this run will bring it back: "
                "a durable `docker stop` is not covered by `restart: unless-stopped`."
            )
        else:
            log.append(f"restarted {container} after its copy window")
            restarted = True
    finally:
        _STOPPED_FOR_COPY.pop("stop_requested", None)
        _STOPPED_FOR_COPY.pop("restarting", None)
    return restarted


def capture_stopped_container_tree(
    dest_dir: Path,
    *,
    container: str,
    host_path: Path,
    log: list[str],
    stop_timeout_sec: int = 30,
    min_window_sec: int = MIN_STOPPED_WINDOW_SEC,
) -> None:
    """Stop the container, plain-copy its data directory, restart it.

    Used for stores with no safe online-backup mechanism available to this
    tool (Convex's data dir mixes a SQLite file with live RocksDB-style
    segment files that have no CLI-accessible checkpoint API here; Chroma
    similarly has per-collection index segments that mutate on write).
    Copying any of that raw while the process is live risks tearing exactly
    like the sqlite-only case already confirmed live for Convex. Stopping
    for the copy window is the simple, actually-consistent alternative --
    both of these are non-critical services where a few seconds of downtime
    during the 05:00 Mountain backup window is an acceptable trade, unlike Postgres/
    FalkorDB above which stay up via their own online-backup mechanisms.

    Three guards on the window itself, all added on 2026-12-31 because raising
    POSTGRES_DUMP_TIMEOUT_SEC to 10800s moved this window later into the night,
    closer to the unit's own kill (issue #6063, PR #6104): the window is refused
    outright when the unit has less than `min_window_sec` left; while the
    container is down a SIGTERM restarts it before the process dies; and a
    `docker start` that does not bring the container back raises here rather than
    returning, so a store left stopped can never be recorded as a captured one.
    """
    remaining = unit_budget_remaining_sec()
    if remaining < min_window_sec:
        # Refusing costs this store one night of copies, which is recoverable.
        # Entering the window without room costs the running service, which is
        # not: so this is not a trade to make quietly, and the target fails loudly.
        raise RuntimeError(
            f"refusing to stop {container} for its copy: the unit's TimeoutStartSec has about {remaining:.0f} s left "
            f"and the stop/copy/start window needs at least {min_window_sec} s. {container} is left running. Run "
            "this target on its own (`--only <target>`, which gets a fresh unit budget of its own) or move the "
            "dump ceiling off the unit's back."
        )
    dest_dir.mkdir(parents=True)
    if not host_path.exists():
        raise RuntimeError(f"host path does not exist: {host_path}")
    previous_handler: Any = None
    guarded = False
    try:
        previous_handler = signal.signal(signal.SIGTERM, _restart_container_on_sigterm)
        guarded = True
    except ValueError:
        # Only the main thread may hold a handler. The budget check above still
        # applies; without the guard a kill inside this window leaves the
        # container stopped, which is the whole thing the guard exists to stop.
        log.append(f"WARNING: cannot guard {container} against SIGTERM outside the main thread")
    restarted = True
    try:
        # Set before the stop, not after: if the client is killed while
        # `docker stop` runs, the daemon finishes stopping the container anyway
        # and the outer finally below is what starts it again.
        _STOPPED_FOR_COPY["stop_requested"] = container
        stop_proc = _run(["docker", "stop", "-t", str(stop_timeout_sec), container], log=log)
        if stop_proc.returncode != 0:
            # The daemon reported a failure rather than a kill reaching us, so
            # this keeps the behaviour the window had before the guard: no start.
            _STOPPED_FOR_COPY.pop("stop_requested", None)
            raise RuntimeError(f"docker stop failed: {stop_proc.stderr.decode(errors='replace')[:500]}")
        try:
            shutil.copytree(host_path, dest_dir, dirs_exist_ok=True)
        finally:
            restarted = _restart_after_copy(container, log)
    finally:
        if guarded:
            signal.signal(signal.SIGTERM, previous_handler)
        if _STOPPED_FOR_COPY.get("stop_requested") == container:
            # Stopped, and no start ran: the client died between the stop and
            # the copy (or between the copy and the start). Restart it.
            restarted = _restart_after_copy(container, log)
        _STOPPED_FOR_COPY.pop("stop_requested", None)
        _STOPPED_FOR_COPY.pop("restarting", None)
    if not restarted:
        # The copy went fine and the container is down. That is the one outcome
        # this window must never report as a good night: the silence costs my
        # recall until someone walks over to the cabinet, and the snapshot this
        # call would have promoted is a copy of a store that is not running.
        # Failing the target throws the new snapshot away, alerts through the
        # run's own notification, and leaves the previous night's copy newest.
        raise RuntimeError(
            f"copied {container} but `docker start` did not bring it back: {container} is DOWN and needs "
            f"`docker start {container}` by hand. This target fails so the last good snapshot stays the newest "
            "one; nothing else in this run will restart the container."
        )


@dataclass(frozen=True)
class Target:
    name: str
    # A capture may hand back per-target numbers for the notification -- capture_postgres
    # returns the dump size and the baseline it was weighed against. The others return nothing.
    capture: Callable[[Path, list[str]], "dict[str, Any] | None"]
    keep_successful: int = DEFAULT_KEEP_SUCCESSFUL
    max_age_days: int | None = DEFAULT_MAX_AGE_DAYS
    min_keep: int = DEFAULT_MIN_KEEP


def _tar_folders(dest_dir: Path, name: str, *, root: Path, folders: list[str], log: list[str]) -> None:
    """GNU tar exits 1 for "file changed as we read it" and still writes a whole
    archive, so 1 is logged as a warning and kept; 2 is a real error."""
    dest_dir.mkdir(parents=True)
    proc = _run(
        ["tar", "-C", str(root), "-czf", str(dest_dir / name), "--", *folders], log=log, timeout=1800
    )
    stderr = proc.stderr.decode(errors="replace")[:500]
    if proc.returncode == 1:
        log.append(f"WARNING: files changed while being copied: {stderr}")
    elif proc.returncode != 0:
        raise RuntimeError(f"tar failed ({proc.returncode}): {stderr}")


def _warn_if_emptied(dest_dir: Path, *, root: Path, folders: list[str], log: list[str]) -> None:
    """Warn when a folder holds less than half the files it had in a recent copy.

    A wiped folder still exists, so the missing-folder check cannot see it. It compares
    with the highest count in the last BASELINE_COPIES copies, so one wipe warns on that
    many nights, not only the first. The archive is already written when this runs, so
    nothing here may raise: a failed check must not cost the night its copy.
    """
    try:
        counts = {name: sum(1 for p in (root / name).rglob("*") if p.is_file()) for name in folders}
        before: dict[str, int] = {}
        for path in sorted(dest_dir.parent.glob(f"[0-9]*/{FILE_COUNTS_NAME}"))[-BASELINE_COPIES:]:
            try:
                for name, count in json.loads(path.read_text()).items():
                    before[name] = max(before.get(name, 0), int(count))
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                log.append(f"WARNING: could not read the file counts in {path.parent.name}: {exc}")
        for name, count in sorted(before.items()):
            if counts.get(name, 0) * 2 < count:
                log.append(f"WARNING: {name}/ has {counts.get(name, 0)} files; a recent copy had {count}")
        (dest_dir / FILE_COUNTS_NAME).write_text(json.dumps(counts, sort_keys=True) + "\n")
    except OSError as exc:
        log.append(f"WARNING: the emptied-folder check failed: {exc}")


def capture_orion_files(
    dest_dir: Path,
    *,
    root: Path = ORION_FILES_ROOT,
    required: tuple[str, ...] = ORION_FILES_REQUIRED,
    optional: tuple[str, ...] = ORION_FILES_OPTIONAL,
    require_mount: bool = True,
    log: list[str],
) -> None:
    """One tar.gz of Orion's own folders, owners and modes kept.

    A live copy: Orion may write while tar reads. An unmounted disk or a missing required folder fails
    the target, so neither can be stored as a good empty backup.
    """
    if require_mount and not root.is_mount():
        raise RuntimeError(f"{root} is not mounted")
    missing = [name for name in required if not (root / name).is_dir()]
    if missing:
        raise RuntimeError(f"not found under {root}: {', '.join(missing)}")
    present = [name for name in optional if (root / name).is_dir()]
    absent = sorted(set(optional) - set(present))
    if absent:
        log.append(f"not present, skipped: {', '.join(absent)}")
    copied = [*required, *present]
    log.append(f"copied: {', '.join(copied)}")
    _tar_folders(dest_dir, "orion-files.tar.gz", root=root, folders=copied, log=log)
    _warn_if_emptied(dest_dir, root=root, folders=[*required, *present], log=log)


def capture_orion_memory(dest_dir: Path, *, claude_home: Path, log: list[str]) -> None:
    """Orion's own memory notes: projects/*/memory under the governor's .claude.

    They live in a Docker volume that nothing else copies. Session transcripts
    beside them (4.5 GB) and login files are left out.
    """
    folders = sorted(
        str(p.relative_to(claude_home)) for p in claude_home.glob("projects/*/memory") if any(p.iterdir())
    )
    if not folders:
        raise RuntimeError(f"no memory notes found under {claude_home}/projects")
    _tar_folders(dest_dir, "orion-memory.tar.gz", root=claude_home, folders=folders, log=log)


def default_targets() -> list[Target]:
    return [
        Target(
            "postgres",
            lambda dest, log: capture_postgres(
                dest, container="orion-athena-sql-db", pg_user="postgres", log=log
            ),
        ),
        Target(
            "falkordb",
            lambda dest, log: capture_falkordb(
                dest,
                container="orion-athena-falkordb",
                data_dir_in_container="/var/lib/falkordb/data",
                log=log,
            ),
        ),
        Target(
            "chroma",
            lambda dest, log: capture_stopped_container_tree(
                dest,
                container="orion-athena-vector-db",
                host_path=container_mount_source("orion-athena-vector-db", "/chroma/chroma", log=log),
                log=log,
            ),
        ),
        Target("orion-files", lambda dest, log: capture_orion_files(dest, log=log)),
        Target(
            "orion-memory",
            lambda dest, log: capture_orion_memory(
                dest,
                claude_home=container_mount_source("orion-athena-harness-governor", "/root/.claude", log=log),
                log=log,
            ),
        ),
        # The AI Town (Convex, on circe) has its own job: orion_backup_ai_town.py.
        # check_town_copy_age below alerts when that job stops producing copies.
    ]


def _last_good_utc(snapshots_dir: Path) -> str | None:
    """Capture time of the newest completed snapshot. Reads the folders, not the
    `latest` link, which can be stale or missing while good copies remain."""
    if not snapshots_dir.is_dir():
        return None
    times = [parse_snapshot_age_utc(p.name) for p in snapshots_dir.iterdir() if p.is_dir()]
    newest = max((t for t in times if t), default=None)
    return _utc_iso(newest) if newest else None


def check_town_copy_age(
    *, disk: Path = TOWN_BACKUP_DISK, node_name: str | None = None, now: dt.datetime | None = None,
    require_mount: bool = True,
) -> TargetOutcome:
    """Fail when the newest checked AI Town copy is missing or over 24 hours old."""
    snapshots = _target_root(disk, node_name or socket.gethostname(), "ai-town") / "snapshots"
    newest = error = None
    try:
        if require_mount and not disk.is_mount():
            error = f"{disk} is not mounted, so the town copies cannot be read; this says nothing about the town job"
        else:
            newest = _last_good_utc(snapshots)
        if newest:
            copy = max(p for p in snapshots.iterdir() if p.is_dir() and parse_snapshot_age_utc(p.name))
            recorded = json.loads((copy / "checked.json").read_text())["sha256"]["export.zip"]
            with (copy / "export.zip").open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != recorded:
                    error = f"the newest copy of the town, {copy}, is not the file that was checked"
    except (OSError, ValueError, KeyError, TypeError) as exc:  # a broken town disk must not lose the record of the databases just saved
        error = f"could not read the newest copy under {snapshots}: {exc!r}"
    if newest is None:
        error = error or f"no checked copy of the town under {snapshots}"
    else:
        age = (now or dt.datetime.now(dt.timezone.utc)) - dt.datetime.fromisoformat(newest.replace("Z", "+00:00"))
        if age > dt.timedelta(hours=TOWN_COPY_MAX_AGE_HOURS):
            error = (
                f"the newest checked copy of the town is {age.total_seconds() / 3600:.0f} hours old; "
                "town deploys are refused until scripts/backup/orion_backup_ai_town.py passes"
            )
    return TargetOutcome(
        name="ai-town", status="failure" if error else "success", snapshot_path=None,
        error_summary=error, retention_actions=[], last_good_utc=newest,
    )


def check_postgres_copy_age(
    *, disk: Path = DEFAULT_STORAGE_WARM, node_name: str | None = None, now: dt.datetime | None = None,
    require_mount: bool = True,
) -> TargetOutcome:
    """Fail when the newest Postgres copy is missing or over 24 hours old.

    The capture itself fails the night the dump is refused, but it cannot notice a job that
    quietly stops producing postgres copies at all: this reads the snapshot folders directly,
    the same way check_town_copy_age does, so a postgres target that writes nothing for more
    than a day is caught here instead of being visible only as an absence in the pool. The
    check measures age, not size -- a fresh empty dump is the job of the collapse guard in
    capture_postgres, which needs a copy beside it to weigh against; an age check cannot see
    an empty copy that is nonetheless the newest one."""
    snapshots = _target_root(disk, node_name or socket.gethostname(), "postgres") / "snapshots"
    newest = error = None
    try:
        if require_mount and not disk.is_mount():
            error = f"{disk} is not mounted, so the postgres copies cannot be read; this says nothing about the backup job"
        else:
            newest = _last_good_utc(snapshots)
    except (OSError, ValueError) as exc:  # a broken storage disk must not lose the record of the databases just saved
        error = f"could not read the newest copy under {snapshots}: {exc!r}"
    if newest is None:
        error = error or f"no postgres copy under {snapshots}"
    else:
        age = (now or dt.datetime.now(dt.timezone.utc)) - dt.datetime.fromisoformat(newest.replace("Z", "+00:00"))
        if age > dt.timedelta(hours=POSTGRES_COPY_MAX_AGE_HOURS):
            error = (
                f"the newest postgres copy is {age.total_seconds() / 3600:.0f} hours old; "
                "the nightly postgres dump is not producing copies -- check scripts/backup/orion_backup_databases.py"
            )
    return TargetOutcome(
        name="postgres-age", status="failure" if error else "success", snapshot_path=None,
        error_summary=error, retention_actions=[], last_good_utc=newest,
    )


def _disk_is_tight(path: Path) -> bool:
    usage = shutil.disk_usage(path)
    return usage.free < usage.total * MIN_FREE_FRACTION


def run_target_backup(
    target: Target,
    *,
    storage_warm: Path,
    node_name: str,
    run_id: str,
) -> tuple[TargetOutcome, list[str]]:
    root = _target_root(storage_warm, node_name, target.name)
    snapshots_dir = root / "snapshots"
    incomplete = snapshots_dir / f".incomplete-{run_id}"
    final = snapshots_dir / run_id
    latest = root / "latest"
    log: list[str] = []
    metrics: dict[str, Any] = {}
    try:
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        cleanup_incomplete_snapshots(snapshots_dir)
        if final.exists():
            raise RuntimeError(f"snapshot already exists: {final}")
        metrics = target.capture(incomplete, log) or {}
        _chmod_tree_owner_only(incomplete)
        incomplete.replace(final)
        _update_latest_symlink(latest, final)
        status = "success"
        snapshot_path: str | None = str(final)
        error_summary = None
    except Exception as exc:  # noqa: BLE001 - captured into evidence, not swallowed
        status = "failure"
        snapshot_path = None
        error_summary = str(exc)
        # A refusal on dump size carries its weighing on the exception, so the two numbers
        # land in the notification on the refused night too and not only in its error text.
        weighing = getattr(exc, "weighing", None)
        if isinstance(weighing, DumpWeighing):
            metrics = _dump_metrics(weighing)
        if incomplete.exists():
            shutil.rmtree(incomplete, ignore_errors=True)
    # After a failed capture, old copies are deleted only if the disk is short of
    # space. A failed night writes nothing, so keeping them costs nothing, and while
    # no new copy can be written each one is a restore point that will not come back
    # (2026-12-12..15 deleted four postgres copies this way). On a nearly full disk
    # the old rule stands: the 2026-08-30..09-02 outage was a full disk that a failed
    # run never freed. min_keep is the floor in both cases.
    try:
        if status == "failure" and not _disk_is_tight(storage_warm):
            retention_actions = []
        else:
            retention_actions = prune_successful_snapshots(
                snapshots_dir,
                keep=target.keep_successful,
                max_age_days=target.max_age_days,
                min_keep=target.min_keep,
            )
    except Exception as exc:  # noqa: BLE001 - must not mask the capture error
        retention_actions = []
        # Still a failed target: retention breaking is how the disk fills up,
        # and `status` is what drives the run's notification and exit code.
        status = "failure"
        if error_summary is None:
            error_summary = f"retention failed: {exc}"
    log_path = root / "logs" / f"{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(log) + "\n")
    return (
        TargetOutcome(
            name=target.name,
            status=status,
            snapshot_path=snapshot_path,
            error_summary=error_summary,
            retention_actions=retention_actions,
            last_good_utc=_last_good_utc(snapshots_dir) if status == "failure" else None,
            warnings=[line for line in log if line.startswith("WARNING")] or None,
            dump_size_bytes=metrics.get("dump_size_bytes"),
            dump_baseline_bytes=metrics.get("dump_baseline_bytes"),
            dump_baseline_note=metrics.get("dump_baseline_note"),
        ),
        log,
    )


def send_backup_notification(
    outcome: RunOutcome, *, notify_url: str | None, notify_token: str | None
) -> dict[str, Any]:
    """Notify on every run, not just failures -- a silent success and a
    silent failure look identical from the outside otherwise. Failures
    demand an ack (critical); successes are informational only."""
    if not notify_url:
        return {"attempted": False, "ok": False, "reason": "notify_url_not_configured"}
    target_names = ", ".join(t["name"] for t in outcome.targets)
    if outcome.status == "failure":
        # What broke and how old the newest good copy is come first; the tool's own
        # error text is quoted last and labelled, so a name inside it (a login, a
        # path) doesn't read as something this message is reporting about.
        failed = [t for t in outcome.targets if t["status"] == "failure"]
        worked = [t["name"] for t in outcome.targets if t["status"] != "failure"]
        lines = [f"Nightly backup on {outcome.node_name}: {', '.join(t['name'] for t in failed)} FAILED."]
        lines.append(f"Backed up fine: {', '.join(worked) or 'nothing'}.")
        for t in failed:
            lines.append(f"Newest good {t['name']} copy: {t.get('last_good_utc') or 'none found'}.")
        for t in failed:
            lines.append(f"Error from {t['name']}: {(t['error_summary'] or 'none recorded').strip()}")
        lines.append(f"Run: {outcome.run_id}")
        reason = "db_backup_failed"
        severity = "critical"
        require_ack = True
    else:
        lines = [f"Nightly backup completed on {outcome.node_name} (run_id={outcome.run_id}): {target_names}"]
        # A warning can be a container left stopped or a half-empty folder. Notify shows
        # nothing to anyone for an info success, so it has to ask for a look.
        warned = any(t.get("warnings") for t in outcome.targets)
        reason = "db_backup_succeeded_with_warnings" if warned else "db_backup_succeeded"
        severity = "warning" if warned else "info"
        require_ack = warned
    for t in outcome.targets:
        lines.extend(f"{t['name']}: {w}" for w in t.get("warnings") or [])
    message = "\n".join(lines)
    payload = {
        "source_service": "orion-backup",
        "reason": reason,
        "severity": severity,
        "message": message,
        "require_ack": require_ack,
        "context": {"run_id": outcome.run_id, "targets": outcome.targets, "manifest_path": outcome.manifest_path},
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(notify_url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    if notify_token:
        request.add_header("X-Orion-Notify-Token", notify_token)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return {"attempted": True, "ok": 200 <= response.status < 300, "status": response.status}
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"attempted": True, "ok": False, "error": str(exc)}


def run_backup(
    *,
    storage_warm: Path = DEFAULT_STORAGE_WARM,
    node_name: str | None = None,
    targets: list[Target] | None = None,
    notify_url: str | None = None,
    notify_token: str | None = None,
    require_mount: bool = True,
    age_checks: tuple[Callable[[], TargetOutcome], ...] = (),
) -> RunOutcome:
    node_name = node_name or socket.gethostname()
    targets = targets if targets is not None else default_targets()
    validate_environment(storage_warm, require_mount=require_mount)
    started = _utc_iso(None)
    run_id = f"{snapshot_timestamp(None)}-{os.getpid()}"
    base_root = storage_warm / "backups" / node_name / "db"
    lock_handle = acquire_lock(base_root / "backup.lock")
    try:
        run_log: list[str] = []
        outcomes: list[TargetOutcome] = []
        for t in targets:
            outcome, target_log = run_target_backup(t, storage_warm=storage_warm, node_name=node_name, run_id=run_id)
            outcomes.append(outcome)
            run_log.append(f"=== {t.name} ===")
            run_log.extend(target_log)
        for check in age_checks:
            outcomes.append(check())
        log_path = base_root / "logs" / f"{run_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(run_log) + "\n")
        overall_status = "success" if all(o.status == "success" for o in outcomes) else "failure"
        outcome = RunOutcome(
            run_id=run_id,
            status=overall_status,
            node_name=node_name,
            started_at_utc=started,
            finished_at_utc=_utc_iso(None),
            storage_warm_path=str(storage_warm),
            targets=[asdict(o) for o in outcomes],
            log_path=str(log_path),
            manifest_path=str(base_root / "manifests" / f"{run_id}.json"),
            notification_attempt=None,
        )
        _write_json_atomic(base_root / "status" / "latest.json", asdict(outcome))
        _write_json_atomic(base_root / "status" / "runs" / f"{run_id}.json", asdict(outcome))
        _write_json_atomic(Path(outcome.manifest_path), asdict(outcome))
        notify_result = send_backup_notification(outcome, notify_url=notify_url, notify_token=notify_token)
        outcome = RunOutcome(**{**asdict(outcome), "notification_attempt": notify_result})
        _write_json_atomic(base_root / "status" / "latest.json", asdict(outcome))
        return outcome
    finally:
        lock_handle.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nightly logical backups of Orion's live database backends.")
    parser.add_argument("--storage-warm", type=Path, default=DEFAULT_STORAGE_WARM)
    parser.add_argument("--node-name", default=socket.gethostname())
    parser.add_argument("--notify-url", default=os.environ.get("ORION_BACKUP_NOTIFY_URL"))
    parser.add_argument("--notify-token", default=os.environ.get("ORION_BACKUP_NOTIFY_TOKEN"))
    parser.add_argument("--no-require-mount", action="store_true")
    parser.add_argument(
        "--only", nargs="*", default=None, help="Restrict to these target names (default: all)"
    )
    args = parser.parse_args(argv)
    # An explicit empty value still means "don't notify".
    if args.notify_url is None and not args.no_require_mount:
        args.notify_url = DEFAULT_NOTIFY_URL
    targets = default_targets()
    if args.only:
        targets = [t for t in targets if t.name in args.only]
    try:
        outcome = run_backup(
            storage_warm=args.storage_warm,
            node_name=args.node_name,
            targets=targets,
            notify_url=args.notify_url,
            notify_token=args.notify_token,
            require_mount=not args.no_require_mount,
            age_checks=() if args.only or args.no_require_mount else (check_town_copy_age, check_postgres_copy_age),
        )
    except Exception as exc:  # noqa: BLE001 - alert, then fail exactly as before
        send_crash_notification(
            "database", exc, node_name=args.node_name, notify_url=args.notify_url, notify_token=args.notify_token
        )
        raise
    print(json.dumps(asdict(outcome), sort_keys=True))
    return 0 if outcome.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
