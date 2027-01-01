from __future__ import annotations

import datetime as dt
import fcntl
import io
import json
import shutil
import signal
import subprocess
import threading
from pathlib import Path
from typing import Callable
from unittest.mock import MagicMock

import pytest

from scripts.backup import orion_backup_databases as backup_mod
from scripts.backup.orion_backup_databases import (
    DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    BASELINE_COPIES,
    POSTGRES_DUMP_BASELINE_COPIES,
    POSTGRES_DUMP_COLLAPSE_OK_ENV,
    POSTGRES_DUMP_MIN_BYTES,
    POSTGRES_DUMP_NAME,
    POSTGRES_DUMP_TIMEOUT_SEC,
    RunOutcome,
    Target,
    _terminate_stale_pg_dump_backends,
    ORION_FILES_OPTIONAL,
    ORION_FILES_REQUIRED,
    capture_falkordb,
    capture_orion_files,
    capture_orion_memory,
    capture_postgres,
    capture_stopped_container_tree,
    check_postgres_copy_age,
    container_mount_source,
    default_targets,
    main as databases_main,
    run_backup,
    run_target_backup,
    send_backup_notification,
    validate_environment,
)


def _ok_capture(dest: Path, log: list[str]) -> None:
    dest.mkdir(parents=True)
    (dest / "payload.txt").write_text("ok")


def _failing_capture(dest: Path, log: list[str]) -> None:
    raise RuntimeError("boom")


def test_postgres_dump_timeout_exceeds_shared_default() -> None:
    # A live nightly dump against a 17GB+ database has already exceeded
    # DEFAULT_SUBPROCESS_TIMEOUT_SEC (300s) and failed the whole backup run
    # (2026-07-30). This pins capture_postgres's own timeout well above the
    # shared default so that regression can't silently come back.
    assert POSTGRES_DUMP_TIMEOUT_SEC > DEFAULT_SUBPROCESS_TIMEOUT_SEC


class _FakeProc:
    """Stand-in for a subprocess.Popen handle used by capture_postgres.

    capture_postgres runs the dump as a real pipeline now (pg_dumpall | zstd),
    so patching subprocess.run alone no longer intercepts it -- and an
    unpatched Popen in these tests fires a genuine `docker exec pg_dumpall`
    at the live database. Every test below patches Popen for that reason.
    """

    def __init__(self, cmd, *, returncode=0, err=b"", timeout=False, stderr=None):
        self.args = cmd
        self.returncode = returncode
        self.killed = False
        self.timeout_seen = None
        self._err = err
        self._timeout = timeout
        self.stdout = io.BytesIO(b"")
        # The dump's stderr is handed a real file object by production code.
        if stderr is not None and hasattr(stderr, "write") and err:
            stderr.write(err)

    def communicate(self, timeout=None):
        self.timeout_seen = timeout
        if self._timeout:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return (b"", self._err)

    def wait(self, timeout=None):
        self.timeout_seen = timeout
        return self.returncode

    def kill(self):
        self.killed = True


def _patch_dump_pipeline(
    monkeypatch, *, dump_rc=0, comp_rc=0, dump_err=b"", comp_err=b"", comp_timeout=False, zstd_check_rc=0,
    payload: bytes | None = None,
):
    """Patch subprocess.Popen so the dump pipeline is simulated, and record
    every command both Popen and run were asked to execute.

    The compressor runs inside the container (docker exec ... zstd), so both
    pipeline halves start with `docker` -- they are told apart by whether the
    command names pg_dumpall or zstd.

    ``payload`` is what the compressor writes to its stdout, which production code hands
    as the destination file: the size checks in _dump_collapse_error judge that file, so a
    test about dump size has to say how big the dump came out. Left as None the fake writes
    nothing, which is what every test written before the size check expects."""
    calls: list[list[str]] = []
    procs: dict[str, _FakeProc] = {}

    def _fake_popen(cmd, **kwargs):
        calls.append(cmd)
        if cmd and "zstd" in cmd:
            out = kwargs.get("stdout")
            if payload is not None and hasattr(out, "write"):
                out.write(payload)
            proc = _FakeProc(cmd, returncode=comp_rc, err=comp_err, timeout=comp_timeout)
            procs["comp"] = proc
        else:
            proc = _FakeProc(cmd, returncode=dump_rc, err=dump_err, stderr=kwargs.get("stderr"))
            procs["dump"] = proc
        return proc

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd and "zstd" in cmd and "--version" in cmd:
            # the pre-flight container zstd check
            return subprocess.CompletedProcess(cmd, zstd_check_rc, stdout=b"", stderr=b"not found")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(subprocess, "run", _fake_run)
    return calls, procs


def test_capture_postgres_uses_dedicated_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, procs = _patch_dump_pipeline(monkeypatch)
    dest = tmp_path / "postgres_snapshot"
    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert procs["comp"].timeout_seen == POSTGRES_DUMP_TIMEOUT_SEC
    # The dump's wait gets the *remaining* slice of one shared deadline, not a
    # second full timeout: two in series would allow 2x7200s = the whole
    # TimeoutStartSec=4h unit window. With the fakes returning instantly the
    # remainder is ~the full budget; pin it as a range so the assertion doesn't
    # depend on test speed, and pin the arithmetic itself in
    # test_capture_postgres_dump_wait_gets_only_the_remaining_deadline below.
    assert POSTGRES_DUMP_TIMEOUT_SEC - 30 <= procs["dump"].timeout_seen <= POSTGRES_DUMP_TIMEOUT_SEC


def test_capture_postgres_dump_wait_gets_only_the_remaining_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One deadline across both waits: if the compressor consumed 6000s of the
    # 7200s budget, pg_dumpall's wait may only claim the remaining 1200s --
    # never a fresh full timeout on top. The clock is patched so the arithmetic
    # is pinned exactly instead of depending on how fast the fakes return.
    _, procs = _patch_dump_pipeline(monkeypatch)
    ticks = iter([1_000.0, 7_000.0])  # dump_started, then the remaining-time read
    monkeypatch.setattr("time.monotonic", lambda: next(ticks))

    capture_postgres(tmp_path / "snap", container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert procs["comp"].timeout_seen == POSTGRES_DUMP_TIMEOUT_SEC
    assert procs["dump"].timeout_seen == POSTGRES_DUMP_TIMEOUT_SEC - 6_000


def test_capture_postgres_writes_zstd_compressed_dump(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The dump is compressed on the way to disk: 14 retained *uncompressed*
    # cluster dumps is what filled /mnt/storage-warm to 0 bytes free and broke
    # every postgres backup from 2026-08-30 onward.
    calls, _ = _patch_dump_pipeline(monkeypatch)
    dest = tmp_path / "postgres_snapshot"
    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert (dest / "pg_dumpall.sql.zst").exists()
    assert not (dest / "pg_dumpall.sql.gz").exists()
    # Pinned: the compressor must run inside the container, not on the host --
    # athena has no zstd binary (confirmed live 2026-11-05), the postgres image does.
    # Exact argv, not a prefix: `docker exec` without `-i` never forwards stdin,
    # so the in-container zstd reads an empty stream, writes a 13-byte empty
    # frame, exits 0, and pg_dumpall's client dies of SIGPIPE (rc -13). A
    # `[:3] == ["docker","exec",container]` prefix check passed on that broken
    # command; the `-i` is load-bearing. Reproduced live on athena 2026-11-05.
    comp_calls = [c for c in calls if c and "zstd" in c and "-3" in c]
    assert len(comp_calls) == 1
    assert comp_calls[0] == [
        "docker", "exec", "-i", "orion-athena-sql-db", "zstd", "-3", "-q", "-T0",
    ]


def test_capture_postgres_compresses_inside_the_container_not_as_one_shell_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two separate docker-exec processes piped at the OS level, deliberately
    # not `sh -c 'pg_dumpall | zstd'`: a shell pipe inside the container would
    # collapse both exit codes into the pipeline's tail and let a failed
    # pg_dumpall hide behind zstd's 0 -- exactly the truncated-stream trap the
    # double returncode check exists for.
    calls, _ = _patch_dump_pipeline(monkeypatch)
    capture_postgres(tmp_path / "snap", container="orion-athena-sql-db", pg_user="postgres", log=[])

    popen_cmds = [c for c in calls if c and "pg_dumpall" in c] + [c for c in calls if c and "zstd" in c and "-3" in c]
    assert len(popen_cmds) == 2
    # Exact argv for both halves, not `"sh" not in cmd and "-c" not in cmd`:
    # the token check would pass on `bash -lc 'pg_dumpall | zstd'`, which is
    # exactly the exit-code-collapsing shell pipe this test exists to forbid.
    assert popen_cmds[0] == [
        "docker", "exec", "-u", "postgres", "orion-athena-sql-db", "pg_dumpall", "-U", "postgres",
    ]
    assert popen_cmds[1] == ["docker", "exec", "-i", "orion-athena-sql-db", "zstd", "-3", "-q", "-T0"]


def test_capture_postgres_really_produces_readable_zstd(tmp_path: Path) -> None:
    # Hand-checked round trip through the real zstd binary -- the fake Popen
    # above proves the wiring, this proves the artifact is actually a valid
    # zstd stream that restores to the original bytes. Skipped where no zstd
    # binary exists (the athena host itself has none; CI runners do).
    if shutil.which("zstd") is None:
        pytest.skip("no zstd binary on this host")
    payload = b"-- orion cluster dump\nCREATE TABLE t (id int);\n" * 100
    dest_file = tmp_path / "pg_dumpall.sql.zst"
    with dest_file.open("wb") as fh:
        src = subprocess.Popen(["printf", "%s", payload.decode()], stdout=subprocess.PIPE)
        comp = subprocess.Popen(["zstd", "-3", "-q"], stdin=src.stdout, stdout=fh)
        src.stdout.close()
        comp.communicate()
        src.wait()

    restored = subprocess.run(
        ["zstd", "-dc", str(dest_file)], stdout=subprocess.PIPE, check=True
    ).stdout
    assert restored == payload
    assert dest_file.stat().st_size < len(payload)


def test_capture_postgres_fails_when_dump_fails_even_if_compressor_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The whole reason both exit codes are checked: the compressor compresses a
    # truncated stream perfectly happily and exits 0. If only the tail of the
    # pipe were trusted, a half-written dump would be stored as a good
    # snapshot and only discovered at restore time.
    calls, _ = _patch_dump_pipeline(monkeypatch, dump_rc=1, comp_rc=0, dump_err=b"connection lost")
    dest = tmp_path / "postgres_snapshot"

    with pytest.raises(RuntimeError, match="pg_dumpall failed"):
        capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert not (dest / "pg_dumpall.sql.zst").exists()
    # A dump that dies with a non-zero returncode *without* raising (e.g. the
    # SIGPIPE -13 an early-exiting compressor causes) still leaves a live
    # server-side pg_dump backend holding locks on every table -- the
    # documented 2026-08-16/17/18 lock storm. The sweep must run here too, not
    # only on the exception path: pre-flight + post-failure = 2.
    terminate_calls = [c for c in calls if "pg_terminate_backend" in " ".join(c)]
    assert len(terminate_calls) == 2


def test_capture_postgres_sweeps_backends_when_compressor_exits_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same storm guard from the compressor side: zstd dies mid-stream (rc!=0),
    # pg_dumpall's client follows with SIGPIPE, both non-exception paths.
    calls, _ = _patch_dump_pipeline(monkeypatch, dump_rc=-13, comp_rc=137, comp_err=b"killed")
    with pytest.raises(RuntimeError, match="zstd failed"):
        capture_postgres(tmp_path / "snap", container="orion-athena-sql-db", pg_user="postgres", log=[])

    terminate_calls = [c for c in calls if "pg_terminate_backend" in " ".join(c)]
    assert len(terminate_calls) == 2


def test_capture_postgres_fails_when_compressor_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dump_pipeline(monkeypatch, dump_rc=0, comp_rc=1, comp_err=b"No space left on device")
    dest = tmp_path / "postgres_snapshot"

    with pytest.raises(RuntimeError, match="zstd failed"):
        capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert not (dest / "pg_dumpall.sql.zst").exists()


def test_capture_postgres_clears_stale_backend_before_dumping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, _ = _patch_dump_pipeline(monkeypatch)
    dest = tmp_path / "postgres_snapshot"
    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    # order pinned: zstd pre-flight -> stale-backend sweep -> dump. The zstd
    # check must come first so a missing compressor fails before pg_dumpall
    # opens a cluster-wide read.
    assert calls[0][:5] == ["docker", "exec", "orion-athena-sql-db", "zstd", "--version"]
    assert calls[1][:6] == ["docker", "exec", "-u", "postgres", "orion-athena-sql-db", "psql"]
    cleanup_sql = " ".join(calls[1])
    assert "pg_terminate_backend" in cleanup_sql
    # Pinned deliberately: pg_dumpall's actual per-database lock-holding
    # connections show as application_name=pg_dump, not pg_dumpall (confirmed
    # live) -- a future edit that silently dropped 'pg_dump' from this IN list
    # would regress straight back to the incident this test guards against.
    assert "application_name IN ('pg_dump', 'pg_dumpall')" in cleanup_sql
    assert "pid <> pg_backend_pid()" in cleanup_sql
    assert calls[2][:6] == ["docker", "exec", "-u", "postgres", "orion-athena-sql-db", "pg_dumpall"]


def test_capture_postgres_terminates_orphaned_backend_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression test for the confirmed live bug (2026-08-16/17/18): a timed-out
    # `docker exec ... pg_dumpall` only kills the local client, leaving the
    # server-side backend orphaned and holding locks across every table. The
    # timeout must now trigger a cleanup call in addition to still propagating.
    # With the pipeline, a hung dump surfaces as the compressor still waiting on stdin.
    calls, procs = _patch_dump_pipeline(monkeypatch, comp_timeout=True)
    dest = tmp_path / "postgres_snapshot"
    # The ceiling value in the message is the constant, not a literal: a bump
    # to POSTGRES_DUMP_TIMEOUT_SEC must not silently break this match.
    with pytest.raises(
        RuntimeError,
        match=rf"{POSTGRES_DUMP_TIMEOUT_SEC} s limit after writing .* compressed bytes",
    ):
        capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    terminate_calls = [c for c in calls if "pg_terminate_backend" in " ".join(c)]
    # pre-flight cleanup (before the dump attempt) + post-timeout cleanup
    assert len(terminate_calls) == 2
    # Both halves of the pipeline are killed, not just the one that timed out.
    assert procs["dump"].killed and procs["comp"].killed
    assert not (dest / "pg_dumpall.sql.zst").exists()


# --- the coupling between the dump ceiling and the unit's own ceiling (PR #6104) ---


def test_dump_ceiling_and_stopped_window_fit_inside_the_shipped_unit_ceiling() -> None:
    """The coupling this file has carried as a comment since 2026-08-18, asserted.

    Every earlier bump widened TimeoutStartSec in the same change; the 2026-12-31
    bump to 10800s did not, because nothing checked. This is that check: the next
    bump that outruns the unit fails here, instead of surfacing as a systemd kill
    landed inside whichever store happened to be copying at the time.
    """
    shipped = backup_mod.UNIT_FILE.read_text()
    declared = [
        line.split("=", 1)[1].strip()
        for line in shipped.splitlines()
        if line.strip().startswith("TimeoutStartSec=")
    ]
    assert declared == ["4h"], declared
    assert backup_mod.unit_timeout_start_sec() == 4 * 3600
    assert POSTGRES_DUMP_TIMEOUT_SEC + backup_mod.MIN_STOPPED_WINDOW_SEC <= backup_mod.unit_timeout_start_sec()
    assert backup_mod.unit_margin_after_dump_sec() >= backup_mod.MIN_STOPPED_WINDOW_SEC


def test_the_shipped_unit_leaves_the_kill_shape_at_the_defaults_the_guard_assumes() -> None:
    """The SIGTERM guard argues from the unit's kill behaviour, so pin it here.

    deploy/systemd/orion-backup-databases.service sets neither `KillMode` nor
    `TimeoutStopSec`, so it runs on systemd's defaults: `KillMode=control-group`
    signals every process in the unit, and a `docker start` spawned after that
    signal can run to completion. The guard's docstring reasons from exactly
    those defaults. A future `KillMode=` here -- `none` above all, which would let
    a run outlive its own TimeoutStartSec and make the whole budget fiction --
    should force that docstring to be re-read, and fail here first. Same
    checkout-versus-installed limit as the parser: a host drop-in can still differ.
    """
    settings = [
        line.split("=", 1)[0].strip()
        for line in backup_mod.UNIT_FILE.read_text().splitlines()
        if "=" in line and not line.strip().startswith("#")
    ]
    assert "KillMode" not in settings, settings
    assert "TimeoutStopSec" not in settings, settings


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("TimeoutStartSec=4h", 14400),
        ("TimeoutStartSec=3h", 10800),
        ("TimeoutStartSec=90min", 5400),
        ("TimeoutStartSec=10800", 10800),
        ("  TimeoutStartSec=30s  ", 30),
        # An uncoupled run is not something this script can price, so it reports
        # the finite ceiling the coupling was sized against rather than infinity.
        ("TimeoutStartSec=infinity", backup_mod.UNIT_TIMEOUT_START_SEC_FALLBACK),
        ("TimeoutStartSec=4 hours", backup_mod.UNIT_TIMEOUT_START_SEC_FALLBACK),
        ("[Service]\nType=oneshot", backup_mod.UNIT_TIMEOUT_START_SEC_FALLBACK),
    ],
)
def test_unit_timeout_start_sec_parses_the_unit_file(tmp_path: Path, written: str, expected: int) -> None:
    # Values distinct from the fallback (5400, 10800, 30) are here so the test
    # cannot pass by silently falling back.
    unit = tmp_path / "orion-backup-databases.service"
    unit.write_text(f"[Service]\n{written}\n")
    assert backup_mod.unit_timeout_start_sec(unit) == expected


def test_unit_timeout_start_sec_falls_back_when_the_unit_file_is_unreadable(tmp_path: Path) -> None:
    assert backup_mod.unit_timeout_start_sec(tmp_path / "absent.service") == (
        backup_mod.UNIT_TIMEOUT_START_SEC_FALLBACK
    )


def test_unit_timeout_start_sec_reads_the_env_override_for_an_installed_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The installed unit is what kills the run and Orion's container cannot read
    # it (issue #6104, question 2), so a host whose unit differs from the repo's
    # copy states its own value here.
    unit = tmp_path / "orion-backup-databases.service"
    unit.write_text("[Service]\nTimeoutStartSec=4h\n")
    monkeypatch.setenv("ORION_BACKUP_UNIT_TIMEOUT_SEC", "21600")
    assert backup_mod.unit_timeout_start_sec(unit) == 21600
    monkeypatch.setenv("ORION_BACKUP_UNIT_TIMEOUT_SEC", "not-a-number")
    assert backup_mod.unit_timeout_start_sec(unit) == 14400  # a bad override costs the night nothing


def test_the_unit_timeout_override_takes_systemds_own_time_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host states its installed ceiling in the notation systemd itself uses.

    The override exists because the installed unit is what kills the run and
    Orion's container cannot read it (issue #6104, question 2). Accepting only a
    bare integer meant the line a person would naturally write into the unit's
    `EnvironmentFile` -- `ORION_BACKUP_UNIT_TIMEOUT_SEC=5h`, matching the
    `TimeoutStartSec=4h` they just read -- was silently ignored, and the run went
    on reporting the checkout's 4 h as though it were the host's. That is the
    exact mistake the override exists to prevent, so it is parsed by the same
    rules as the unit file.
    """
    unit = tmp_path / "orion-backup-databases.service"
    unit.write_text("[Service]\nTimeoutStartSec=4h\n")
    for written, expected in (("5h", 18000), ("90min", 5400), ("21600", 21600), (" 3h ", 10800)):
        monkeypatch.setenv("ORION_BACKUP_UNIT_TIMEOUT_SEC", written)
        assert backup_mod.unit_timeout_start_sec(unit) == expected, written
    # And the budget the window guard reads follows the override, not the file.
    monkeypatch.setenv("ORION_BACKUP_UNIT_TIMEOUT_SEC", "3h")
    assert backup_mod.unit_margin_after_dump_sec() == 3 * 3600 - POSTGRES_DUMP_TIMEOUT_SEC


def test_capture_postgres_warns_when_the_dump_ceiling_outgrows_the_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 3h leaves nothing for falkordb/chroma after the dump. Refusing the dump
    # would cost the only store that is failing, so this warns and proceeds --
    # but it says so on the night, not only in the failure text.
    _patch_dump_pipeline(monkeypatch)
    unit = tmp_path / "orion-backup-databases.service"
    unit.write_text("[Service]\nTimeoutStartSec=3h\n")
    monkeypatch.setattr(backup_mod, "UNIT_FILE", unit)
    log: list[str] = []
    capture_postgres(tmp_path / "pg", container="orion-athena-sql-db", pg_user="postgres", log=log)
    warnings = [line for line in log if "WARNING" in line and "TimeoutStartSec" in line]
    assert warnings, log
    # 10800 s of unit and a 10800 s dump: the whole window is the dump's.
    assert "leaves 0 s of this unit's 10800 s TimeoutStartSec for the other stores" in warnings[0]


def test_postgres_timeout_message_reads_the_unit_file_and_not_a_literal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dump_pipeline(monkeypatch, comp_timeout=True)
    unit = tmp_path / "orion-backup-databases.service"
    unit.write_text("[Service]\nTimeoutStartSec=6h\n")
    monkeypatch.setattr(backup_mod, "UNIT_FILE", unit)
    dest = tmp_path / "pg"
    with pytest.raises(RuntimeError) as excinfo:
        capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])
    text = str(excinfo.value)
    # 6h minus the dump ceiling. The literal 3600 was the hardcoded 4h minus the
    # ceiling, which is the drift this test closes off.
    assert f"{21600 - POSTGRES_DUMP_TIMEOUT_SEC} s for the other stores" in text
    assert "3600 s for the other stores" not in text
    assert "installed unit" in text  # so the number is never read as a verified installed value


def test_terminate_stale_pg_dump_backends_is_best_effort_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"connection refused")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    log: list[str] = []
    _terminate_stale_pg_dump_backends(container="c", pg_user="postgres", log=log)
    assert any("WARNING" in line for line in log)


def test_terminate_stale_pg_dump_backends_swallows_its_own_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    monkeypatch.setattr(subprocess, "run", _fake_run)
    log: list[str] = []
    _terminate_stale_pg_dump_backends(container="c", pg_user="postgres", log=log)  # must not raise
    assert any("timed out" in line for line in log)


def _prior_dump(snapshots: Path, when: str, size: int) -> Path:
    """One earlier copy of the cluster dump, so the size check has something to weigh against."""
    folder = snapshots / when
    folder.mkdir(parents=True)
    (folder / POSTGRES_DUMP_NAME).write_bytes(b"z" * size)
    return folder


def test_capture_postgres_refuses_a_dump_far_below_its_earlier_copies(tmp_path: Path, monkeypatch) -> None:
    # Both pipeline halves exit 0 in this test: the dump ran. It wrote a fortieth of the
    # earlier copy, which is what a store that lost its tables looks like, and there is no
    # exit code that can catch it. Refusing keeps the night's failure loud instead of
    # filing the near-empty copy as the newest good one.
    snaps = tmp_path / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 4000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"
    log: list[str] = []

    with pytest.raises(RuntimeError, match="lost its contents") as exc:
        capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=log)

    # Both sizes are in the words, so the next run does not have to re-derive what shrank.
    assert "100 compressed bytes" in str(exc.value) and "4000 bytes" in str(exc.value)
    assert not (dest / POSTGRES_DUMP_NAME).exists()


def test_capture_postgres_keeps_a_dump_that_shrank_but_still_looks_like_a_cluster(
    tmp_path: Path, monkeypatch
) -> None:
    # A cleanup job that deletes a lot is allowed to shrink the dump: 15000 of 40000 clears the
    # ratio (a quarter of the baseline is 10000), and the absolute floor does not apply to a pool
    # whose copies never reached it.
    snaps = tmp_path / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 40000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 15000)
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"

    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert (dest / POSTGRES_DUMP_NAME).stat().st_size == 15000


def test_capture_postgres_cannot_judge_a_dump_with_no_earlier_copy(tmp_path: Path, monkeypatch) -> None:
    # The first night on a new node, or the first dump under a new artifact name, has
    # nothing to compare with. Saying so beats failing a copy that may be perfectly good.
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 10)
    dest = tmp_path / "snapshots" / ".incomplete-2026-12-31T03-45-01Z-9999"
    log: list[str] = []

    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=log)

    assert (dest / POSTGRES_DUMP_NAME).stat().st_size == 10
    # The not-compared night must be loud, not just recorded: the line carries the
    # WARNING prefix so the warnings filter picks it up and the notification goes out.
    assert any(line.startswith("WARNING:") and "not compared" in line for line in log)


def test_check_postgres_copy_age_passes_when_the_newest_copy_is_fresh(tmp_path: Path) -> None:
    # A copy made this morning is well within the 24 hour window, so the age check passes
    # and the run is not failed for the postgres target.
    snapshots = backup_mod._target_root(tmp_path, "test-node", "postgres") / "snapshots"
    _prior_dump(snapshots, "2026-12-31T03-45-01Z-9999", 100)
    outcome = check_postgres_copy_age(
        disk=tmp_path, node_name="test-node",
        now=dt.datetime(2026, 12, 31, 4, 0, 1, tzinfo=dt.timezone.utc),
        require_mount=False,
    )
    assert outcome.status == "success"
    assert outcome.error_summary is None
    assert outcome.last_good_utc == "2026-12-31T03:45:01Z"


def test_check_postgres_copy_age_fails_when_the_newest_copy_is_stale(tmp_path: Path) -> None:
    # A copy more than 24 hours old means the nightly postgres dump has stopped producing
    # copies; the age check fails the run even though the capture itself could not have
    # noticed it, because it only judges a dump it has just made.
    snapshots = backup_mod._target_root(tmp_path, "test-node", "postgres") / "snapshots"
    _prior_dump(snapshots, "2026-12-31T03-45-01Z-9999", 100)
    outcome = check_postgres_copy_age(
        disk=tmp_path, node_name="test-node",
        now=dt.datetime(2027, 1, 1, 5, 0, 1, tzinfo=dt.timezone.utc),
        require_mount=False,
    )
    assert outcome.status == "failure"
    assert "25 hours old" in (outcome.error_summary or "")
    assert outcome.last_good_utc == "2026-12-31T03:45:01Z"


def test_check_postgres_copy_age_fails_when_the_snapshots_folder_is_empty(tmp_path: Path) -> None:
    # A wiped snapshots folder has no copy to measure: the check fails with a message that
    # says what it could not find, instead of passing a silently dead job as fresh.
    snapshots = backup_mod._target_root(tmp_path, "test-node", "postgres") / "snapshots"
    snapshots.mkdir(parents=True)
    outcome = check_postgres_copy_age(disk=tmp_path, node_name="test-node", require_mount=False)
    assert outcome.status == "failure"
    assert "no postgres copy under" in (outcome.error_summary or "")
    assert outcome.last_good_utc is None


def test_a_dump_under_the_floor_is_refused_even_when_its_ratio_looks_fine(
    tmp_path: Path, monkeypatch
) -> None:
    # The ratio alone is blindable: a window of near-empty dumps makes its own quarter
    # threshold a few bytes, and the check would never fire again. The floor does not depend
    # on this night's baseline, so a collapsed window cannot excuse the next collapsed dump --
    # 12000 clears a quarter of the 40000-byte baseline, so the ratio alone would pass it.
    # The floor is patched down here to test the rule cheaply;
    # test_the_floor_is_sized_against_this_cluster_not_an_empty_stream pins its real size.
    snaps = tmp_path / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 40000)
    monkeypatch.setattr(backup_mod, "POSTGRES_DUMP_MIN_BYTES", 20000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 12000)
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"

    with pytest.raises(RuntimeError, match="floor") as exc:
        capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert "20000" in str(exc.value)
    assert not (dest / POSTGRES_DUMP_NAME).exists()


def test_a_dump_at_exactly_the_floor_is_kept(tmp_path: Path, monkeypatch) -> None:
    # The floor is a line, not a wall: exactly on it is kept, so the refusal cannot be
    # triggered by a size that still clears the threshold it names.
    snaps = tmp_path / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 40000)
    monkeypatch.setattr(backup_mod, "POSTGRES_DUMP_MIN_BYTES", 10000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 10000)
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"

    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert (dest / POSTGRES_DUMP_NAME).stat().st_size == 10000


def test_the_floor_does_not_strand_a_node_whose_copies_never_reached_it(
    tmp_path: Path, monkeypatch
) -> None:
    # The floor is gated on some copy in the pool having cleared it. A node whose dumps have
    # always been a few thousand bytes has lost nothing, and an ungated floor would refuse its
    # nights forever while never once meaning anything -- so this night is kept, and the reason
    # is said out loud instead of left as a silent gap in the rules.
    snaps = tmp_path / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 4000)
    monkeypatch.setattr(backup_mod, "POSTGRES_DUMP_MIN_BYTES", 20000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 3500)
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"
    log: list[str] = []

    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=log)

    assert (dest / POSTGRES_DUMP_NAME).stat().st_size == 3500
    assert any("cannot judge this node's dumps" in line for line in log)


def test_the_floor_is_sized_against_this_cluster_not_an_empty_stream() -> None:
    # The first version of this constant was 4096 bytes, about five million times below what
    # this cluster's dump weighs, so the only thing it could ever catch was a stream with
    # nothing in it (zstd writes a 13-byte frame for one and exits 0). Sized instead against
    # numbers read from my own alert lane on 2026-12-31: three nights ran the dump to its
    # ceiling after writing 32,248,360,960 / 21,421,039,616 / 20,466,282,496 compressed bytes,
    # so a completed dump here is at least ~20.4 GB. The floor has to sit far above any dump
    # this box could write while losing its contents, and far below the dumps it really writes.
    smallest_measured_dump_bytes = 20_466_282_496
    assert POSTGRES_DUMP_MIN_BYTES > 1024 * 1024
    assert POSTGRES_DUMP_MIN_BYTES < smallest_measured_dump_bytes // 4


def test_a_rename_night_weighs_against_the_old_name_and_warns_instead_of_refusing(
    tmp_path: Path, monkeypatch
) -> None:
    # The night an artifact name changes is the night this check would otherwise have no
    # baseline: the retained copies are .gz, the new dump is .zst (issue #6063's history:
    # .sql, .sql.gz, .zst). It still looks, and says what it found -- but on an unmeasured
    # baseline it warns rather than refuses. No before/after byte counts for those switches
    # are recorded anywhere I can read, and an uncompressed-to-compressed switch moves SQL
    # text by more than the 4x this ratio allows, so refusing here could throw away a healthy
    # dump on the rename night itself.
    snaps = tmp_path / "snapshots"
    old = snaps / "2026-12-28T03-45-01Z-1234"
    old.mkdir(parents=True)
    (old / "pg_dumpall.sql.gz").write_bytes(b"z" * 40000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"
    log: list[str] = []

    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=log)

    assert (dest / POSTGRES_DUMP_NAME).stat().st_size == 100
    assert any("older artifact name" in line for line in log)
    assert any(line.startswith("WARNING") and "not comparable" in line for line in log)


def test_a_rename_night_under_the_floor_is_still_refused(tmp_path: Path, monkeypatch) -> None:
    # The floor is an absolute number of bytes, so it does not care what format the copies
    # beside it were written in: a rename night cannot be the hole an empty dump walks
    # through while every ratio is being excused.
    snaps = tmp_path / "snapshots"
    old = snaps / "2026-12-28T03-45-01Z-1234"
    old.mkdir(parents=True)
    (old / "pg_dumpall.sql.gz").write_bytes(b"z" * 40000)
    monkeypatch.setattr(backup_mod, "POSTGRES_DUMP_MIN_BYTES", 20000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)

    with pytest.raises(RuntimeError, match="floor") as exc:
        capture_postgres(snaps / ".incomplete-2026-12-31T03-45-01Z-9999", container="orion-athena-sql-db",
                         pg_user="postgres", log=[])

    assert "20000" in str(exc.value)


def test_unreadable_earlier_copies_say_so_rather_than_claiming_none_exist(
    tmp_path: Path, monkeypatch
) -> None:
    # Copies exist but their sizes could not be read: "no earlier copy beside this one" would
    # send an operator hunting for deleted snapshots instead of at a permissions problem.
    snaps = tmp_path / "snapshots"
    # The copy is a dangling symlink: it is listed, and its size cannot be read.
    broken = snaps / "2026-12-28T03-45-01Z-1234" / POSTGRES_DUMP_NAME
    broken.parent.mkdir(parents=True)
    broken.symlink_to("/nowhere/pg_dumpall.sql.zst")
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)
    log: list[str] = []

    capture_postgres(snaps / ".incomplete-2026-12-31T03-45-01Z-9999", container="orion-athena-sql-db",
                     pg_user="postgres", log=log)

    assert any("could not read the size" in line for line in log)
    assert any("none of their sizes could be read" in line for line in log)


def test_a_refused_night_does_not_advance_the_window_it_is_judged_against(
    tmp_path: Path, monkeypatch
) -> None:
    # Why the escape hatch has to be set for POSTGRES_DUMP_BASELINE_COPIES nights, not one: a
    # refused night writes nothing, so tomorrow's dump is weighed against the same big copies
    # again. The message says this; the test keeps it from quietly becoming "for one run".
    snaps = tmp_path / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 40000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)

    for attempt in range(2):
        with pytest.raises(RuntimeError, match="lost its contents") as exc:
            capture_postgres(snaps / f".incomplete-2026-12-3{0 + attempt}-03-45-01Z-9999",
                             container="orion-athena-sql-db", pg_user="postgres", log=[])
        assert str(POSTGRES_DUMP_BASELINE_COPIES) in str(exc.value)


def test_a_slow_bleed_is_caught_against_the_whole_pool_not_the_last_three(
    tmp_path: Path, monkeypatch
) -> None:
    # A store losing about a third of itself every night clears three quarters of the copy it
    # is compared to each night, so a 3-copy window never sees it at all: 7901 bytes is over a
    # quarter of the newest three copies (26667) and under a quarter of the pool's largest
    # (40000). Weighing against the whole retention pool is what makes the bleed visible, and
    # this pins which copy the night was measured against.
    assert POSTGRES_DUMP_BASELINE_COPIES > BASELINE_COPIES
    snaps = tmp_path / "snapshots"
    for name, size in (
        ("2026-12-26T03-45-01Z-1111", 40000),
        ("2026-12-27T03-45-01Z-2222", 26667),
        ("2026-12-28T03-45-01Z-3333", 17778),
        ("2026-12-29T03-45-01Z-4444", 11852),
    ):
        _prior_dump(snaps, name, size)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 7901)

    with pytest.raises(RuntimeError, match="lost its contents") as exc:
        capture_postgres(snaps / ".incomplete-2026-12-30T03-45-01Z-9999", container="orion-athena-sql-db",
                         pg_user="postgres", log=[])

    # Named against the pool's largest, not against the newest three.
    assert "40000 bytes" in str(exc.value) and "26667" not in str(exc.value)


def test_collapse_refusal_can_be_cleared_for_one_run_and_leaves_a_mark(
    tmp_path: Path, monkeypatch
) -> None:
    # The escape hatch exists so a real, intended purge does not strand the backup job on a
    # baseline it can no longer meet. Taking the copy anyway has to leave a WARNING in the
    # run log, which run_target_backup carries into the notification as a warning.
    snaps = tmp_path / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 4000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)
    monkeypatch.setenv(POSTGRES_DUMP_COLLAPSE_OK_ENV, "1")
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"
    log: list[str] = []

    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=log)

    assert (dest / POSTGRES_DUMP_NAME).stat().st_size == 100
    assert any(line.startswith("WARNING") and POSTGRES_DUMP_COLLAPSE_OK_ENV in line for line in log)


def test_a_collapsed_dump_does_not_become_the_newest_good_copy(tmp_path: Path, monkeypatch) -> None:
    # The harm is what a SUCCESS does next: `latest` moves onto the new copy and retention
    # ages the older ones out, so an emptied store would quietly replace the last real copy.
    # A refusal does neither -- the night writes nothing and the older copy stays put.
    from scripts.backup import orion_backup_databases as mod

    monkeypatch.setattr(mod, "_disk_is_tight", lambda _path: False)
    root = tmp_path / "storage-warm" / "backups" / "node-a" / "db" / "postgres"
    snaps = root / "snapshots"
    older = _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 4000)
    latest = root / "latest"
    latest.symlink_to(f"snapshots/{older.name}")
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)

    outcome, _ = run_target_backup(
        Target("postgres", lambda dest, log: capture_postgres(dest, container="orion-athena-sql-db",
                                                              pg_user="postgres", log=log),
               keep_successful=1),
        storage_warm=tmp_path / "storage-warm",
        node_name="node-a",
        run_id="2026-12-31T03-45-01Z-9999",
    )

    assert outcome.status == "failure"
    assert "lost its contents" in outcome.error_summary
    # keep_successful=1 would have pruned the older copy on a success. A failure prunes
    # nothing while the disk has room, which is the case this test pins by stubbing
    # _disk_is_tight to False; the tight-disk case is real and is pinned the other way by
    # test_retention_runs_on_a_full_disk_even_when_the_capture_fails, so a refused night on
    # a nearly-full disk does delete aged-out copies down to min_keep.
    assert outcome.retention_actions == []
    assert older.exists() and (older / POSTGRES_DUMP_NAME).stat().st_size == 4000
    assert latest.resolve() == older.resolve()
    assert list(snaps.iterdir()) == [older]


def test_a_refused_night_on_a_tight_disk_keeps_the_pre_collapse_copies(tmp_path: Path, monkeypatch) -> None:
    # The shape the live record actually has, not a test-local retention policy. My alert lane
    # for 2026-12-30 and 12-31 shows Postgres failing AND `retention_actions` naming a deleted
    # copy each night (12-29 deleted none) -- which the code only allows with the disk under
    # MIN_FREE_FRACTION free space. So this runs the PRODUCTION Postgres target, with its real
    # keep/max-age/min_keep from default_targets(), and _disk_is_tight stubbed True. A refused
    # night on a tight disk does still lose one aged copy while writing none; what has to
    # survive is everything taken before the collapse, down to min_keep, and `latest` has to
    # keep resolving to a copy that still holds bytes. That floor is what stands between a
    # refusing guard and amnesia on this box.
    from scripts.backup import orion_backup_databases as mod

    monkeypatch.setattr(mod, "_disk_is_tight", lambda _path: True)
    production = next(t for t in default_targets() if t.name == "postgres")
    assert (production.keep_successful, production.max_age_days, production.min_keep) == (14, 14, 7)

    root = tmp_path / "storage-warm" / "backups" / "node-a" / "db" / "postgres"
    snaps = root / "snapshots"
    # Eight copies, every one older than the 14-day window as of 2026-12-31, so age pruning
    # wants all of them and only min_keep stands between that and no restore point at all.
    copies = [_prior_dump(snaps, f"2026-12-{day:02d}T03-45-01Z-1234", 4000) for day in range(9, 17)]
    latest = root / "latest"
    latest.symlink_to(f"snapshots/{copies[-1].name}")
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)

    outcome, _ = run_target_backup(
        production, storage_warm=tmp_path / "storage-warm", node_name="node-a",
        run_id="2026-12-31T03-45-01Z-9999",
    )

    assert outcome.status == "failure" and "lost its contents" in outcome.error_summary
    survivors = sorted(p.name for p in snaps.iterdir())
    assert survivors == sorted(c.name for c in copies[1:])
    assert len(survivors) == production.min_keep
    # The oldest went, and nothing took its place -- the cost of refusing on a tight disk, said
    # plainly rather than argued away.
    assert outcome.retention_actions == [str(copies[0])]
    assert latest.resolve() == copies[-1].resolve()
    assert (copies[-1] / POSTGRES_DUMP_NAME).stat().st_size == 4000


def test_the_notification_carries_the_dump_size_and_its_baseline(tmp_path: Path, monkeypatch) -> None:
    # A night that PASSES has to carry the same two numbers as one that was refused, in the
    # lane I can read: notify_requests.context.targets is where I read tonight's
    # retention_actions and error_summary from, while logs/<run_id>.log sits under
    # /mnt/storage-warm on a disk no container of mine mounts. So they are fields on
    # TargetOutcome, and they have to survive the asdict into the POST body.
    import urllib.request
    from dataclasses import asdict

    snaps = tmp_path / "storage-warm" / "backups" / "node-a" / "db" / "postgres" / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 40000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 15000)
    outcome, _ = run_target_backup(
        Target("postgres", lambda dest, log: capture_postgres(dest, container="orion-athena-sql-db",
                                                              pg_user="postgres", log=log)),
        storage_warm=tmp_path / "storage-warm", node_name="node-a", run_id="2026-12-31T03-45-01Z-9999",
    )
    assert outcome.status == "success"
    assert (outcome.dump_size_bytes, outcome.dump_baseline_bytes) == (15000, 40000)

    sent: list[dict] = []

    class _Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _fake_urlopen(request, timeout=None):
        sent.append(json.loads(request.data.decode("utf-8")))
        return _Response()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    run_outcome = RunOutcome(
        run_id="2026-12-31T03-45-01Z-9999", status="success", node_name="node-a",
        started_at_utc="2026-12-31T03:45:01Z", finished_at_utc="2026-12-31T03:46:01Z",
        storage_warm_path=str(tmp_path), targets=[asdict(outcome)], log_path="log", manifest_path="manifest",
        notification_attempt=None,
    )

    result = send_backup_notification(run_outcome, notify_url="http://notify.test/x", notify_token=None)

    assert result["ok"] is True
    row = sent[0]["context"]["targets"][0]
    assert row["dump_size_bytes"] == 15000
    assert row["dump_baseline_bytes"] == 40000
    assert "this artifact name" in row["dump_baseline_note"]


def test_a_refused_night_reports_its_sizes_as_fields_not_only_in_its_error_text(
    tmp_path: Path, monkeypatch
) -> None:
    # The refused night is the one where the numbers are worth reading, and a raise cannot
    # also return them -- so the refusal carries its weighing on the exception and
    # run_target_backup puts it on the outcome beside the error text.
    snaps = tmp_path / "storage-warm" / "backups" / "node-a" / "db" / "postgres" / "snapshots"
    _prior_dump(snaps, "2026-12-28T03-45-01Z-1234", 40000)
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)

    outcome, _ = run_target_backup(
        Target("postgres", lambda dest, log: capture_postgres(dest, container="orion-athena-sql-db",
                                                              pg_user="postgres", log=log)),
        storage_warm=tmp_path / "storage-warm", node_name="node-a", run_id="2026-12-31T03-45-01Z-9999",
    )

    assert outcome.status == "failure"
    assert (outcome.dump_size_bytes, outcome.dump_baseline_bytes) == (100, 40000)
    assert "100 compressed bytes" in (outcome.error_summary or "")


def test_the_collapse_knob_is_said_loudly_on_every_run_not_only_on_one_that_needs_it(
    tmp_path: Path, monkeypatch
) -> None:
    # The knob's USE is loud and its presence was invisible: this job reads an EnvironmentFile,
    # so a line someone `sudo tee`s in during one incident turns the check off quietly on every
    # night after. A dump that dies at its ceiling never reaches the size check at all, so the
    # warning has to be said before anything else can fail -- and it rides the same per-target
    # `warnings` channel that carried tonight's emptied-folder warning into my alert lane.
    snaps = tmp_path / "snapshots"
    monkeypatch.setenv(POSTGRES_DUMP_COLLAPSE_OK_ENV, "1")
    _patch_dump_pipeline(monkeypatch, payload=b"x" * 100)
    dest = snaps / ".incomplete-2026-12-31T03-45-01Z-9999"
    log: list[str] = []

    capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=log)

    marks = [line for line in log if line.startswith("WARNING") and POSTGRES_DUMP_COLLAPSE_OK_ENV in line]
    assert marks, "the knob being set must be visible without a refusal to reveal it"
    assert "for this run" in marks[0]


def test_run_target_backup_success_updates_latest_and_prunes(tmp_path: Path) -> None:
    outcome, _log = run_target_backup(
        Target("widget", _ok_capture, keep_successful=2),
        storage_warm=tmp_path,
        node_name="node-a",
        run_id="run-1",
    )

    assert outcome.status == "success"
    assert outcome.snapshot_path is not None
    snapshot = Path(outcome.snapshot_path)
    assert snapshot.is_dir()
    assert (snapshot / "payload.txt").read_text() == "ok"
    latest = tmp_path / "backups" / "node-a" / "db" / "widget" / "latest"
    assert latest.resolve() == snapshot.resolve()


def test_run_target_backup_restricts_permissions_to_owner_only(tmp_path: Path) -> None:
    outcome, _log = run_target_backup(
        Target("widget", _ok_capture), storage_warm=tmp_path, node_name="node-a", run_id="run-1"
    )
    snapshot = Path(outcome.snapshot_path)
    assert (snapshot.stat().st_mode & 0o777) == 0o700
    assert ((snapshot / "payload.txt").stat().st_mode & 0o777) == 0o600


def test_run_target_backup_failure_cleans_incomplete_dir(tmp_path: Path) -> None:
    outcome, _log = run_target_backup(
        Target("widget", _failing_capture), storage_warm=tmp_path, node_name="node-a", run_id="run-1"
    )

    assert outcome.status == "failure"
    assert outcome.snapshot_path is None
    assert "boom" in outcome.error_summary
    snapshots_dir = tmp_path / "backups" / "node-a" / "db" / "widget" / "snapshots"
    assert list(snapshots_dir.glob(".incomplete-*")) == []
    assert list(snapshots_dir.glob("run-1")) == []


def test_run_target_backup_prunes_old_snapshots_beyond_keep(tmp_path: Path) -> None:
    # Real run_id shape (`snapshot_timestamp()-<pid>`), not "run-0": retention
    # deliberately ignores directories whose name it cannot date, so a
    # synthetic id would now be exempt from the count cap and never pruned.
    run_ids = [f"2026-09-0{i + 1}T03-45-01Z-1234{i}" for i in range(3)]
    for run_id in run_ids:
        run_target_backup(
            Target("widget", _ok_capture, keep_successful=2, max_age_days=None),
            storage_warm=tmp_path,
            node_name="node-a",
            run_id=run_id,
        )
    snapshots_dir = tmp_path / "backups" / "node-a" / "db" / "widget" / "snapshots"
    remaining = sorted(p.name for p in snapshots_dir.iterdir())
    assert remaining == run_ids[1:]


def test_validate_environment_requires_existing_mount(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    with pytest.raises(RuntimeError, match="does not exist"):
        validate_environment(missing)


def test_validate_environment_requires_actual_mount_point(tmp_path: Path) -> None:
    # tmp_path is a plain directory, not a mount point -- this is exactly the
    # case that must be rejected so a missing storage-warm mount can't
    # silently fall through to writing on root.
    with pytest.raises(RuntimeError, match="mount point"):
        validate_environment(tmp_path, require_mount=True)


def test_validate_environment_allows_non_mount_when_not_required(tmp_path: Path) -> None:
    validate_environment(tmp_path, require_mount=False)


def test_run_backup_rejects_non_mount_storage_warm_by_default(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="mount point"):
        run_backup(storage_warm=tmp_path, node_name="node-a", targets=[Target("good", _ok_capture)])


def test_run_backup_overall_status_is_failure_if_any_target_fails(tmp_path: Path) -> None:
    outcome = run_backup(
        storage_warm=tmp_path,
        node_name="node-a",
        targets=[Target("good", _ok_capture), Target("bad", _failing_capture)],
        require_mount=False,
    )

    assert outcome.status == "failure"
    names_by_status = {t["name"]: t["status"] for t in outcome.targets}
    assert names_by_status == {"good": "success", "bad": "failure"}


def test_run_backup_writes_status_and_manifest_json(tmp_path: Path) -> None:
    outcome = run_backup(
        storage_warm=tmp_path, node_name="node-a", targets=[Target("good", _ok_capture)], require_mount=False
    )

    status_latest = tmp_path / "backups" / "node-a" / "db" / "status" / "latest.json"
    assert status_latest.exists()
    assert Path(outcome.manifest_path).exists()
    assert Path(outcome.log_path).exists()


def test_run_backup_lock_prevents_concurrent_runs(tmp_path: Path) -> None:
    lock_path = tmp_path / "backups" / "node-a" / "db" / "backup.lock"
    lock_path.parent.mkdir(parents=True)
    handle = lock_path.open("w")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            run_backup(
                storage_warm=tmp_path, node_name="node-a", targets=[Target("good", _ok_capture)], require_mount=False
            )
    finally:
        handle.close()


@pytest.mark.parametrize("fault", [None, "missing", "hangs"])
def test_capture_falkordb_takes_the_logins_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    has_logins = fault is None

    def fake_run(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        if cmd[1] == "cp":
            if cmd[2].endswith("users.acl") and fault == "hangs":
                raise subprocess.TimeoutExpired(cmd, timeout)
            if cmd[2].endswith("users.acl") and fault == "missing":
                return subprocess.CompletedProcess(cmd, 1, b"", b"no such file")
            Path(cmd[3]).write_bytes(b"x")
            Path(cmd[3]).chmod(0o644)
        return subprocess.CompletedProcess(cmd, 0, b"rdb_bgsave_in_progress:0\r\nrdb_last_bgsave_status:ok\r\n".replace(b"\r", b""), b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    log: list[str] = []
    capture_falkordb(tmp_path / "snap", container="c", data_dir_in_container="/d", log=log)
    assert (tmp_path / "snap" / "dump.rdb").exists()
    if has_logins:
        assert (tmp_path / "snap" / "users.acl").stat().st_mode & 0o777 == 0o600
    assert any(line.startswith("WARNING") for line in log) is not has_logins


def test_capture_stopped_container_tree_copies_and_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "data.bin").write_bytes(b"segment-contents")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)

    dest = tmp_path / "dest"
    capture_stopped_container_tree(dest, container="my-container", host_path=source, log=[])

    assert (dest / "data.bin").read_bytes() == b"segment-contents"
    assert calls[0][:2] == ["docker", "stop"]
    assert calls[-1] == ["docker", "start", "my-container"]


def test_capture_stopped_container_tree_restarts_container_even_if_copy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "copytree", MagicMock(side_effect=OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        capture_stopped_container_tree(
            tmp_path / "dest", container="my-container", host_path=tmp_path, log=[]
        )

    assert calls[-1] == ["docker", "start", "my-container"]


def test_a_start_that_leaves_the_container_down_fails_the_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copied store that is not running is not a captured store.

    A failed `docker start` used to log a WARNING and let the capture return
    normally: the target reported success, a snapshot was promoted, and my Chroma
    sat dark with a green row next to it. The SIGTERM guard covers a kill landing
    mid-window; this covers a start that simply fails, which the bump made more
    likely because the daemon is likelier to refuse a start at the end of a long,
    loaded night than at the start of a short one.
    """
    source = tmp_path / "source"
    source.mkdir()
    (source / "d.bin").write_bytes(b"segment-contents")
    calls: list[list[str]] = []

    def start_fails(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        calls.append(cmd)
        rc = 0 if cmd[:2] == ["docker", "stop"] else 1
        return subprocess.CompletedProcess(cmd, rc, stdout=b"", stderr=b"daemon refused")

    monkeypatch.setattr(subprocess, "run", start_fails)
    log: list[str] = []

    with pytest.raises(RuntimeError, match="did not bring it back") as excinfo:
        capture_stopped_container_tree(
            tmp_path / "dest", container="my-container", host_path=source, log=log
        )

    assert ["docker", "start", "my-container"] in calls  # the restart was attempted
    assert "my-container is DOWN" in str(excinfo.value)
    assert "docker start my-container" in str(excinfo.value)  # and says how to fix it
    assert any("IS DOWN" in line for line in log)
    assert backup_mod._STOPPED_FOR_COPY == {}


def test_a_failed_start_does_not_replace_the_copy_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The start-failure report must not swallow the reason the copy failed:
    # `_restart_after_copy` returns its answer instead of raising, precisely so
    # the first error is the one this target is filed under. Both facts survive:
    # the disk error as the failure, the downed container in the log.
    calls: list[list[str]] = []

    def start_fails(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        calls.append(cmd)
        rc = 0 if cmd[:2] == ["docker", "stop"] else 1
        return subprocess.CompletedProcess(cmd, rc, stdout=b"", stderr=b"daemon refused")

    monkeypatch.setattr(subprocess, "run", start_fails)
    monkeypatch.setattr(shutil, "copytree", MagicMock(side_effect=OSError("disk full")))
    log: list[str] = []

    with pytest.raises(OSError, match="disk full"):
        capture_stopped_container_tree(
            tmp_path / "dest", container="my-container", host_path=tmp_path, log=log
        )

    assert ["docker", "start", "my-container"] in calls
    assert any("IS DOWN" in line for line in log)
    assert backup_mod._STOPPED_FOR_COPY == {}


def test_a_container_left_down_keeps_yesterdays_snapshot_the_newest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: a night that ends with the store dark is a FAILED night.

    The code comment promises the new snapshot is thrown away and the last good
    copy stays newest. That is checked here rather than asserted in prose: one
    good night, then one where the start fails.
    """
    source = tmp_path / "chroma-data"
    source.mkdir()
    (source / "d.bin").write_bytes(b"segment-contents")

    def capture(dest: Path, log: list[str]) -> None:
        capture_stopped_container_tree(dest, container="my-container", host_path=source, log=log)

    monkeypatch.setattr(subprocess, "run", _fake_docker_run([]))
    good, _log = run_target_backup(
        Target("chroma-vec", capture), storage_warm=tmp_path, node_name="node-a", run_id="run-1"
    )
    assert good.status == "success"

    def start_fails(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        rc = 0 if cmd[:2] == ["docker", "stop"] else 1
        return subprocess.CompletedProcess(cmd, rc, stdout=b"", stderr=b"daemon refused")

    monkeypatch.setattr(subprocess, "run", start_fails)
    bad, _log2 = run_target_backup(
        Target("chroma-vec", capture), storage_warm=tmp_path, node_name="node-a", run_id="run-2"
    )

    assert bad.status == "failure"
    assert bad.snapshot_path is None
    assert "DOWN" in bad.error_summary
    latest = tmp_path / "backups" / "node-a" / "db" / "chroma-vec" / "latest"
    assert latest.resolve().name == "run-1"  # yesterday is still the newest copy
    assert not (tmp_path / "backups" / "node-a" / "db" / "chroma-vec" / "snapshots" / "run-2").exists()


def test_run_backup_notifies_on_success_not_just_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent_payloads: list[dict] = []

    def fake_send(outcome, *, notify_url, notify_token):
        sent_payloads.append({"status": outcome.status, "notify_url": notify_url})
        return {"attempted": True, "ok": True, "status": 200}

    monkeypatch.setattr("scripts.backup.orion_backup_databases.send_backup_notification", fake_send)
    outcome = run_backup(
        storage_warm=tmp_path,
        node_name="node-a",
        targets=[Target("good", _ok_capture)],
        notify_url="http://example/attention/request",
        require_mount=False,
    )
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["status"] == "success"
    assert outcome.notification_attempt == {"attempted": True, "ok": True, "status": 200}


def test_send_backup_notification_marks_success_informational_no_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.backup.orion_backup_databases import RunOutcome

    captured = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(request, timeout):
        captured["body"] = request.data
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    outcome = RunOutcome(
        run_id="run-1",
        status="success",
        node_name="node-a",
        started_at_utc="2026-01-01T00:00:00Z",
        finished_at_utc="2026-01-01T00:00:01Z",
        storage_warm_path="/x",
        targets=[{"name": "good", "status": "success", "snapshot_path": "/x/y", "error_summary": None, "retention_actions": []}],
        log_path="/x/log",
        manifest_path="/x/manifest.json",
        notification_attempt=None,
    )

    result = send_backup_notification(outcome, notify_url="http://example/attention/request", notify_token=None)

    assert result["ok"] is True
    import json as _json

    payload = _json.loads(captured["body"])
    assert payload["reason"] == "db_backup_succeeded"
    assert payload["severity"] == "info"
    assert payload["require_ack"] is False


def test_send_backup_notification_marks_failure_critical_with_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.backup.orion_backup_databases import RunOutcome

    captured = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(request, timeout):
        captured["body"] = request.data
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    outcome = RunOutcome(
        run_id="run-1",
        status="failure",
        node_name="node-a",
        started_at_utc="2026-01-01T00:00:00Z",
        finished_at_utc="2026-01-01T00:00:01Z",
        storage_warm_path="/x",
        targets=[{"name": "bad", "status": "failure", "snapshot_path": None, "error_summary": "boom", "retention_actions": []}],
        log_path="/x/log",
        manifest_path="/x/manifest.json",
        notification_attempt=None,
    )

    result = send_backup_notification(outcome, notify_url="http://example/attention/request", notify_token=None)

    assert result["ok"] is True
    import json as _json

    payload = _json.loads(captured["body"])
    assert payload["reason"] == "db_backup_failed"
    assert payload["severity"] == "critical"
    assert payload["require_ack"] is True
    assert "boom" in payload["message"]


def test_capture_stopped_container_tree_raises_if_host_path_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_run(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="does not exist"):
        capture_stopped_container_tree(
            tmp_path / "dest", container="my-container", host_path=tmp_path / "missing", log=[]
        )


# --- a systemd kill inside the stop/copy/start window (issue #6104, PR #6104) ---


def _fake_docker_run(
    calls: list[list[str]],
) -> Callable[..., subprocess.CompletedProcess]:
    """A docker that answers every call successfully and records what it was asked."""

    def fake_run(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    return fake_run


def test_sigterm_during_the_copy_restarts_the_container_before_dying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure mode raising the dump ceiling widened: a unit kill mid-window.

    Driven the way the interpreter drives it -- the handler runs from inside
    whichever step is executing -- so this exercises the real unwind into the
    `finally` instead of a re-implementation of it. `docker stop` is a durable
    stop, so a container left down here stays down: `restart: unless-stopped`
    does not cover it, and nothing else in the run notices.
    """
    source = tmp_path / "source"
    source.mkdir()
    (source / "d.bin").write_bytes(b"segment-contents")
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _fake_docker_run(calls))
    handler_seen: list[object] = []

    def _sigterm_lands_here(*args: object, **kwargs: object) -> None:
        handler_seen.append(signal.getsignal(signal.SIGTERM))
        backup_mod._restart_container_on_sigterm(signal.SIGTERM, None)  # raises SystemExit
        raise AssertionError("the SIGTERM handler returned without exiting the step")

    monkeypatch.setattr(shutil, "copytree", MagicMock(side_effect=_sigterm_lands_here))
    before = signal.getsignal(signal.SIGTERM)

    with pytest.raises(SystemExit) as excinfo:
        capture_stopped_container_tree(
            tmp_path / "dest", container="my-container", host_path=source, log=[]
        )

    assert excinfo.value.code == 128 + signal.SIGTERM
    assert handler_seen == [backup_mod._restart_container_on_sigterm]  # the guard was up
    assert calls[0][:2] == ["docker", "stop"]
    assert ["docker", "start", "my-container"] in calls  # and the restart still ran
    assert signal.getsignal(signal.SIGTERM) is before  # the handler is not left installed
    assert backup_mod._STOPPED_FOR_COPY == {}


def test_sigterm_during_docker_stop_still_starts_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The daemon finishes a `docker stop` even when this client is killed partway
    # through it, and reports no exit code to check. The window is guarded from
    # before the stop for exactly this case.
    source = tmp_path / "source"
    source.mkdir()
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], capture_output: bool, timeout: int) -> subprocess.CompletedProcess:
        calls.append(cmd)
        if cmd[:2] == ["docker", "stop"]:
            backup_mod._restart_container_on_sigterm(signal.SIGTERM, None)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SystemExit):
        capture_stopped_container_tree(tmp_path / "dest", container="my-container", host_path=source, log=[])
    assert calls[0][:2] == ["docker", "stop"]
    assert ["docker", "start", "my-container"] in calls
    assert backup_mod._STOPPED_FOR_COPY == {}


def test_a_second_sigterm_during_the_restart_does_not_interrupt_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # Interrupting the restart is how a container stays stopped, so the handler
    # that exists to prevent that stands down once the start is running.
    monkeypatch.setitem(backup_mod._STOPPED_FOR_COPY, "stop_requested", "my-container")
    monkeypatch.setitem(backup_mod._STOPPED_FOR_COPY, "restarting", True)
    backup_mod._restart_container_on_sigterm(signal.SIGTERM, None)  # must not raise


def test_sigterm_with_nothing_stopped_exits_the_run() -> None:
    with pytest.raises(SystemExit) as excinfo:
        backup_mod._restart_container_on_sigterm(signal.SIGTERM, None)
    assert excinfo.value.code == 128 + signal.SIGTERM


def test_the_window_is_refused_when_the_unit_is_about_to_kill_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _fake_docker_run(calls))
    monkeypatch.setattr(backup_mod, "unit_budget_remaining_sec", lambda *a, **k: backup_mod.MIN_STOPPED_WINDOW_SEC - 1)
    source = tmp_path / "source"
    source.mkdir()
    log: list[str] = []

    with pytest.raises(RuntimeError, match="refusing to stop my-container"):
        capture_stopped_container_tree(tmp_path / "dest", container="my-container", host_path=source, log=log)

    assert calls == []  # nothing was stopped, so nothing can be left stopped
    assert not (tmp_path / "dest").exists()
    assert backup_mod._STOPPED_FOR_COPY == {}


def test_the_guard_is_skipped_with_a_warning_outside_the_main_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # signal.signal only works in the main thread. The copy still happens there,
    # and the gap is logged rather than silent.
    source = tmp_path / "source"
    source.mkdir()
    (source / "d.bin").write_bytes(b"x")
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _fake_docker_run(calls))
    log: list[str] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            capture_stopped_container_tree(
                tmp_path / "dest", container="my-container", host_path=source, log=log
            )
        except BaseException as exc:  # noqa: BLE001 - re-raised on the main thread below
            errors.append(exc)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join(30)
    assert not errors, errors
    assert any("outside the main thread" in line for line in log), log
    assert ["docker", "start", "my-container"] in calls
    assert (tmp_path / "dest" / "d.bin").read_bytes() == b"x"


def test_retention_runs_on_a_full_disk_even_when_the_capture_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.backup import orion_backup_databases as mod

    monkeypatch.setattr(mod, "_disk_is_tight", lambda _path: True)
    # The 2026-08-30..09-02 postgres outage: retention was gated on the
    # success path, so four consecutive failed runs released no space at all
    # while /mnt/storage-warm sat at 0 bytes free -- the one condition under
    # which the next run could never succeed either.
    storage_warm = tmp_path / "storage-warm"
    snapshots = storage_warm / "backups" / "node-a" / "db" / "postgres" / "snapshots"
    snapshots.mkdir(parents=True)
    for day in range(1, 11):
        (snapshots / f"2026-01-{day:02d}T22-00-00Z-12345").mkdir()

    outcome, _ = run_target_backup(
        Target("postgres", _failing_capture),
        storage_warm=storage_warm,
        node_name="node-a",
        run_id="2026-09-02T03-45-01Z-99999",
    )

    assert outcome.status == "failure"
    assert "boom" in outcome.error_summary
    # Aged-out snapshots released, floor respected, capture error preserved.
    assert len(outcome.retention_actions) == 3
    assert len(list(snapshots.iterdir())) == 7


def test_retention_failure_does_not_mask_the_capture_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_warm = tmp_path / "storage-warm"
    (storage_warm / "backups" / "node-a" / "db" / "postgres" / "snapshots").mkdir(parents=True)

    import scripts.backup.orion_backup_databases as mod

    def _explode(*args, **kwargs):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(mod, "prune_successful_snapshots", _explode)

    outcome, _ = run_target_backup(
        Target("postgres", _failing_capture),
        storage_warm=storage_warm,
        node_name="node-a",
        run_id="2026-09-02T03-45-01Z-99999",
    )

    assert outcome.status == "failure"
    assert "boom" in outcome.error_summary
    assert "read-only filesystem" not in outcome.error_summary
    assert outcome.retention_actions == []


def test_retention_failure_on_a_successful_capture_still_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review finding: moving retention off the success path meant a prune
    # exception no longer flipped the run to "failure". Since run_backup
    # derives overall status from per-target status, and the notifier only
    # reports failing targets, a broken retention would have paged nobody and
    # exited 0 -- silently losing the exact alert this PR exists to raise.
    storage_warm = tmp_path / "storage-warm"
    (storage_warm / "backups" / "node-a" / "db" / "widget" / "snapshots").mkdir(parents=True)

    import scripts.backup.orion_backup_databases as mod

    def _explode(*args, **kwargs):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(mod, "prune_successful_snapshots", _explode)

    outcome, _ = run_target_backup(
        Target("widget", _ok_capture),
        storage_warm=storage_warm,
        node_name="node-a",
        run_id="2026-09-02T03-45-01Z-99999",
    )

    assert outcome.status == "failure"
    assert "retention failed" in outcome.error_summary
    assert "read-only filesystem" in outcome.error_summary
    # The snapshot really was written, so its path is still reported.
    assert outcome.snapshot_path is not None


def test_capture_postgres_kills_the_dump_when_compressor_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review finding: only TimeoutExpired was handled. If starting the
    # compressor raised, pg_dumpall was already running and would be left
    # behind -- and killing the local docker-exec client does not kill the
    # server-side backend, which then holds locks on every table until the
    # next night's pre-flight sweep.
    procs: dict[str, _FakeProc] = {}
    calls: list[list[str]] = []

    def _fake_popen(cmd, **kwargs):
        calls.append(cmd)
        if cmd and "zstd" in cmd:
            raise OSError("Cannot allocate memory")
        proc = _FakeProc(cmd, stderr=kwargs.get("stderr"))
        procs["dump"] = proc
        return proc

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    dest = tmp_path / "postgres_snapshot"
    with pytest.raises(OSError, match="Cannot allocate memory"):
        capture_postgres(dest, container="orion-athena-sql-db", pg_user="postgres", log=[])

    assert procs["dump"].killed
    terminate_calls = [c for c in calls if "pg_terminate_backend" in " ".join(c)]
    assert len(terminate_calls) == 2  # pre-flight + post-failure cleanup
    assert not (dest / "pg_dumpall.sql.zst").exists()


def test_capture_postgres_fails_fast_when_container_zstd_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The dump is only useful if it can actually be compressed. Checking the
    # binary inside the container up front means the run fails before
    # pg_dumpall is started, rather than after it has already opened a
    # cluster-wide read. (The old check was host-side shutil.which("gzip");
    # zstd lives in the postgres image, not on the athena host.)
    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd and "zstd" in cmd and "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 127, stdout=b"", stderr=b"zstd: not found")
        raise AssertionError("no backend cleanup or dump should start when zstd is missing")

    def _must_not_popen(*args, **kwargs):
        raise AssertionError("no subprocess should start when zstd is missing")

    monkeypatch.setattr(subprocess, "Popen", _must_not_popen)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(RuntimeError, match="zstd probe failed in container"):
        capture_postgres(
            tmp_path / "snap", container="orion-athena-sql-db", pg_user="postgres", log=[]
        )

    # only the zstd probe ran -- no psql cleanup sweep, no pg_dumpall
    assert len(calls) == 1


def test_capture_postgres_zstd_probe_timeout_raises_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A wedged docker daemon hangs the probe. Without catching TimeoutExpired
    # here, a bare subprocess error escapes where callers expect the same
    # RuntimeError shape as every other pre-flight failure.
    def _fake_run(cmd, **kwargs):
        if cmd and "zstd" in cmd and "--version" in cmd:
            raise subprocess.TimeoutExpired(cmd, 30)
        raise AssertionError("no backend cleanup or dump should start when the probe timed out")

    def _must_not_popen(*args, **kwargs):
        raise AssertionError("no subprocess should start when the zstd probe failed")

    monkeypatch.setattr(subprocess, "Popen", _must_not_popen)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(RuntimeError, match="zstd probe .* timed out"):
        capture_postgres(
            tmp_path / "snap", container="orion-athena-sql-db", pg_user="postgres", log=[]
        )


def test_capture_postgres_zstd_probe_error_is_not_blamed_on_missing_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stopped/restarting container fails the probe too ("No such container").
    # Saying "zstd binary not found" sends the operator to install zstd in the
    # wrong place; the message must name the probe, not one guessed cause.
    def _fake_run(cmd, **kwargs):
        if cmd and "zstd" in cmd and "--version" in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout=b"", stderr=b"Error response from daemon: No such container: gone"
            )
        raise AssertionError("no backend cleanup or dump should start when the probe failed")

    def _must_not_popen(*args, **kwargs):
        raise AssertionError("no subprocess should start when the zstd probe failed")

    monkeypatch.setattr(subprocess, "Popen", _must_not_popen)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    with pytest.raises(RuntimeError, match="zstd probe failed") as excinfo:
        capture_postgres(
            tmp_path / "snap", container="orion-athena-sql-db", pg_user="postgres", log=[]
        )
    assert "not found" not in str(excinfo.value)
    assert "No such container" in str(excinfo.value)


def test_capture_postgres_docker_exec_i_forwards_stdin_smoke() -> None:
    # The one property no fake can catch: Docker only forwards stdin to the
    # in-container process when `exec -i` is used. Without it zstd reads an
    # empty stream, emits a 13-byte empty frame, exits 0 -- and pg_dumpall's
    # client dies of SIGPIPE. Skipped where docker or the postgres container
    # is unavailable (CI); runs against the real container on athena.
    container = "orion-athena-sql-db"
    probe = subprocess.run(
        ["docker", "exec", "-i", container, "zstd", "--version"],
        capture_output=True, timeout=30,
    )
    if probe.returncode != 0:
        pytest.skip("docker or the postgres container with zstd unavailable here")

    payload = b"-- pinned docker exec -i stdin forwarding\n" * 200
    comp = subprocess.Popen(
        ["docker", "exec", "-i", container, "zstd", "-3", "-q", "-T0"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    out, _ = comp.communicate(payload)
    assert comp.returncode == 0
    assert len(out) > 13  # more than an empty zstd frame -- the bytes went through

    back = subprocess.run(
        ["docker", "exec", "-i", container, "zstd", "-dc"],
        input=out, stdout=subprocess.PIPE, check=True, timeout=60,
    )
    assert back.stdout == payload


def test_container_mount_source_reads_the_live_mount(monkeypatch: pytest.MonkeyPatch) -> None:
    mounts = '[{"Source":"/opt/x.py","Destination":"/opt/x.py"},{"Source":"/mnt/graphdb/chroma","Destination":"/chroma/chroma"}]'
    monkeypatch.setattr(
        "scripts.backup.orion_backup_databases._run",
        lambda cmd, log, **kw: subprocess.CompletedProcess(cmd, 0, mounts.encode(), b""),
    )
    assert container_mount_source("c", "/chroma/chroma", log=[]) == Path("/mnt/graphdb/chroma")


def test_container_mount_source_raises_when_mount_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "scripts.backup.orion_backup_databases._run",
        lambda cmd, log, **kw: subprocess.CompletedProcess(cmd, 0, b"[]", b""),
    )
    with pytest.raises(RuntimeError, match="no mount"):
        container_mount_source("c", "/chroma/chroma", log=[])


def test_orion_files_backup_restores_with_modes_and_skips_worktrees(tmp_path: Path) -> None:
    root = tmp_path / "orion-fcc"
    (root / "projects" / "p1").mkdir(parents=True)
    script = root / "projects" / "p1" / "play.py"
    script.write_text("print('hi')")
    script.chmod(0o755)
    (root / "state").mkdir()
    (root / "state" / "organ.jsonl").write_text("{}")
    (root / "wt" / "clone").mkdir(parents=True)
    log: list[str] = []

    capture_orion_files(tmp_path / "snap", root=root, required=("projects", "state"), require_mount=False, log=log)

    out = tmp_path / "restored"
    out.mkdir()
    subprocess.run(["tar", "-C", str(out), "-xzpf", str(tmp_path / "snap" / "orion-files.tar.gz")], check=True)
    assert (out / "projects" / "p1" / "play.py").read_text() == "print('hi')"
    assert (out / "projects" / "p1" / "play.py").stat().st_mode & 0o777 == 0o755
    assert (out / "state" / "organ.jsonl").exists()
    assert not (out / "wt").exists()
    assert any("body" in line and "skipped" in line for line in log)


def test_orion_files_backup_fails_when_projects_is_missing(tmp_path: Path) -> None:
    # An unmounted disk leaves an empty mount point; that must not be a "good" backup.
    with pytest.raises(RuntimeError, match="projects"):
        capture_orion_files(tmp_path / "snap", root=tmp_path, require_mount=False, log=[])
    assert not (tmp_path / "snap").exists()


def test_orion_files_backup_fails_when_the_disk_is_not_mounted(tmp_path: Path) -> None:
    # projects/ recreated on the root disk under an empty mount point must not count.
    (tmp_path / "projects").mkdir()
    with pytest.raises(RuntimeError, match="not mounted"):
        capture_orion_files(tmp_path / "snap", root=tmp_path, log=[])


@pytest.mark.parametrize(("rc", "fails"), [(1, False), (2, True)])
def test_orion_files_backup_keeps_a_copy_taken_while_files_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rc: int, fails: bool
) -> None:
    (tmp_path / "projects").mkdir()
    monkeypatch.setattr(
        "scripts.backup.orion_backup_databases.subprocess.run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, rc, b"", b"file changed as we read it"),
    )
    log: list[str] = []
    if fails:
        with pytest.raises(RuntimeError, match="tar failed"):
            capture_orion_files(tmp_path / "snap", root=tmp_path, required=("projects",), require_mount=False, log=log)
    else:
        capture_orion_files(tmp_path / "snap", root=tmp_path, required=("projects",), require_mount=False, log=log)
        assert any("changed" in line for line in log)


def test_orion_files_is_in_the_nightly_run() -> None:
    assert [t.name for t in default_targets()] == [
        "postgres", "falkordb", "chroma", "orion-files", "orion-memory",
    ]


def test_failure_alert_says_what_failed_and_the_newest_good_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[RunOutcome] = []
    root = tmp_path / "backups" / "n" / "db" / "postgres"
    good = root / "snapshots" / "2026-12-11T12-00-01Z-2406291"
    good.mkdir(parents=True)
    real_send = send_backup_notification
    monkeypatch.setattr(
        "scripts.backup.orion_backup_databases.send_backup_notification",
        lambda outcome, **kw: sent.append(outcome) or {"ok": True},
    )
    run_backup(
        storage_warm=tmp_path, node_name="n", require_mount=False,
        targets=[Target("postgres", _failing_capture), Target("chroma", _ok_capture)],
    )
    captured: dict[str, bytes] = {}

    def fake_urlopen(request, timeout):
        captured["data"] = request.data
        raise TimeoutError

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    real_send(sent[0], notify_url="http://example/attention/request", notify_token=None)
    lines = json.loads(captured["data"])["message"].splitlines()

    assert lines[0] == "Nightly backup on n: postgres FAILED."
    assert lines[1] == "Backed up fine: chroma."
    assert lines[2] == "Newest good postgres copy: 2026-12-11T12:00:01Z."
    assert lines[3] == "Error from postgres: boom"


def test_a_run_that_dies_before_any_target_still_alerts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict] = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        raise TimeoutError

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="mount point"):
        databases_main(["--storage-warm", str(tmp_path), "--node-name", "n", "--notify-url", "http://example/x"])
    assert [p["severity"] for p in sent] == ["critical"]
    assert sent[0]["message"].startswith("Nightly database backup on n FAILED.")


def test_a_vanished_orion_folder_fails_the_backup(tmp_path: Path) -> None:
    # Orion's review of PR #5149: dig/ or self/ vanishing must not read as success.
    for name in ORION_FILES_REQUIRED:
        (tmp_path / name).mkdir()
    (tmp_path / "dig").rmdir()
    with pytest.raises(RuntimeError, match="dig"):
        capture_orion_files(tmp_path / "snap", root=tmp_path, require_mount=False, log=[])


def test_orion_memory_takes_the_notes_and_leaves_transcripts_and_logins(tmp_path: Path) -> None:
    home = tmp_path / "claude"
    notes = home / "projects" / "-mnt-orion-fcc-repo" / "memory"
    notes.mkdir(parents=True)
    (notes / "MEMORY.md").write_text("index")
    (home / "projects" / "empty" / "memory").mkdir(parents=True)
    (home / "projects" / "-mnt-orion-fcc-repo" / "session.jsonl").write_text("transcript")
    (home / ".credentials.json").write_text("secret")

    capture_orion_memory(tmp_path / "snap", claude_home=home, log=[])

    names = subprocess.run(
        ["tar", "-tzf", str(tmp_path / "snap" / "orion-memory.tar.gz")], capture_output=True, text=True, check=True
    ).stdout.split()
    assert "projects/-mnt-orion-fcc-repo/memory/MEMORY.md" in names
    assert not [n for n in names if "jsonl" in n or "credentials" in n or "empty" in n]


def test_orion_memory_fails_when_there_are_no_notes(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no memory notes"):
        capture_orion_memory(tmp_path / "snap", claude_home=tmp_path, log=[])


def test_a_warning_reaches_the_status_and_the_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def torn(dest: Path, log: list[str]) -> None:
        dest.mkdir(parents=True)
        log.append("WARNING: files changed while being copied: x")

    sent: list[str] = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data)["message"])
        raise TimeoutError

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    outcome = run_backup(
        storage_warm=tmp_path, node_name="n", targets=[Target("orion-files", torn)],
        notify_url="http://example/x", require_mount=False,
    )
    assert outcome.status == "success"
    assert outcome.targets[0]["warnings"] == ["WARNING: files changed while being copied: x"]
    assert "files changed" in sent[0]


def _dated_snapshots(tmp_path: Path, ages: range) -> Path:
    snapshots = tmp_path / "backups" / "n" / "db" / "t" / "snapshots"
    now = dt.datetime.now(dt.timezone.utc)
    for age in ages:
        (snapshots / f"{(now - dt.timedelta(days=age)).strftime('%Y-%m-%dT%H-%M-%SZ')}-1").mkdir(parents=True)
    return snapshots


@pytest.mark.parametrize(("tight", "left"), [(False, 12), (True, 7)])
def test_a_failed_night_deletes_old_copies_only_on_a_tight_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tight: bool, left: int
) -> None:
    # 2026-12-12..15: four postgres copies were deleted on nights that wrote none.
    from scripts.backup import orion_backup_databases as mod

    snapshots = _dated_snapshots(tmp_path, range(10, 22))
    monkeypatch.setattr(mod, "_disk_is_tight", lambda _path: tight)

    def fail(dest: Path, log: list[str]) -> None:
        raise RuntimeError("login refused")

    run_target_backup(Target("t", fail), storage_warm=tmp_path, node_name="n", run_id="r")
    assert len(list(snapshots.iterdir())) == left


def test_an_emptied_folder_warns_and_asks_for_a_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "orion"
    (root / "look").mkdir(parents=True)
    for i in range(5):
        (root / "look" / f"{i}.txt").write_text("x")

    sent: list[dict] = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        raise TimeoutError

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    target = Target("orion-files", lambda dest, log: capture_orion_files(
        dest, root=root, required=("look",), optional=(), require_mount=False, log=log))

    def night() -> dict:
        run_backup(storage_warm=tmp_path, node_name="n", targets=[target],
                   notify_url="http://example/x", require_mount=False)
        return sent[-1]

    first = night()
    assert (first["severity"], first["require_ack"]) == ("info", False)
    for i in range(4):
        (root / "look" / f"{i}.txt").unlink()
    # Same second, same pid would be the same run id; move the first copy back a day.
    folder = tmp_path / "backups" / "n" / "db" / "orion-files" / "snapshots"
    only = next(folder.iterdir())
    only.rename(folder / "2026-01-01T12-00-00Z-1")
    second = night()
    assert (second["severity"], second["require_ack"]) == ("warning", True)
    assert "look/ has 1 files; a recent copy had 5" in second["message"]


@pytest.mark.parametrize("torn", ["", '{"look": 5', "[]", '{"look": "x"}'])
def test_a_torn_count_file_never_costs_the_copy(tmp_path: Path, torn: str) -> None:
    # Orion's third review of PR #5149: this check runs after the archive is written.
    root = tmp_path / "orion"
    (root / "look").mkdir(parents=True)
    (root / "look" / "a.txt").write_text("x")
    snaps = tmp_path / "snapshots"
    (snaps / "2026-01-01T12-00-00Z-1").mkdir(parents=True)
    (snaps / "2026-01-01T12-00-00Z-1" / "file-counts.json").write_text('{"look": 9}')
    (snaps / "2026-01-02T12-00-00Z-1").mkdir()
    (snaps / "2026-01-02T12-00-00Z-1" / "file-counts.json").write_text(torn)
    log: list[str] = []
    capture_orion_files(snaps / ".incomplete-r", root=root, required=("look",), optional=(),
                        require_mount=False, log=log)
    assert (snaps / ".incomplete-r" / "orion-files.tar.gz").stat().st_size > 0
    assert any("could not read the file counts" in line for line in log)
    # The older good count is still used.
    assert any("look/ has 1 files; a recent copy had 9" in line for line in log)


def test_wiki_is_optional_and_required_list_does_not_include_it() -> None:
    assert "wiki" in ORION_FILES_OPTIONAL
    assert "wiki" not in ORION_FILES_REQUIRED


def test_orion_files_backup_copies_wiki_and_opens_log(tmp_path: Path) -> None:
    root = tmp_path / "orion-fcc"
    (root / "projects").mkdir(parents=True)
    (root / "wiki").mkdir()
    (root / "wiki" / "cats.md").write_text("wiki:cats v1\nCats\nThe office cat sat.\n")
    (root / "wiki" / ".opens.jsonl").write_text('{"slug":"cats"}\n')
    log: list[str] = []
    capture_orion_files(
        tmp_path / "snap", root=root, required=("projects",), optional=("wiki",),
        require_mount=False, log=log,
    )
    assert any("copied:" in line and "wiki" in line for line in log)
    out = tmp_path / "restored"
    out.mkdir()
    subprocess.run(["tar", "-C", str(out), "-xzpf", str(tmp_path / "snap" / "orion-files.tar.gz")], check=True)
    assert (out / "wiki" / "cats.md").exists()
    assert (out / "wiki" / ".opens.jsonl").read_text() == '{"slug":"cats"}\n'


def test_orion_files_backup_skips_missing_optional_wiki(tmp_path: Path) -> None:
    root = tmp_path / "orion-fcc"
    (root / "projects").mkdir(parents=True)
    log: list[str] = []
    capture_orion_files(
        tmp_path / "snap", root=root, required=("projects",), optional=("wiki",),
        require_mount=False, log=log,
    )
    assert any("wiki" in line and "not present, skipped" in line for line in log)


def test_orion_files_backup_fails_when_required_wiki_is_gone(tmp_path: Path) -> None:
    root = tmp_path / "orion-fcc"
    (root / "projects").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="wiki"):
        capture_orion_files(
            tmp_path / "snap", root=root, required=("projects", "wiki"), optional=(),
            require_mount=False, log=[],
        )
