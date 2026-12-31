from __future__ import annotations

import datetime as dt

import json
from pathlib import Path
from typing import Any

import pytest

import scripts.backup.orion_backup_mnt_scripts as mnt_scripts_module
from scripts.backup.orion_backup_mnt_scripts import (
    BackupConfig,
    RunOutcome,
    acquire_lock,
    build_paths,
    build_rsync_command,
    cleanup_incomplete_snapshots,
    find_previous_snapshot,
    parse_snapshot_age_utc,
    prune_successful_snapshots,
    main as mnt_scripts_main,
    run_backup,
    send_failure_notification,
    snapshot_timestamp,
    validate_environment,
    write_run_evidence,
)


def test_snapshot_timestamp_is_sortable_utc() -> None:
    assert snapshot_timestamp("2026-05-09T22:00:00+00:00") == "2026-05-09T22-00-00Z"


def test_build_paths_uses_node_scoped_backup_root(tmp_path: Path) -> None:
    cfg = BackupConfig(
        source_path=tmp_path / "scripts",
        storage_warm_path=tmp_path / "storage-warm",
        node_name="node-a",
    )

    paths = build_paths(cfg, run_id="run-1")

    assert paths.base_root == tmp_path / "storage-warm" / "backups" / "node-a" / "mnt-scripts"
    assert paths.snapshots_dir == paths.base_root / "snapshots"
    assert paths.incomplete_snapshot == paths.snapshots_dir / ".incomplete-run-1"
    assert paths.final_snapshot == paths.snapshots_dir / "run-1"
    assert paths.latest_symlink == paths.base_root / "latest"
    assert paths.status_latest == paths.base_root / "status" / "latest.json"
    assert paths.status_run == paths.base_root / "status" / "runs" / "run-1.json"
    assert paths.log_path == paths.base_root / "logs" / "run-1.log"
    assert paths.manifest_path == paths.base_root / "manifests" / "run-1.json"


def test_validate_environment_requires_mounted_source_and_target(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(source_path=source, storage_warm_path=target, node_name="node-a")

    with pytest.raises(RuntimeError, match="/mnt/scripts.*mount point|source.*mount point"):
        validate_environment(cfg, is_mount=lambda path: False, rsync_path="/usr/bin/rsync")


def test_validate_environment_accepts_mounted_paths(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(source_path=source, storage_warm_path=target, node_name="node-a")

    validate_environment(cfg, is_mount=lambda path: True, rsync_path="/usr/bin/rsync")


def test_validate_environment_requires_writable_backup_root_parent(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(source_path=source, storage_warm_path=target, node_name="node-a")

    with pytest.raises(RuntimeError, match="backup root.*writable"):
        validate_environment(
            cfg,
            is_mount=lambda path: True,
            is_writable=lambda path: False,
            rsync_path="/usr/bin/rsync",
        )


def test_validate_environment_writable_check_uses_nearest_existing_parent(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(source_path=source, storage_warm_path=target, node_name="node-a")
    seen: list[Path] = []

    def fake_is_writable(path: Path) -> bool:
        seen.append(path)
        return True

    validate_environment(
        cfg,
        is_mount=lambda path: True,
        is_writable=fake_is_writable,
        rsync_path="/usr/bin/rsync",
    )

    assert seen == [target]


def test_find_previous_snapshot_uses_latest_symlink(tmp_path: Path) -> None:
    root = tmp_path / "storage-warm" / "backups" / "node-a" / "mnt-scripts"
    previous = root / "snapshots" / "2026-05-08T22-00-00Z"
    previous.mkdir(parents=True)
    (root / "latest").symlink_to(previous)

    cfg = BackupConfig(source_path=tmp_path / "scripts", storage_warm_path=tmp_path / "storage-warm", node_name="node-a")
    paths = build_paths(cfg, run_id="run-2")

    assert find_previous_snapshot(paths) == previous


def test_find_previous_snapshot_ignores_latest_if_it_points_to_incomplete(tmp_path: Path) -> None:
    root = tmp_path / "storage-warm" / "backups" / "node-a" / "mnt-scripts"
    snapshots = root / "snapshots"
    complete = snapshots / "2026-05-08T22-00-00Z"
    incomplete = snapshots / ".incomplete-run-9"
    complete.mkdir(parents=True)
    incomplete.mkdir()
    (root / "latest").symlink_to(incomplete)

    cfg = BackupConfig(source_path=tmp_path / "scripts", storage_warm_path=tmp_path / "storage-warm", node_name="node-a")
    paths = build_paths(cfg, run_id="run-2")

    assert find_previous_snapshot(paths) == complete


def test_find_previous_snapshot_falls_back_to_newest_complete_snapshot(tmp_path: Path) -> None:
    root = tmp_path / "storage-warm" / "backups" / "node-a" / "mnt-scripts"
    snapshots = root / "snapshots"
    older = snapshots / "2026-05-07T22-00-00Z"
    newest = snapshots / "2026-05-08T22-00-00Z"
    incomplete = snapshots / ".incomplete-run-9"
    older.mkdir(parents=True)
    newest.mkdir()
    incomplete.mkdir()

    cfg = BackupConfig(source_path=tmp_path / "scripts", storage_warm_path=tmp_path / "storage-warm", node_name="node-a")
    paths = build_paths(cfg, run_id="run-2")

    assert find_previous_snapshot(paths) == newest


def test_build_rsync_command_omits_link_dest_without_previous(tmp_path: Path) -> None:
    cfg = BackupConfig(source_path=tmp_path / "scripts", storage_warm_path=tmp_path / "storage-warm", node_name="node-a")
    paths = build_paths(cfg, run_id="run-1")

    cmd = build_rsync_command(cfg, paths, previous_snapshot=None)

    assert cmd[:4] == ["rsync", "-aHAX", "--numeric-ids", "--delete"]
    assert "--link-dest" not in cmd
    assert str(cfg.source_path) + "/" in cmd
    assert str(paths.incomplete_snapshot) + "/" in cmd


def test_build_rsync_command_uses_previous_snapshot_for_link_dest(tmp_path: Path) -> None:
    cfg = BackupConfig(source_path=tmp_path / "scripts", storage_warm_path=tmp_path / "storage-warm", node_name="node-a")
    paths = build_paths(cfg, run_id="run-2")
    previous = tmp_path / "storage-warm" / "backups" / "node-a" / "mnt-scripts" / "snapshots" / "2026-05-08T22-00-00Z"

    cmd = build_rsync_command(cfg, paths, previous_snapshot=previous)

    assert cmd[:4] == ["rsync", "-aHAX", "--numeric-ids", "--delete"]
    assert "--link-dest" in cmd
    assert str(previous) in cmd


def test_write_run_evidence_updates_latest_status_and_manifest(tmp_path: Path) -> None:
    cfg = BackupConfig(source_path=tmp_path / "scripts", storage_warm_path=tmp_path / "storage-warm", node_name="node-a")
    paths = build_paths(cfg, run_id="run-1")
    outcome = RunOutcome(
        run_id="run-1",
        status="success",
        node_name="node-a",
        started_at_utc="2026-05-09T22:00:00Z",
        finished_at_utc="2026-05-09T22:01:00Z",
        source_path=str(cfg.source_path),
        target_root=str(paths.base_root),
        snapshot_path=str(paths.final_snapshot),
        latest_symlink=str(paths.latest_symlink),
        rsync_exit_code=0,
        error_summary=None,
        log_path=str(paths.log_path),
        manifest_path=str(paths.manifest_path),
        notification_attempt=None,
        retention_actions=[],
        previous_snapshot=None,
        mount_validation={"source": True, "target": True},
    )

    write_run_evidence(paths, outcome)

    assert json.loads(paths.status_latest.read_text())["status"] == "success"
    assert json.loads(paths.status_run.read_text())["run_id"] == "run-1"
    assert json.loads(paths.manifest_path.read_text())["snapshot_path"] == str(paths.final_snapshot)


def test_run_backup_finalizes_snapshot_and_latest_symlink(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(source_path=source, storage_warm_path=target, node_name="node-a", require_mounts=False)

    def fake_run(cmd: list[str], log_path: Path) -> int:
        destination = Path(cmd[-1].rstrip("/"))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "hello.txt").write_text("world\n")
        log_path.write_text("fake rsync ok\n")
        return 0

    outcome = run_backup(cfg, now="2026-05-09T22:00:00+00:00", process_runner=fake_run)

    assert outcome.status == "success"
    assert Path(outcome.snapshot_path or "").is_dir()
    latest = target / "backups" / "node-a" / "mnt-scripts" / "latest"
    assert latest.is_symlink()
    assert latest.resolve() == Path(outcome.snapshot_path or "").resolve()


def test_run_backup_writes_failure_evidence_before_notification(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(
        source_path=source,
        storage_warm_path=target,
        node_name="node-a",
        require_mounts=False,
        notify_url="http://notify.invalid/attention/request",
    )
    seen_status: dict[str, Any] = {}

    def fake_run(cmd: list[str], log_path: Path) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("rsync failed\n")
        return 23

    def fake_notify(outcome: RunOutcome, cfg: BackupConfig) -> dict[str, Any]:
        seen_status["exists"] = Path(outcome.manifest_path).exists()
        return {"attempted": True, "ok": False, "error": "blocked"}

    outcome = run_backup(cfg, now="2026-05-09T22:00:00+00:00", process_runner=fake_run, notifier=fake_notify)

    assert outcome.status == "failure"
    assert seen_status == {"exists": True}
    assert Path(outcome.manifest_path).exists()


def test_run_backup_failure_preserves_previous_latest_symlink(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(source_path=source, storage_warm_path=target, node_name="node-a", require_mounts=False)

    def fake_ok(cmd: list[str], log_path: Path) -> int:
        destination = Path(cmd[-1].rstrip("/"))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "hello.txt").write_text("ok\n")
        log_path.write_text("ok\n")
        return 0

    first = run_backup(cfg, now="2026-05-09T22:00:00+00:00", process_runner=fake_ok)
    assert first.status == "success"
    previous_snapshot = Path(first.snapshot_path or "")
    latest = target / "backups" / "node-a" / "mnt-scripts" / "latest"
    assert latest.resolve() == previous_snapshot.resolve()

    def fake_fail(cmd: list[str], log_path: Path) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("rsync failed\n")
        return 23

    second = run_backup(cfg, now="2026-05-09T22:01:00+00:00", process_runner=fake_fail)
    assert second.status == "failure"
    assert latest.is_symlink()
    assert latest.resolve() == previous_snapshot.resolve()


def test_run_backup_cleans_stale_incomplete_dirs(tmp_path: Path) -> None:
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    snapshots = target / "backups" / "node-a" / "mnt-scripts" / "snapshots"
    snapshots.mkdir(parents=True)
    stale = snapshots / ".incomplete-old-run"
    stale.mkdir()
    (stale / "partial.txt").write_text("leftover\n")
    cfg = BackupConfig(source_path=source, storage_warm_path=target, node_name="node-a", require_mounts=False)

    def fake_run(cmd: list[str], log_path: Path) -> int:
        destination = Path(cmd[-1].rstrip("/"))
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "hello.txt").write_text("world\n")
        log_path.write_text("ok\n")
        return 0

    outcome = run_backup(cfg, now="2026-05-09T22:00:00+00:00", process_runner=fake_run)

    assert outcome.status == "success"
    assert not stale.exists()
    assert cleanup_incomplete_snapshots(snapshots) == []


def test_cli_dry_run_allows_non_mount_fixture_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.backup.orion_backup_mnt_scripts import main

    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()

    rc = main([
        "--source", str(source),
        "--storage-warm", str(target),
        "--node-name", "node-a",
        "--no-require-mounts",
        "--dry-run",
    ])

    assert rc == 0
    assert '"dry_run": true' in capsys.readouterr().out
    lock_path = target / "backups" / "node-a" / "mnt-scripts" / "backup.lock"
    assert not lock_path.exists()


def test_prune_successful_snapshots_keeps_latest_14(tmp_path: Path) -> None:
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    for day in range(1, 17):
        (snapshots / f"2026-05-{day:02d}T22-00-00Z").mkdir()
    (snapshots / ".incomplete-run").mkdir()

    removed = prune_successful_snapshots(snapshots, keep=14)

    assert removed == [
        str(snapshots / "2026-05-01T22-00-00Z"),
        str(snapshots / "2026-05-02T22-00-00Z"),
    ]
    assert not (snapshots / "2026-05-01T22-00-00Z").exists()
    assert (snapshots / ".incomplete-run").exists()


def test_acquire_lock_rejects_second_holder(tmp_path: Path) -> None:
    lock_path = tmp_path / "backup.lock"
    first = acquire_lock(lock_path)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            acquire_lock(lock_path)
    finally:
        first.close()


def test_send_failure_notification_message_includes_run_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = BackupConfig(
        source_path=tmp_path / "scripts",
        storage_warm_path=tmp_path / "storage-warm",
        node_name="node-a",
        notify_url="http://notify.invalid/attention/request",
    )
    target_root = str(tmp_path / "storage-warm" / "backups" / "node-a" / "mnt-scripts")
    outcome = RunOutcome(
        run_id="2026-05-09T22-00-00Z-12345",
        status="failure",
        node_name="node-a",
        started_at_utc="2026-05-09T22:00:00Z",
        finished_at_utc="2026-05-09T22:01:00Z",
        source_path="/mnt/scripts",
        target_root=target_root,
        snapshot_path=None,
        latest_symlink=str(tmp_path / "latest"),
        rsync_exit_code=23,
        error_summary="rsync exited with 23",
        log_path=str(tmp_path / "log.log"),
        manifest_path=str(tmp_path / "manifest.json"),
        notification_attempt=None,
        retention_actions=[],
        previous_snapshot=None,
        mount_validation={"source": True, "target": True},
    )
    captured: dict[str, Any] = {}

    class _FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def fake_urlopen(request: Any, timeout: int = 10) -> _FakeResponse:
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["url"] = request.full_url
        return _FakeResponse()

    monkeypatch.setattr(
        "scripts.backup.orion_backup_mnt_scripts.urllib.request.urlopen", fake_urlopen
    )

    result = send_failure_notification(outcome, cfg)

    assert result == {"attempted": True, "ok": True, "status": 200}
    payload = captured["payload"]
    message = payload["message"]
    assert "node-a" in message
    assert "/mnt/scripts" in message
    assert target_root in message
    assert "2026-05-09T22-00-00Z-12345" in message
    assert "rsync exited with 23" in message


def _make_snapshots(root: Path, days: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for day in days:
        (root / f"{day}T22-00-00Z-12345").mkdir()


def test_prune_age_window_trims_the_span_a_count_alone_leaves_behind(tmp_path: Path) -> None:
    # This fixture is the real live postgres set as of 2026-09-02: exactly 14
    # snapshots (so the count cap removes nothing) spanning 17 days, with the
    # 4-day hole left by the 2026-08-16/17/18 failures. A pure count policy
    # calls this "14 days retained"; it is not.
    snapshots = tmp_path / "snapshots"
    days = ["2026-08-13", "2026-08-14", "2026-08-15"] + [
        f"2026-08-{d:02d}" for d in range(19, 30)
    ]
    assert len(days) == 14
    _make_snapshots(snapshots, days)
    now = dt.datetime(2026, 9, 2, 4, 0, tzinfo=dt.timezone.utc)

    removed = prune_successful_snapshots(
        snapshots, keep=14, max_age_days=14, min_keep=7, now=now
    )

    # cutoff is 2026-08-19T04:00Z; 08-13/14/15 fall outside it, 08-19T22:00Z
    # is inside it by 18 hours and must survive.
    assert [Path(r).name[:10] for r in removed] == ["2026-08-13", "2026-08-14", "2026-08-15"]
    surviving = sorted(p.name[:10] for p in snapshots.iterdir())
    assert surviving[0] == "2026-08-19"
    assert len(surviving) == 11


def test_prune_floor_outranks_the_age_window(tmp_path: Path) -> None:
    # Every snapshot here is months past the window. Without the floor this
    # deletes all ten -- which is precisely what must never happen during a
    # failure streak, when no replacement can be written.
    snapshots = tmp_path / "snapshots"
    _make_snapshots(snapshots, [f"2026-01-{d:02d}" for d in range(1, 11)])
    now = dt.datetime(2026, 9, 2, 4, 0, tzinfo=dt.timezone.utc)

    removed = prune_successful_snapshots(
        snapshots, keep=14, max_age_days=14, min_keep=7, now=now
    )

    assert len(removed) == 3
    assert len(list(snapshots.iterdir())) == 7


def test_prune_never_ages_out_an_unparseable_name(tmp_path: Path) -> None:
    # Deleting a backup because its directory name did not match a pattern is
    # the wrong failure direction; the walk must stop instead.
    snapshots = tmp_path / "snapshots"
    _make_snapshots(snapshots, ["2026-01-01", "2026-01-02"])
    (snapshots / "0000-hand-copied-restore-point").mkdir()
    now = dt.datetime(2026, 9, 2, 4, 0, tzinfo=dt.timezone.utc)

    removed = prune_successful_snapshots(
        snapshots, keep=14, max_age_days=14, min_keep=1, now=now
    )

    # The undateable dir is never deleted -- but it also must not stop the
    # real, months-old snapshots behind it from being pruned. min_keep=1
    # leaves exactly one of the two dated snapshots.
    assert [Path(r).name[:10] for r in removed] == ["2026-01-01"]
    assert (snapshots / "0000-hand-copied-restore-point").exists()


def test_prune_without_max_age_is_count_only(tmp_path: Path) -> None:
    # Default stays the pre-existing behaviour so the age window is opt-in.
    snapshots = tmp_path / "snapshots"
    _make_snapshots(snapshots, [f"2026-01-{d:02d}" for d in range(1, 11)])

    removed = prune_successful_snapshots(snapshots, keep=14)

    assert removed == []
    assert len(list(snapshots.iterdir())) == 10


def test_parse_snapshot_age_handles_both_dir_name_shapes() -> None:
    bare = parse_snapshot_age_utc("2026-09-02T03-45-01Z")
    with_pid = parse_snapshot_age_utc("2026-09-02T03-45-01Z-412548")
    assert bare == dt.datetime(2026, 9, 2, 3, 45, 1, tzinfo=dt.timezone.utc)
    assert with_pid == bare
    assert parse_snapshot_age_utc("latest") is None


def test_prune_count_cap_also_spares_an_unparseable_name(tmp_path: Path) -> None:
    # Review finding: the age window spared undateable names but the count cap
    # did not, so the guarantee held only while the snapshot count stayed
    # under `keep`. An operator parking a manual restore point in snapshots/
    # would have lost it on the 15th night.
    snapshots = tmp_path / "snapshots"
    _make_snapshots(snapshots, [f"2026-05-{d:02d}" for d in range(1, 17)])
    (snapshots / "0000-hand-copied-restore-point").mkdir()

    removed = prune_successful_snapshots(snapshots, keep=14)

    assert (snapshots / "0000-hand-copied-restore-point").exists()
    assert all("0000-" not in r for r in removed)
    # The 16 real snapshots are still trimmed to 14; the extra dir is not
    # counted as one of them.
    assert len(removed) == 2


def test_prune_unparseable_name_does_not_block_the_age_window(tmp_path: Path) -> None:
    # Review finding: an undateable name sorting ahead of the real snapshots
    # sat at the head of the list and stopped the age scan dead, silently
    # disabling retention forever -- the exact disk-fills-up mode this exists
    # to prevent.
    snapshots = tmp_path / "snapshots"
    _make_snapshots(snapshots, [f"2026-01-{d:02d}" for d in range(1, 11)])
    (snapshots / "0000-hand-copied-restore-point").mkdir()
    now = dt.datetime(2026, 9, 2, 4, 0, tzinfo=dt.timezone.utc)

    removed = prune_successful_snapshots(
        snapshots, keep=14, max_age_days=14, min_keep=1, now=now
    )

    # All ten are months past the window and must go; the undateable dir stays.
    assert len(removed) == 9
    assert (snapshots / "0000-hand-copied-restore-point").exists()


def test_cli_rejects_a_retention_floor_below_one(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        mnt_scripts_main(["--min-keep", "0"])
    assert "--min-keep must be at least 1" in capsys.readouterr().err


def test_cli_can_disable_the_age_window(monkeypatch: pytest.MonkeyPatch) -> None:
    # `type=int` cannot express the None the library accepts for count-only
    # retention, so 0 is the documented way to reach it.
    seen: dict = {}

    def _fake_run_backup(cfg, **kwargs):
        seen["max_age_days"] = cfg.max_age_days
        raise SystemExit(0)

    monkeypatch.setattr(mnt_scripts_module, "run_backup", _fake_run_backup)
    with pytest.raises(SystemExit):
        mnt_scripts_main(["--max-age-days", "0"])
    assert seen["max_age_days"] is None


def test_retention_failure_on_a_successful_rsync_still_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same review finding as the db lane: retention moved off the success path,
    # so a prune exception stopped flipping the run to "failure". The notifier
    # is gated on that status, so a broken retention would page nobody and
    # exit 0 -- silently losing the alert.
    source = tmp_path / "scripts"
    target = tmp_path / "storage-warm"
    source.mkdir()
    target.mkdir()
    cfg = BackupConfig(
        source_path=source, storage_warm_path=target, node_name="node-a", require_mounts=False
    )

    def fake_run(cmd: list[str], log_path: Path) -> int:
        destination = Path(cmd[-1].rstrip("/"))
        destination.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fake rsync ok\n")
        return 0

    def _explode(*args, **kwargs):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(mnt_scripts_module, "prune_successful_snapshots", _explode)

    outcome = run_backup(cfg, now="2026-05-09T22:00:00+00:00", process_runner=fake_run)

    assert outcome.status == "failure"
    assert "retention failed" in outcome.error_summary
    assert "read-only filesystem" in outcome.error_summary


@pytest.mark.parametrize(
    ("argv", "env", "expected"),
    [
        ([], None, mnt_scripts_module.DEFAULT_NOTIFY_URL),
        ([], "", ""),
        ([], "http://other/attention/request", "http://other/attention/request"),
        # Fixture runs must never page Juniper.
        (["--no-require-mounts"], None, None),
    ],
)
def test_cli_alerts_by_default_only_for_a_real_run(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], env: str | None, expected: str | None
) -> None:
    # athena has no env file for this job, so without a default a failed
    # /mnt/scripts backup told nobody.
    seen: dict = {}

    def _fake_run_backup(cfg, **kwargs):
        seen["notify_url"] = cfg.notify_url
        raise SystemExit(0)

    monkeypatch.setattr(mnt_scripts_module, "run_backup", _fake_run_backup)
    if env is None:
        monkeypatch.delenv("ORION_BACKUP_NOTIFY_URL", raising=False)
    else:
        monkeypatch.setenv("ORION_BACKUP_NOTIFY_URL", env)
    with pytest.raises(SystemExit):
        mnt_scripts_main(argv)
    assert seen["notify_url"] == expected


def test_a_run_that_dies_before_rsync_still_alerts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[bytes] = []

    def fake_urlopen(request, timeout):
        sent.append(request.data)
        raise TimeoutError

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="must be a mount point"):
        mnt_scripts_main(
            ["--source", str(tmp_path), "--storage-warm", str(tmp_path), "--node-name", "n", "--notify-url", "http://x/y"]
        )
    assert len(sent) == 1 and b"/mnt/scripts backup on n FAILED" in sent[0]
