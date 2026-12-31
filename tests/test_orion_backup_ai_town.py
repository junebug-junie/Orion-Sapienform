"""The nightly AI Town copy is kept, and announced to circe, only after both checks pass."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts.backup import orion_backup_ai_town as town
from scripts.backup.orion_backup_mnt_scripts import prune_successful_snapshots
from scripts.backup.orion_backup_databases import (
    TOWN_COPY_MAX_AGE_HOURS,
    Target,
    check_town_copy_age,
    run_backup,
)

REPO = Path(__file__).resolve().parents[1]


def _export(path: Path, *, messages: int = 1200, players: list | None = None, drop: str | None = None,
            blob: bytes = b"img", reverse: bool = False) -> Path:
    tables = {
        "worlds": [{"_id": "w1", "players": [{"id": "p:1"}] if players is None else players}],
        "simState": [{"_id": "s1", "state": {"day": 3}}],
        "messages": [{"_id": f"m{i}", "text": f"line {i}"} for i in range(messages)],
    }
    tables.pop(drop, None)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("README.md", "x")
        z.writestr("_tables/documents.jsonl", json.dumps({"made": str(path)}) + "\n")
        z.writestr("_storage/documents.jsonl", "")
        z.writestr("_storage/abc.png", blob)
        for name, docs in tables.items():
            rows = [json.dumps(d) for d in (reversed(docs) if reverse else docs)]
            z.writestr(f"{name}/documents.jsonl", "\n".join(rows) + "\n")
    return path


def test_identical_exports_pass_in_any_row_order(tmp_path):
    counts = town.compare_exports(_export(tmp_path / "a.zip"), _export(tmp_path / "b.zip", reverse=True))
    assert counts == {"_storage": 1, "messages": 1200, "simState": 1, "worlds": 1}


@pytest.mark.parametrize("change", [{"messages": 1199}, {"drop": "simState"}, {"blob": b"other"}])
def test_a_restore_that_differs_fails(tmp_path, change):
    with pytest.raises(RuntimeError, match="differs from the export"):
        town.compare_exports(_export(tmp_path / "a.zip"), _export(tmp_path / "b.zip", **change))


@pytest.mark.parametrize("shape, reason", [
    ({"players": []}, "no saved world"), ({"drop": "simState"}, "no saved world"), ({"messages": 10}, "looks emptied"),
])
def test_an_emptied_town_fails_even_when_it_restores_identically(tmp_path, shape, reason):
    with pytest.raises(RuntimeError, match=reason):
        town.compare_exports(_export(tmp_path / "a.zip", **shape), _export(tmp_path / "b.zip", **shape))


def test_a_file_changed_in_transit_fails(tmp_path):
    for name in town.COPIED_FILES:
        (tmp_path / name).write_bytes(b"good")
    good = hashlib.sha256(b"good").hexdigest()
    facts = {name: good for name in town.COPIED_FILES}
    town.check_checksums(tmp_path, facts)
    (tmp_path / "export.zip").write_bytes(b"torn")
    with pytest.raises(RuntimeError, match="checksum of export.zip"):
        town.check_checksums(tmp_path, facts)


def _kept(root: Path, name: str, **tables: int) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "checked.json").write_text(json.dumps({"tables": tables}))


@pytest.mark.parametrize("messages, inputs, warned, refused", [
    (100, 100, [], False), (90, 10, ["inputs"], False), (10, 100, ["messages"], True), (0, 0, ["inputs", "messages"], True),
])
def test_rows_missing_since_the_last_copy(tmp_path, messages, inputs, warned, refused):
    """Trimmed tables may shrink; losing over half of the rest is refused."""
    _kept(tmp_path, "2026-12-25T10-00-00Z-1", messages=100, inputs=100)
    log: list[str] = []
    counts = {"messages": messages, "inputs": inputs}
    if refused:
        with pytest.raises(RuntimeError, match="history fell from 100"):
            town.check_against_kept_copies(counts, tmp_path, log=log)
    else:
        town.check_against_kept_copies(counts, tmp_path, log=log)
    assert [line.split()[1] for line in log] == warned


def test_a_slow_loss_is_measured_from_the_fullest_copy(tmp_path):
    """60% of the night before every night never trips a check against the newest copy only."""
    _kept(tmp_path, "2026-12-25T10-00-00Z-1", messages=100)
    _kept(tmp_path, "2026-12-26T10-00-00Z-1", messages=60)
    with pytest.raises(RuntimeError, match="fell from 100 rows in 2026-12-25T10-00-00Z-1 to 36"):
        town.check_against_kept_copies({"messages": 36}, tmp_path, log=[])


def test_the_first_copy_is_measured_from_the_hand_made_one(tmp_path):
    town.check_against_kept_copies({"messages": town.FIRST_HISTORY}, tmp_path, log=[])
    with pytest.raises(RuntimeError, match="hand-made copy of 2026-12-24"):
        town.check_against_kept_copies({"messages": 1200, "inputs": 200_000}, tmp_path, log=[])


def test_a_copy_set_aside_by_name_is_never_pruned(tmp_path):
    """README: how to keep the world from before a rule change."""
    names = ["before-first-rule-change", *(f"2026-12-{d:02d}T10-00-00Z-1" for d in range(1, 21))]
    for name in names:
        (tmp_path / name).mkdir()
    prune_successful_snapshots(tmp_path, keep=1, max_age_days=1, now=dt.datetime(2027, 6, 1, tzinfo=dt.timezone.utc))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-12-20T10-00-00Z-1", "before-first-rule-change"]


def test_a_loss_juniper_accepted_does_not_block_later_copies(tmp_path, monkeypatch):
    snapshots = tmp_path / "snapshots"
    _kept(snapshots, "2026-12-25T10-00-00Z-1", messages=100_000)
    small = {"messages": 2000}
    accept = tmp_path / town.LOSS_BASELINE
    with pytest.raises(RuntimeError, match=f"date -u .*Z 2000' > {accept}"):
        town.check_against_kept_copies(small, snapshots, log=[])
    monkeypatch.setattr(town.dt, "datetime", type("Clock", (dt.datetime,), {
        "now": classmethod(lambda cls, tz=None: dt.datetime(2026, 12, 27, tzinfo=dt.timezone.utc))}))
    accept.write_text("2026-12-26T09-00-00Z 2000\n")
    town.check_against_kept_copies(small, snapshots, log=[])
    with pytest.raises(RuntimeError, match="fell from 2000 rows in the loss accepted"):  # a second loss, before any new copy
        town.check_against_kept_copies({"messages": 900}, snapshots, log=[])
    _kept(snapshots, "2026-12-26T10-00-00Z-1", messages=3000)
    with pytest.raises(RuntimeError, match="fell from 3000 rows in 2026-12-26"):
        town.check_against_kept_copies({"messages": 1200}, snapshots, log=[])
    for wrong in ("yesterday", "2026-12-26T09-00-00Z", "2027-12-26T09-00-00Z 2000"):
        accept.write_text(wrong)
        with pytest.raises(RuntimeError, match="must hold a past time"):
            town.check_against_kept_copies(small, snapshots, log=[])


@pytest.mark.parametrize("processed, warned", [(8, True), (7, False), (9, False)])
def test_waiting_inputs_deleted_by_the_engine_recovery_only_warn(tmp_path, processed, warned):
    """The recovery leaves nothing waiting. With 8 still waiting, or 9 already processed, 9 was missed: refuse."""
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("inputs/documents.jsonl", '{"engineId": "g", "number": 7.0}\n{"engineId": "g", "number": 8.0}\n')
        z.writestr("inputCounters/documents.jsonl", '{"engineId": "g", "nextNumber": 10.0}\n')
        z.writestr("engines/documents.jsonl", json.dumps({"_id": "g", "processedInputNumber": processed}) + "\n")
        z.writestr("worldStatus/documents.jsonl", '{"status": "running"}\n')
    log: list[str] = []
    if warned:
        assert town.check_same_moment(tmp_path / "a.zip", log=log) == "running" and len(log) == 1
    else:
        with pytest.raises(RuntimeError, match="mixes two moments"):
            town.check_same_moment(tmp_path / "a.zip", log=log)


def test_an_engine_ahead_of_the_last_input_is_refused_even_when_the_counter_agrees(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("inputs/documents.jsonl", '{"engineId": "g", "number": 8.0}\n')
        z.writestr("inputCounters/documents.jsonl", '{"engineId": "g", "nextNumber": 9.0}\n')
        z.writestr("engines/documents.jsonl", '{"_id": "g", "processedInputNumber": 9.0}\n')
    with pytest.raises(RuntimeError, match="already processed number 9"):
        town.check_same_moment(tmp_path / "a.zip", log=[])


@pytest.mark.parametrize("numbers, following, embedding, refused, warned", [
    ([7, 8, 9], 10, "e1", False, 0),
    ([7, 8], 10, "e1", True, 0),        # counter read after an input the export missed
    ([7, 8, 9, 10], 10, "e1", True, 0),  # and the other way round
    ([7, 9], 10, "e1", False, 1),        # recoverFrozenEngine deleted one: a gap, not a mix
    ([7, 7, 9], 10, "e1", False, 1),
    ([], 10, "e1", False, 1),
    ([7, 8, 9], None, "e1", True, 0),
    ([7, 8, 9], 10, "gone", False, 1),
    ([], None, "e1", False, 0),
])
def test_an_export_that_mixes_two_moments(tmp_path, numbers, following, embedding, refused, warned):
    tables = {
        "inputs": [{"engineId": "g", "number": float(n)} for n in numbers],
        "inputCounters": [{"engineId": "g", "nextNumber": float(following)}] if following else [],
        "memories": [{"embeddingId": embedding}],
        "memoryEmbeddings": [{"_id": "e1"}],
    }
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for name, docs in tables.items():
            z.writestr(f"{name}/documents.jsonl", "".join(json.dumps(d) + "\n" for d in docs))
    log: list[str] = []
    if refused:
        with pytest.raises(RuntimeError, match="mixes two moments"):
            town.check_same_moment(tmp_path / "a.zip", log=log)
    else:
        town.check_same_moment(tmp_path / "a.zip", log=log)
    assert len(log) == warned


def test_a_part_of_the_export_the_check_cannot_compare_is_refused(tmp_path):
    path = _export(tmp_path / "a.zip")
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("_components/x/documents.jsonl", "{}\n")
    with pytest.raises(RuntimeError, match="cannot compare: _components"):
        town.read_export(path)


@pytest.fixture
def docker(monkeypatch):
    """Every docker command restore_check runs, with a server that answers at once."""
    calls: list[list[str]] = []

    def run(cmd, **kw):
        calls.append(cmd)
        out = "abc123\n" if cmd[:2] == ["docker", "ps"] else "key\n"
        return subprocess.CompletedProcess(cmd, 0, out if kw.get("text") else b"", "" if kw.get("text") else b"")

    monkeypatch.setattr(town.subprocess, "run", run)
    return calls


def _restore(tmp_path, log):
    return town.restore_check(_export(tmp_path / "export.zip"), tag="t", cli_version="1.0.0", cli_dir=tmp_path / "cli" / "1.0.0",
                              scratch=tmp_path / "scratch", log=log)


@pytest.mark.parametrize("step", ["-d", "import"])
def test_a_timeout_removes_the_containers_and_keeps_its_own_error(tmp_path, docker, monkeypatch, step):
    answer = town.subprocess.run

    def run(cmd, **kw):
        if cmd[:2] == ["docker", "run"] and step in cmd:
            docker.append(cmd)
            raise subprocess.TimeoutExpired(cmd, 1)
        return answer(cmd, **kw)

    monkeypatch.setattr(town.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        _restore(tmp_path, [])
    assert docker[-1] == ["docker", "rm", "-f", "abc123"]
    assert not (tmp_path / "scratch").exists()
    # The removal finds containers by label, so every one that is started must carry it.
    started = [c for c in docker if c[:2] == ["docker", "run"]]
    assert started and all(town.LABEL in c for c in started)


def test_restore_check_keeps_secrets_out_of_the_log(tmp_path, docker, monkeypatch):
    monkeypatch.setattr(town, "compare_exports", lambda a, b: {"worlds": 1})
    log: list[str] = []
    assert _restore(tmp_path, log) == {"worlds": 1}
    assert "ADMIN_KEY" in "\n".join(log) and "ADMIN_KEY=" not in "\n".join(log) and "SECRET=" not in "\n".join(log)


def test_a_half_finished_cli_install_is_not_reused(tmp_path, docker):
    part = tmp_path / "cli" / ".1.0.0.part"
    (part / "node_modules").mkdir(parents=True)
    town._install_cli(tmp_path / "cli" / "1.0.0", "1.0.0", user="1:1", log=[])
    assert [p.name for p in (tmp_path / "cli").iterdir()] == ["1.0.0"]
    assert not (tmp_path / "cli" / "1.0.0" / "node_modules").exists()


@pytest.fixture
def job(tmp_path, monkeypatch):
    """main() on a temp disk, with circe, Docker and notify replaced."""
    markers: list[tuple[str, str]] = []
    alerts: list[Exception] = []
    monkeypatch.setattr(town, "run_backup", lambda **kw: run_backup(**kw, node_name="n", require_mount=False))
    monkeypatch.setattr(town, "write_marker", lambda run_id, path: markers.append((run_id, path)))
    monkeypatch.setattr(town, "send_crash_notification", lambda job, exc, **kw: alerts.append(exc))
    monkeypatch.setattr(town, "ensure_server_image", lambda *a, **kw: "tag")

    def export(dest, *, run_name, log):
        _export(dest / "export.zip")
        (dest / "server-settings.env").write_text("A=1\n")
        return {**{n: hashlib.sha256((dest / n).read_bytes()).hexdigest() for n in town.COPIED_FILES},
                "image": "sha256:" + "a" * 64, "cli": "1.0.0"}

    monkeypatch.setattr(town, "export_from_circe", export)
    monkeypatch.setattr(town, "restore_check", lambda *a, **kw: {"messages": town.FIRST_HISTORY})
    snapshots = tmp_path / "backups" / "n" / "db" / "ai-town" / "snapshots"
    return lambda: town.main(["--disk", str(tmp_path), "--notify-url", ""]), markers, alerts, snapshots


def test_a_checked_copy_is_kept_and_announced(job):
    run, markers, alerts, snapshots = job
    assert run() == 0
    [copy] = [p for p in snapshots.iterdir()]
    assert markers == [(copy.name, str(copy))] and alerts == []
    assert json.loads((copy / "checked.json").read_text())["documents"] == town.FIRST_HISTORY
    assert (copy / "export.zip").stat().st_mode & 0o077 == 0


def test_a_failed_restore_keeps_nothing_and_does_not_open_the_deploy_gate(job, monkeypatch):
    run, markers, _, snapshots = job

    def broken(*a, **kw):
        raise RuntimeError("the restored town differs")

    monkeypatch.setattr(town, "restore_check", broken)
    assert run() == 1
    assert markers == [] and list(snapshots.iterdir()) == []


def test_a_marker_that_cannot_be_written_alerts(job, monkeypatch):
    run, _, alerts, _ = job

    def refused(*a):
        raise RuntimeError("circe unreachable")

    monkeypatch.setattr(town, "write_marker", refused)
    with pytest.raises(RuntimeError):
        run()
    assert len(alerts) == 1


def test_marker_is_the_line_and_the_file_pre_rebuild_reads(monkeypatch):
    sent = []
    monkeypatch.setattr(town, "_ssh", lambda script, **kw: sent.append(script))
    town.write_marker("2026-12-25T10-00-00Z-42", "/backups/one")
    assert "'2026-12-25T10:00:00Z /backups/one'" in sent[0]
    pre = (REPO / "services/orion-ai-town/scripts/pre_rebuild.sh").read_text()
    assert f"AITOWN_TEST_BACKUP_MARKER:-{town.MARKER}}}" in pre
    assert f"AGE_S > {TOWN_COPY_MAX_AGE_HOURS * 3600} " in pre


NOW = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.timezone.utc)


def _checked_copy(disk: Path, name: str) -> Path:
    copy = disk / "backups" / "n" / "db" / "ai-town" / "snapshots" / name
    copy.mkdir(parents=True)
    (copy / "export.zip").write_bytes(b"town")
    (copy / "checked.json").write_text(json.dumps({"sha256": {"export.zip": hashlib.sha256(b"town").hexdigest()}}))
    return copy


@pytest.mark.parametrize("name, status", [
    ("2026-12-26T10-00-00Z-1", "success"), ("2026-12-25T10-00-00Z-1", "failure"),
    (".incomplete-2026-12-26T10-00-00Z-1", "failure"), (None, "failure"),
])
def test_age_check(tmp_path, name, status):
    if name:
        _checked_copy(tmp_path, name)
    assert check_town_copy_age(disk=tmp_path, node_name="n", now=NOW, require_mount=False).status == status


@pytest.mark.parametrize("damage, reason", [
    (lambda copy: (copy / "export.zip").write_bytes(b"other"), "not the file that was checked"),
    (lambda copy: (copy / "export.zip").unlink(), "could not read"),
    (lambda copy: (copy / "checked.json").unlink(), "could not read"),
    (lambda copy: (copy / "checked.json").write_text("{"), "could not read"),
    (lambda copy: (copy / "checked.json").write_text("null"), "could not read"),
])
def test_a_damaged_newest_copy_is_not_called_a_copy(tmp_path, damage, reason):
    copy = _checked_copy(tmp_path, f"{NOW:%Y-%m-%dT%H-%M-%SZ}-1")
    assert check_town_copy_age(disk=tmp_path, node_name="n", now=NOW, require_mount=False).status == "success"
    damage(copy)
    outcome = check_town_copy_age(disk=tmp_path, node_name="n", now=NOW, require_mount=False)
    assert outcome.status == "failure" and reason in outcome.error_summary


def test_an_unmounted_town_disk_is_named_as_that(tmp_path):
    outcome = check_town_copy_age(disk=tmp_path, node_name="n", now=NOW)
    assert outcome.status == "failure" and "is not mounted" in outcome.error_summary


def test_an_unreadable_town_disk_is_reported_not_raised(monkeypatch, tmp_path):
    def broken(_):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr("scripts.backup.orion_backup_databases._last_good_utc", broken)
    outcome = check_town_copy_age(disk=tmp_path, node_name="n", now=NOW, require_mount=False)
    assert outcome.status == "failure" and "Input/output error" in outcome.error_summary


def test_an_old_town_copy_fails_the_database_run_but_not_its_targets(tmp_path):
    def ok(dest, log):
        dest.mkdir(parents=True)

    outcome = run_backup(storage_warm=tmp_path, node_name="n", targets=[Target("postgres", ok)], require_mount=False,
                         age_checks=(lambda: check_town_copy_age(disk=tmp_path, node_name="n", now=NOW, require_mount=False),))
    assert outcome.status == "failure"
    assert [(t["name"], t["status"]) for t in outcome.targets] == [("postgres", "success"), ("ai-town", "failure")]
