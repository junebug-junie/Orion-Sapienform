"""The nightly AI Town copy is kept, and announced to circe, only after both checks pass."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.backup import orion_backup_ai_town as town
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
    monkeypatch.setattr(town, "restore_check", lambda *a, **kw: {"worlds": 1})
    snapshots = tmp_path / "backups" / "n" / "db" / "ai-town" / "snapshots"
    return lambda: town.main(["--disk", str(tmp_path), "--notify-url", ""]), markers, alerts, snapshots


def test_a_checked_copy_is_kept_and_announced(job):
    run, markers, alerts, snapshots = job
    assert run() == 0
    [copy] = [p for p in snapshots.iterdir()]
    assert markers == [(copy.name, str(copy))] and alerts == []
    assert json.loads((copy / "checked.json").read_text())["documents"] == 1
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
    assert f"AITOWN_BACKUP_MARKER:-{town.MARKER}}}" in pre
    assert f"AGE_S > {TOWN_COPY_MAX_AGE_HOURS * 3600} " in pre


NOW = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.timezone.utc)


@pytest.mark.parametrize("name, status", [
    ("2026-12-26T10-00-00Z-1", "success"), ("2026-12-25T10-00-00Z-1", "failure"),
    (".incomplete-2026-12-26T10-00-00Z-1", "failure"), (None, "failure"),
])
def test_age_check(tmp_path, name, status):
    if name:
        (tmp_path / "backups" / "n" / "db" / "ai-town" / "snapshots" / name).mkdir(parents=True)
    assert check_town_copy_age(disk=tmp_path, node_name="n", now=NOW).status == status


def test_an_old_town_copy_fails_the_database_run_but_not_its_targets(tmp_path):
    def ok(dest, log):
        dest.mkdir(parents=True)

    outcome = run_backup(storage_warm=tmp_path, node_name="n", targets=[Target("postgres", ok)], require_mount=False,
                         age_checks=(lambda: check_town_copy_age(disk=tmp_path, node_name="n", now=NOW),))
    assert outcome.status == "failure"
    assert [(t["name"], t["status"]) for t in outcome.targets] == [("postgres", "success"), ("ai-town", "failure")]
