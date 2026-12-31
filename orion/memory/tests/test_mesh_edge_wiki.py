"""Mesh-edge loads scratch wiki pages and every version (wiki scratch swing 1)."""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import pytest

from orion.dig import wiki as wiki_mod
from orion.fcc import mesh_edge_hook as hook
from orion.fcc.tests.test_mesh_edge_hook import _bash
from orion.memory import mesh_edge
from orion.memory.mesh_edge import MeshEdgeGuard, MeshEdgeLeak, MeshEdgeUnavailable
from orion.notify.transport import EmailTransport
from orion.schemas.notify import NotificationRequest

CURRENT = "The office cat sat on the warm windowsill today."
OLD = "The cellar door stuck after the rain last night."
SLUG = "cats"
TURN = "turn-wiki-1"


def _page(slug: str, version: int, body: str) -> str:
    return f"wiki:{slug} v{version} turn:{TURN} written:2026-12-25T00:00:00Z\nCats\n{body}\n"


def _wiki(tmp_path: Path, *, current: str = CURRENT, old: str | None = OLD) -> Path:
    home = tmp_path / "fcc"
    wiki = home / "wiki"
    wiki.mkdir(parents=True)
    (wiki / f"{SLUG}.md").write_text(_page(SLUG, 2 if old else 1, current), encoding="utf-8")
    (wiki / f"{SLUG}.v1.md").write_text(_page(SLUG, 1, old or current), encoding="utf-8")
    if old:
        (wiki / f"{SLUG}.v2.md").write_text(_page(SLUG, 2, current), encoding="utf-8")
    return home


def _guard_with_wiki(monkeypatch, home: Path) -> MeshEdgeGuard:
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    mesh_edge._cache.clear()
    monkeypatch.setattr(
        mesh_edge,
        "_load_sync",
        lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", "I am Orion and this is a core page sentence.")]),
    )
    return mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)


def test_github_refuses_a_quote_from_current_wiki_text(tmp_path, monkeypatch):
    guard = _guard_with_wiki(monkeypatch, _wiki(tmp_path))
    with pytest.raises(MeshEdgeLeak) as caught:
        guard.check(f"Note: {CURRENT}", surface="github")
    assert any(h.source.startswith("wiki:") for h in caught.value.hits)


def test_github_refuses_a_quote_unique_to_an_old_version(tmp_path, monkeypatch):
    guard = _guard_with_wiki(monkeypatch, _wiki(tmp_path))
    with pytest.raises(MeshEdgeLeak) as caught:
        guard.check(f"Note: {OLD}", surface="github")
    sources = {h.source for h in caught.value.hits}
    assert any(s.startswith(f"wiki:{SLUG}:v") for s in sources)


def test_block_message_names_wiki_and_the_slug(tmp_path, monkeypatch):
    guard = _guard_with_wiki(monkeypatch, _wiki(tmp_path, old=None))
    msg = hook.decide(_bash(f"gh pr create --title t --body {CURRENT!r}"), guard_loader=lambda: guard)
    assert msg and "wiki" in msg and SLUG in msg


def test_outside_email_refuses_a_wiki_quote(tmp_path, monkeypatch):
    guard = _guard_with_wiki(monkeypatch, _wiki(tmp_path, old=None))
    transport = EmailTransport(
        "smtp.test", 25, "", "", False, "orion@example.test", ["juniper@example.test"],
        guard_loader=lambda: guard,
    )
    req = NotificationRequest(
        source_service="test", event_kind="test", severity="info", title="t", body_text=CURRENT,
    )
    with pytest.raises(MeshEdgeLeak):
        transport.send(req, to_override=["friend@example.test"])


def test_consult_redacts_a_wiki_sentence(tmp_path, monkeypatch):
    guard = _guard_with_wiki(monkeypatch, _wiki(tmp_path, old=None))
    redacted, hits = guard.redact(f"Please read this. {CURRENT} Thanks.")
    assert hits
    assert CURRENT not in redacted


def test_missing_wiki_folder_keeps_todays_guard(tmp_path, monkeypatch):
    home = tmp_path / "fcc"
    home.mkdir()
    guard = _guard_with_wiki(monkeypatch, home)
    guard.check("A clean public sentence about the weather today.", surface="github")


def test_host_session_without_fcc_mount_skips_wiki_and_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "no-such-fcc"))
    mesh_edge._cache.clear()
    monkeypatch.setattr(
        mesh_edge,
        "_load_sync",
        lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", "I am Orion and this is a core page sentence.")]),
    )
    with caplog.at_level(logging.INFO, logger="orion.memory.mesh_edge"):
        guard = mesh_edge.load_guard("postgresql://wiki-skip/x", ttl_sec=0)
    guard.check(CURRENT, surface="github")
    assert any("wiki folder not mounted" in r.getMessage() for r in caplog.records)


def test_unreadable_wiki_on_notify_holds(tmp_path, monkeypatch):
    home = _wiki(tmp_path)
    wiki = home / "wiki"
    wiki.chmod(0o000)
    try:
        monkeypatch.setenv("ORION_DIG_HOME", str(home))
        monkeypatch.setenv("SERVICE_NAME", "notify")
        mesh_edge._cache.clear()
        monkeypatch.setattr(
            mesh_edge,
            "_load_sync",
            lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", "I am Orion and this is a core page sentence.")]),
        )
        with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
            mesh_edge.load_guard("postgresql://wiki-notify/x", ttl_sec=0)
    finally:
        wiki.chmod(0o755)


def test_unreadable_wiki_on_governor_holds(tmp_path, monkeypatch):
    home = _wiki(tmp_path)
    wiki = home / "wiki"
    wiki.chmod(0o000)
    try:
        monkeypatch.setenv("ORION_DIG_HOME", str(home))
        monkeypatch.setenv("SERVICE_NAME", "orion-harness-governor")
        mesh_edge._cache.clear()
        monkeypatch.setattr(
            mesh_edge,
            "_load_sync",
            lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", "I am Orion and this is a core page sentence.")]),
        )
        with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
            mesh_edge.load_guard("postgresql://wiki-gov/x", ttl_sec=0)
    finally:
        wiki.chmod(0o755)


def test_unreadable_wiki_on_hub_or_governor_holds(tmp_path, monkeypatch):
    home = _wiki(tmp_path)
    wiki = home / "wiki"
    wiki.chmod(0o000)
    try:
        monkeypatch.setenv("ORION_DIG_HOME", str(home))
        monkeypatch.setenv("SERVICE_NAME", "hub")
        mesh_edge._cache.clear()
        monkeypatch.setattr(
            mesh_edge,
            "_load_sync",
            lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", "I am Orion and this is a core page sentence.")]),
        )
        with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
            mesh_edge.load_guard("postgresql://wiki-hold/x", ttl_sec=0)
    finally:
        wiki.chmod(0o755)


def test_a_write_then_an_immediate_quote_is_caught(tmp_path, monkeypatch):
    home = tmp_path / "fcc"
    home.mkdir()
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    mesh_edge._cache.clear()
    monkeypatch.setattr(
        mesh_edge,
        "_load_sync",
        lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", "I am Orion and this is a core page sentence.")]),
    )
    first = mesh_edge.load_guard("postgresql://wiki-fresh/x", ttl_sec=300)
    first.check(CURRENT, surface="github")
    wiki = home / "wiki"
    wiki.mkdir()
    (wiki / f"{SLUG}.md").write_text(_page(SLUG, 1, CURRENT), encoding="utf-8")
    (wiki / f"{SLUG}.v1.md").write_text(_page(SLUG, 1, CURRENT), encoding="utf-8")
    second = mesh_edge.load_guard("postgresql://wiki-fresh/x", ttl_sec=300)
    with pytest.raises(MeshEdgeLeak):
        second.check(CURRENT, surface="github")


def test_gh_pr_create_dash_b_is_checked(tmp_path, monkeypatch):
    guard = _guard_with_wiki(monkeypatch, _wiki(tmp_path, old=None))
    msg = hook.decide(_bash(f"gh pr create -b {CURRENT!r}"), guard_loader=lambda: guard)
    assert msg and hook.BLOCK_MARKER in msg


@pytest.fixture(autouse=True)
def _no_kept_wiki_index(monkeypatch):
    monkeypatch.setattr(mesh_edge, "_wiki_index", None)
    monkeypatch.setattr(mesh_edge, "_wiki_merged", None)


def _age(home: Path) -> None:
    old = time.time() - 60
    for path in (home / "wiki").iterdir():
        os.utime(path, (old, old))


def test_a_second_write_in_the_same_clock_tick_is_still_seen(tmp_path, monkeypatch):
    # Same name, size and times: a fresh index is not kept, so the second text is read.
    home = _wiki(tmp_path, old=None)
    real = wiki_mod.guard_files
    now = time.time_ns()
    monkeypatch.setattr(wiki_mod, "guard_files", lambda *a, **kw: [
        (source, path, (1, 100, now, now)) for source, path, _sig in real(*a, **kw)])
    _guard_with_wiki(monkeypatch, home)
    swapped = CURRENT.replace("warm", "cold")
    (home / "wiki" / f"{SLUG}.md").write_text(_page(SLUG, 1, swapped), encoding="utf-8")
    assert mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60).find(swapped)


def test_unchanged_wiki_files_are_not_read_again_and_a_change_is(tmp_path, monkeypatch, caplog):
    home = _wiki(tmp_path, old=None)
    _age(home)
    reads = []
    real = wiki_mod.read_guard_files
    monkeypatch.setattr(wiki_mod, "read_guard_files", lambda files, **kw: reads.append(len(files)) or real(files, **kw))
    with caplog.at_level(logging.INFO, logger="orion.memory.mesh_edge"):
        _guard_with_wiki(monkeypatch, home)
        again = mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)
    assert reads == [2]
    assert again.find(CURRENT)
    line = next(r.getMessage() for r in caplog.records if "mesh_edge_wiki_loaded" in r.getMessage())
    assert "files=2 read=2" in line and "cat" not in line
    # Same length, same name: only the file's times say that it changed.
    swapped = CURRENT.replace("warm", "cold")
    (home / "wiki" / f"{SLUG}.md").write_text(_page(SLUG, 1, swapped), encoding="utf-8")
    assert mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60).find(swapped)
    assert reads == [2, 2]


def test_a_kept_index_does_not_outlive_a_folder_that_became_unreadable(tmp_path, monkeypatch):
    home = _wiki(tmp_path)
    monkeypatch.setenv("SERVICE_NAME", "hub")
    _age(home)
    _guard_with_wiki(monkeypatch, home)
    assert mesh_edge._wiki_index is not None
    (home / "wiki").chmod(0o000)
    try:
        with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
            mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)
    finally:
        (home / "wiki").chmod(0o755)


def test_wiki_read_probe_reports_files_without_an_outbound_write(tmp_path, monkeypatch):
    home = _wiki(tmp_path, old=None)
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    line = mesh_edge.wiki_read_probe()
    assert line.startswith("mesh_edge_wiki_probe ")
    assert "readable=1" in line and "wiki_dir=present" in line and "files=2" in line
    assert CURRENT not in line


def test_wiki_read_probe_distinguishes_absent_wiki_dir_at_deploy(tmp_path, monkeypatch):
    home = tmp_path / "fcc"
    home.mkdir()
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    line = mesh_edge.wiki_read_probe()
    assert line == "mesh_edge_wiki_probe readable=1 wiki_dir=absent files=0"


def test_wiki_read_probe_reports_unreadable_folder(tmp_path, monkeypatch):
    home = _wiki(tmp_path, old=None)
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    (home / "wiki").chmod(0o000)
    try:
        line = mesh_edge.wiki_read_probe()
    finally:
        (home / "wiki").chmod(0o755)
    assert line.startswith("mesh_edge_wiki_probe ")
    assert "readable=0" in line and "wiki_dir=present" in line and "files=0" in line and "err=WikiError" in line
    home.chmod(0o000)
    try:
        parent_line = mesh_edge.wiki_read_probe()
    finally:
        home.chmod(0o755)
    assert "readable=0" in parent_line and "wiki_dir=unknown" in parent_line and "err=WikiError" in parent_line


def test_retro_gateway_service_name_holds_when_wiki_mount_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVICE_NAME", "hub-retro-gateway")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "no-fcc-mount"))
    mesh_edge._cache.clear()
    monkeypatch.setattr(
        mesh_edge,
        "_load_sync",
        lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", "I am Orion and this is a core page sentence.")]),
    )
    with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
        mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)


@pytest.mark.parametrize("limit_attr", ["MAX_WIKI_GUARD_FILES", "MAX_WIKI_GUARD_BYTES"])
def test_guard_ceiling_holds_on_hold_service_and_skips_on_host_session(tmp_path, monkeypatch, caplog, limit_attr):
    home = _wiki(tmp_path, old=None)
    monkeypatch.setattr(mesh_edge, limit_attr, 1)
    monkeypatch.setenv("SERVICE_NAME", "hub")
    with pytest.raises(MeshEdgeUnavailable, match="wiki guard cap exceeded"):
        _guard_with_wiki(monkeypatch, home)
    monkeypatch.setenv("SERVICE_NAME", "host-session")
    with caplog.at_level(logging.WARNING, logger="orion.memory.mesh_edge"):
        guard = _guard_with_wiki(monkeypatch, home)
    assert not guard.find(CURRENT)
    assert "mesh_edge_wiki_cap_exceeded" in caplog.text


def test_warm_check_reuses_merged_guard_without_copying_dicts(tmp_path, monkeypatch):
    home = _wiki(tmp_path, old=None)
    _age(home)
    g1 = _guard_with_wiki(monkeypatch, home)
    g2 = mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)
    assert g2 is g1
    # Reloading the base guard produces a new merged guard with the new base sentence without re-reading wiki files.
    new_base = "A freshly reloaded core memory sentence from Postgres."
    mesh_edge._cache.clear()
    monkeypatch.setattr(mesh_edge, "_load_sync", lambda _dsn: MeshEdgeGuard.from_texts([("page:anchor", new_base)]))
    reads = []
    real_read = wiki_mod.read_guard_files
    monkeypatch.setattr(wiki_mod, "read_guard_files", lambda *a, **kw: reads.append(1) or real_read(*a, **kw))
    g3 = mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)
    assert g3 is not g1
    assert reads == []
    assert g3.find(new_base) and g3.find(CURRENT)
    # Removing all wiki files invalidates both caches and returns the base guard cleanly.
    for path in (home / "wiki").iterdir():
        path.unlink()
    g4 = mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)
    assert g4 is not g3
    assert g4.find(new_base) and not g4.find(CURRENT)
    assert mesh_edge._wiki_index is None and mesh_edge._wiki_merged is None


def test_archived_wiki_page_stays_in_mesh_edge_guard(tmp_path, monkeypatch):
    home = _wiki(tmp_path, old=None)
    (home / "wiki" / ".status.jsonl").write_text(
        '{"slug":"cats","status":"archived","at":"2026-12-27T00:00:00Z","reason":"unused_30d"}\n',
        encoding="utf-8",
    )
    guard = _guard_with_wiki(monkeypatch, home)
    with pytest.raises(MeshEdgeLeak):
        guard.check(f"Quote: {CURRENT}", surface="github")


def test_a_wiki_module_that_cannot_be_imported_holds_instead_of_crashing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "orion.dig.wiki", None)
    with pytest.raises(MeshEdgeUnavailable, match="could not be loaded"):
        _guard_with_wiki(monkeypatch, _wiki(tmp_path))


def test_a_damaged_byte_does_not_hide_the_rest_of_a_page(tmp_path, monkeypatch):
    home = _wiki(tmp_path, old=None)
    with (home / "wiki" / f"{SLUG}.md").open("ab") as fh:
        fh.write(b"\xff\xfe\n")
    assert _guard_with_wiki(monkeypatch, home).find(CURRENT)


@pytest.mark.parametrize("service", ["hub", "host-session"])
def test_an_unreadable_parent_folder_holds_or_skips_and_never_crashes(tmp_path, monkeypatch, caplog, service):
    home = _wiki(tmp_path)
    monkeypatch.setenv("SERVICE_NAME", service)
    home.chmod(0o000)
    try:
        with caplog.at_level(logging.INFO, logger="orion.memory.mesh_edge"):
            if service == "hub":
                with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
                    _guard_with_wiki(monkeypatch, home)
            else:
                _guard_with_wiki(monkeypatch, home)
                assert any("wiki folder not mounted" in r.getMessage() for r in caplog.records)
    finally:
        home.chmod(0o755)


@pytest.mark.parametrize("service", ["hub", "host-session"])
def test_one_bad_file_holds_or_is_skipped_alone(tmp_path, monkeypatch, caplog, service):
    home = _wiki(tmp_path)
    (home / "wiki" / "zz.md").symlink_to(tmp_path / "gone")
    monkeypatch.setenv("SERVICE_NAME", service)
    if service == "hub":
        with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
            _guard_with_wiki(monkeypatch, home)
    else:
        assert _guard_with_wiki(monkeypatch, home).find(CURRENT)
        assert any("wiki_guard_file_skipped" in r.getMessage() for r in caplog.records)


def test_nested_wiki_folder_pages_and_versions_block_in_mesh_edge(tmp_path, monkeypatch):
    home = tmp_path / "fcc"
    nested_dir = home / "wiki" / "emergence-case-studies"
    nested_dir.mkdir(parents=True)
    nested_old = "The earlier nested draft sentence about cedar floorboards stays private."
    nested_cur = "The current nested draft sentence about copper kettle steam stays private."
    (nested_dir / "grader-runs.v1.md").write_text(
        f"wiki:emergence-case-studies/grader-runs v1 turn:t written:2026-12-28T01:00:00Z\nOld\n{nested_old}\n",
        encoding="utf-8",
    )
    (nested_dir / "grader-runs.md").write_text(
        f"wiki:emergence-case-studies/grader-runs v2 turn:t written:2026-12-28T02:00:00Z\nCur\n{nested_cur}\n",
        encoding="utf-8",
    )
    guard = _guard_with_wiki(monkeypatch, home)
    with pytest.raises(MeshEdgeLeak) as exc_cur:
        guard.check(f"Quote: {nested_cur}", surface="github")
    assert any(h.source == "wiki:emergence-case-studies/grader-runs" for h in exc_cur.value.hits)
    with pytest.raises(MeshEdgeLeak) as exc_old:
        guard.check(f"Quote: {nested_old}", surface="github")
    assert any(h.source == "wiki:emergence-case-studies/grader-runs:v1" for h in exc_old.value.hits)


@pytest.mark.parametrize("service", ["hub", "host-session"])
def test_unreadable_or_symlinked_nested_folder_holds_or_skips_in_mesh_edge(tmp_path, monkeypatch, caplog, service):
    home = _wiki(tmp_path)
    nested = home / "wiki" / "locked-notes"
    nested.mkdir()
    (nested / "a.md").write_text("wiki:locked-notes/a v1 turn:t written:2026-12-28T01:00:00Z\nA\nPrivate nested text.\n", encoding="utf-8")
    monkeypatch.setenv("SERVICE_NAME", service)
    nested.chmod(0o000)
    try:
        with caplog.at_level(logging.WARNING, logger="orion.dig.wiki"):
            if service == "hub":
                with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
                    _guard_with_wiki(monkeypatch, home)
            else:
                assert _guard_with_wiki(monkeypatch, home).find(CURRENT)
                assert any("wiki_guard_dir_skipped" in r.getMessage() for r in caplog.records)
    finally:
        nested.chmod(0o755)

    # Symlinked nested folder holds on hub and logs wiki_guard_dir_skipped on host-session.
    caplog.clear()
    outside = tmp_path / "outside-dir"
    outside.mkdir()
    (home / "wiki" / "sym-notes").symlink_to(outside)
    with caplog.at_level(logging.WARNING, logger="orion.dig.wiki"):
        if service == "hub":
            with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
                _guard_with_wiki(monkeypatch, home)
        else:
            assert _guard_with_wiki(monkeypatch, home).find(CURRENT)
            assert any("wiki_guard_dir_skipped" in r.getMessage() for r in caplog.records)


def test_broken_symlink_at_wiki_root_holds_on_hub(tmp_path, monkeypatch):
    home = tmp_path / "fcc"
    home.mkdir()
    (home / "wiki").symlink_to(tmp_path / "does-not-exist")
    monkeypatch.setenv("SERVICE_NAME", "hub")
    with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
        _guard_with_wiki(monkeypatch, home)


def test_off_grammar_deep_and_pending_folders_stay_inside_mesh_edge_guard_and_probe_logs_nested(tmp_path, monkeypatch, caplog):
    home = tmp_path / "fcc"
    repo = tmp_path / "repo"
    deny = repo / "config" / "privacy" / "personal_terms.sha256"
    deny.parent.mkdir(parents=True)
    deny.write_text("0" * 64 + "\n", encoding="utf-8")
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(repo))

    cases = [
        ("UpperFolder/Draft_One.md", "The uppercase hand placed sentence stays inside the mesh edge guard."),
        ("under_score/notes.md", "The underscore folder sentence stays inside the mesh edge guard."),
        ("a/b/c/d/five-deep.md", "The five level deep draft sentence stays inside the mesh edge guard."),
        ("pending/candidate.md", "The pending graduation staging sentence stays inside the mesh edge guard."),
    ]
    for rel, body in cases:
        p = home / "wiki" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"wiki:x v1 turn:t written:2026-12-28T01:00:00Z\nT\n{body}\n", encoding="utf-8")

    # Every hand-placed off-grammar, deep, and pending .md file is guarded and counted.
    files = wiki_mod.guard_files(home, hold_unreadable=True)
    assert len(files) == len(cases)
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    probe = mesh_edge.wiki_read_probe()
    assert "readable=1" in probe and "files=4" in probe and "nested=4" in probe and "scan_ms=" in probe
    assert "sample_nested=wiki:" in probe

    old_t = time.time() - 10
    for p in (home / "wiki").rglob("*.md"):
        os.utime(p, (old_t, old_t))
    with caplog.at_level(logging.INFO, logger="orion.memory.mesh_edge"):
        guard = _guard_with_wiki(monkeypatch, home)
        # Second call hits cached index and logs mesh_edge_wiki_scan with file count and scan_ms.
        mesh_edge.load_guard("postgresql://wiki-test/x", ttl_sec=60)
    for _rel, body in cases:
        with pytest.raises(MeshEdgeLeak):
            guard.check(f"Quote: {body}", surface="github")
    assert any("mesh_edge_wiki_loaded" in r.getMessage() and "nested=4" in r.getMessage() and "scan_ms=" in r.getMessage() for r in caplog.records)
    assert any("mesh_edge_wiki_scan" in r.getMessage() and "files=4" in r.getMessage() and "scan_ms=" in r.getMessage() for r in caplog.records)

    # Corrupt .moves.jsonl line surfaces in wiki_read_probe().
    (home / "wiki" / ".moves.jsonl").write_text("{corrupt\n", encoding="utf-8")
    assert "moves_corrupt=1" in mesh_edge.wiki_read_probe()

    # Dot-named markdown (.priv.md) and crashed atomic temp (.ctl.md.tmp.9999) stay inside the guard!
    dot_body = "The hidden dot markdown sentence about pine needles stays private."
    tmp_body = "The crashed atomic temp sentence about brass lantern glass stays private."
    (home / "wiki" / ".priv.md").write_text(f"wiki:p v1 turn:t written:2026-12-28T01:00:00Z\nP\n{dot_body}\n", encoding="utf-8")
    (home / "wiki" / ".ctl.md.tmp.9999").write_text(f"wiki:c v1 turn:t written:2026-12-28T01:00:00Z\nC\n{tmp_body}\n", encoding="utf-8")
    guard2 = _guard_with_wiki(monkeypatch, home)
    for secret in (dot_body, tmp_body):
        with pytest.raises(MeshEdgeLeak):
            guard2.check(f"Quote: {secret}", surface="github")


@pytest.mark.parametrize("kind", ["dotdir", "maxdepth"])
@pytest.mark.parametrize("service", ["hub", "host-session"])
def test_dot_directory_and_excess_depth_hold_on_hub_and_log_on_host_session(tmp_path, monkeypatch, caplog, kind, service):
    home = _wiki(tmp_path)
    if kind == "dotdir":
        bad = home / "wiki" / ".side"
        bad.mkdir()
        (bad / "quiet.md").write_text("wiki:q v1 turn:t written:2026-12-28T01:00:00Z\nQ\nQuiet.\n", encoding="utf-8")
        expect_err = "err=DotDir"
    else:
        bad = home / "wiki" / Path(*[f"d{i}" for i in range(wiki_mod.GUARD_MAX_DEPTH + 1)])
        bad.mkdir(parents=True)
        (bad / "deep.md").write_text("wiki:d v1 turn:t written:2026-12-28T01:00:00Z\nD\nDeep.\n", encoding="utf-8")
        expect_err = "err=MaxDepth"
    monkeypatch.setenv("SERVICE_NAME", service)
    with caplog.at_level(logging.WARNING, logger="orion.dig.wiki"):
        if service == "hub":
            with pytest.raises(MeshEdgeUnavailable, match="wiki folder unreadable"):
                _guard_with_wiki(monkeypatch, home)
        else:
            assert _guard_with_wiki(monkeypatch, home).find(CURRENT)
            assert any("wiki_guard_dir_skipped" in r.getMessage() and expect_err in r.getMessage() for r in caplog.records)
