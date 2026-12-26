"""Mesh-edge loads scratch wiki pages and every version (wiki scratch swing 1)."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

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
