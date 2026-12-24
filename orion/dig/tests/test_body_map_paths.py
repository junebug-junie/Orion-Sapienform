"""The shared mapper used by the review-brief preview and the write-time graph.

An atlas that is not passed in is not invented. A service path still maps, and the gap flag is set.
Passing ``atlas=None`` is a test that skipped the live read. It is not "the atlas failed."
"""
from __future__ import annotations

import logging

from orion.dig.body_map import _try_atlas, map_changed_paths


def test_a_service_path_without_an_atlas_is_a_gap(tmp_path):
    entries = map_changed_paths(
        ["services/something-new/app/main.py"],
        root=tmp_path,
        atlas=None,
        importers={},
    )
    assert len(entries) == 1
    assert entries.atlas_unavailable is False
    entry = entries[0]
    assert entry.prefix == "services/something-new/"
    assert entry.atlas_gap is True
    assert entry.organ_id is None
    assert entry.files == 1


def test_a_failed_live_atlas_is_logged_and_marked_unavailable(tmp_path, caplog, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("graph down")

    monkeypatch.setattr("orion.body_atlas.names.load", boom)
    with caplog.at_level(logging.WARNING, logger="orion.dig.body_map"):
        assert _try_atlas() is None
    assert "body_map_atlas_unavailable" in caplog.text
    assert "graph down" in caplog.text
    monkeypatch.setattr("orion.dig.body_map._atlas_cache", None)
    monkeypatch.setattr("orion.dig.body_map._atlas_in_child", lambda: None)
    entries = map_changed_paths(["services/something-new/app/main.py"], root=tmp_path)
    assert entries.atlas_unavailable is True
    assert entries[0].atlas_gap is True and entries[0].organ_id is None


def test_a_successful_atlas_read_is_reused(tmp_path, monkeypatch):
    import orion.dig.body_map as bm

    calls = {"n": 0}

    class _Atlas:
        parts: list = []
        organs: list = []

    sentinel = _Atlas()

    def once():
        calls["n"] += 1
        return sentinel

    monkeypatch.setattr(bm, "_atlas_cache", None)
    monkeypatch.setattr(bm, "_no_rebuild_before", 0.0)
    monkeypatch.setattr(bm, "_atlas_in_child", once)
    first = map_changed_paths(["services/orion-hub/app/main.py"], root=tmp_path, importers={})
    second = map_changed_paths(["services/orion-hub/app/main.py"], root=tmp_path, importers={})
    assert calls["n"] == 1
    assert first.atlas_unavailable is False and second.atlas_unavailable is False


def test_a_failed_atlas_read_is_not_reused(tmp_path, monkeypatch):
    import orion.dig.body_map as bm

    calls = {"n": 0}

    def fail():
        calls["n"] += 1
        return None

    monkeypatch.setattr(bm, "_atlas_cache", None)
    monkeypatch.setattr(bm, "_no_rebuild_before", 0.0)
    monkeypatch.setattr(bm, "_atlas_in_child", fail)
    first = map_changed_paths(["services/orion-hub/app/main.py"], root=tmp_path, importers={})
    monkeypatch.setattr(bm, "_no_rebuild_before", 0.0)   # the short pause after a failure is over
    second = map_changed_paths(["services/orion-hub/app/main.py"], root=tmp_path, importers={})
    assert calls["n"] == 2
    assert first.atlas_unavailable is True and second.atlas_unavailable is True


def test_a_cached_atlas_is_reread_after_its_time(tmp_path, monkeypatch):
    import time

    import orion.dig.body_map as bm

    class _Atlas:
        parts: list = []
        organs: list = []

    calls = {"n": 0}

    def once():
        calls["n"] += 1
        return _Atlas()

    monkeypatch.setattr(bm, "_atlas_in_child", once)
    monkeypatch.setattr(bm, "_no_rebuild_before", 0.0)
    monkeypatch.setattr(bm, "_atlas_cache", (time.monotonic() - bm._ATLAS_TTL_SEC - 1, _Atlas()))
    mapped = map_changed_paths(["services/orion-hub/app/main.py"], root=tmp_path, importers={})
    assert calls["n"] == 1
    assert mapped.atlas_unavailable is False


def test_an_importer_scan_runs_once_and_a_stale_key_is_dropped(tmp_path, monkeypatch):
    import time

    import orion.dig.body_map as bm

    calls = {"n": 0}

    def scan(root, shared):
        calls["n"] += 1
        return {}

    class _Atlas:
        parts: list = []
        organs: list = []

    monkeypatch.setattr(bm, "_cached_live_atlas", lambda: _Atlas())
    monkeypatch.setattr(bm, "_importer_cache", {("stale", ("old",)): (time.monotonic() - 601, {})})
    monkeypatch.setattr("orion.body_atlas.field_notes.classify", lambda _path: ("shared", "orion.dig"))
    monkeypatch.setattr("orion.body_atlas.field_notes.orion_importers", scan)
    map_changed_paths(["orion/dig/body_map.py"], root=tmp_path)
    map_changed_paths(["orion/dig/body_map.py"], root=tmp_path)
    assert calls["n"] == 1
    assert ("stale", ("old",)) not in bm._importer_cache
