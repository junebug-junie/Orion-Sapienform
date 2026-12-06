"""The shared mapper used by the review-brief preview and the write-time graph.

An atlas that is not passed in is not invented. A service path still maps, and the gap flag is set.
"""
from __future__ import annotations

from orion.dig.body_map import map_changed_paths


def test_a_service_path_without_an_atlas_is_a_gap(tmp_path):
    entries = map_changed_paths(
        ["services/something-new/app/main.py"],
        root=tmp_path,
        atlas=None,
        importers={},
    )
    assert len(entries) == 1
    entry = entries[0]
    assert entry.prefix == "services/something-new/"
    assert entry.atlas_gap is True
    assert entry.organ_id is None
    assert entry.files == 1
