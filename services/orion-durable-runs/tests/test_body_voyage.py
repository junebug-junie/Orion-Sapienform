"""Durable-runs body voyage: live cache in, ids out, unread when the atlas is missing."""
from __future__ import annotations

from orion.body_atlas.model import (
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, OrganV1, PartV1,
)
from app import body_voyage as bv


def _atlas() -> BodyAtlasV1:
    return BodyAtlasV1(
        as_of="2026-12-26T07:14:05+00:00",
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True),
        parts=[
            PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True),
            PartV1(part_id="part:live-pool", name="live-pool", kind="service", status="live", declared=True),
            PartV1(part_id="part:orion-bus", name="orion-bus", kind="service", status="live", declared=True),
        ],
        flows=[],
        organs=[OrganV1(organ_id="organ:dddddddddd", members=["part:live-pool", "part:orion-bus"],
                        hub="part:live-pool", internal_weight=1.0, external_weight=1.0,
                        name="must-not-leak")],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=3, parts_in_organs=2, hosts=1, transient_parts=0, flows=0,
                           organs=1, singleton_organs=0, modularity=0.4, largest_organ_share=1.0),
    )


def test_live_voyage_uses_cached_atlas_ids(monkeypatch):
    monkeypatch.setattr(bv, "_cached_live_atlas", lambda: _atlas())
    monkeypatch.setattr(bv, "recent_snapshot_ids", lambda limit=7: [])
    payload = bv.live_voyage()
    assert payload["source"] == "live_atlas"
    blob = str(payload)
    assert "must-not-leak" not in blob
    ids = {n["id"] for frame in payload["frames"] for n in frame["nodes"]}
    assert "organ:dddddddddd" in ids
    assert "part:live-pool" in ids


def test_missing_atlas_is_unread_not_empty_body(monkeypatch):
    monkeypatch.setattr(bv, "_cached_live_atlas", lambda: None)
    payload = bv.live_voyage()
    assert payload["source"] == "unread"
    assert payload["frames"] == []
    assert payload["unread"][0]["source"] == "live_atlas"


def test_refresh_body_lens_cache_writes_clean_cache_and_unread_receipt(monkeypatch, tmp_path):
    monkeypatch.setattr(bv, "_cached_live_atlas", lambda: _atlas())
    ok = bv.refresh_body_lens_cache(tmp_path / "body_lens", self_dir=tmp_path / "self")
    assert ok.status == "ok"
    cache_file = tmp_path / "body_lens" / "atlas_latest.json"
    assert cache_file.is_file()
    assert "must-not-leak" not in cache_file.read_text(encoding="utf-8")

    monkeypatch.setattr(bv, "_cached_live_atlas", lambda: None)
    err = bv.refresh_body_lens_cache(tmp_path / "body_lens", self_dir=tmp_path / "self")
    assert err.status == "unread"
    assert err.atlas is not None  # preserves prior valid atlas with unread status
