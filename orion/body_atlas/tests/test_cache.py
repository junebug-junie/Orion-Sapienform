"""Body lens structure-only cache: atomic write, name stripping, as-of id_space, 36 h staleness."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.body_atlas import cache as C
from orion.body_atlas.model import (
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, FlowV1, OrganV1, PartV1,
)
from orion.body_atlas.organ_ids import OrganIdV1
from orion.body_atlas.reminiscence import BodySnapshotV1, OrganSnapV1


def _atlas(as_of: str = "2026-12-26T06:00:00+00:00") -> BodyAtlasV1:
    parts = [
        PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True),
        PartV1(part_id="part:svc-a", name="svc-a", kind="service", status="live", declared=True),
        PartV1(part_id="part:svc-b", name="svc-b", kind="service", status="live", declared=True),
    ]
    return BodyAtlasV1(
        as_of=as_of,
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True),
        parts=parts,
        flows=[FlowV1(source="part:svc-a", target="part:host:athena", weight=1.0,
                      evidence=["observed_placement"], relation="runs_on")],
        organs=[OrganV1(organ_id="organ:1111111111", member_hash="organ:0000000000",
                        members=["part:svc-a", "part:svc-b"], hub="part:svc-a",
                        internal_weight=1.0, external_weight=0.2, name="secret-organ-name")],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=3, parts_in_organs=2, hosts=1, transient_parts=0, flows=1,
                           organs=1, singleton_organs=0, modularity=0.4, largest_organ_share=1.0),
    )


def test_write_and_read_cache_strips_names_and_labels_snapshot_id_space(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    snaps = [
        BodySnapshotV1(
            episode="2026-11-10",
            taken_at="2026-11-10T12:00:00+00:00",
            atlas_as_of="2026-11-10T12:00:00+00:00",
            parts={"part:svc-a": "live"},
            organs=[OrganSnapV1(organ_id="organ:0000000000", name="secret-pre", members=["part:svc-a", "part:svc-b"])],
        ),
        BodySnapshotV1(
            episode="2026-12-25",
            taken_at="2026-12-25T12:00:00+00:00",
            atlas_as_of="2026-12-25T12:00:00+00:00",
            parts={"part:svc-a": "live"},
            organs=[OrganSnapV1(organ_id="organ:1111111111", name="secret-post", members=["part:svc-a", "part:svc-b"])],
        ),
    ]
    records = [
        OrganIdV1(organ_id="organ:1111111111", member_hash="organ:0000000000",
                  members=["part:svc-a", "part:svc-b"], as_of="2026-11-15T19:12:00+00:00"),
    ]
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    C.write_cache(_atlas(), target, snapshots=snaps, organ_id_records=records, now=now)

    raw = target.read_text(encoding="utf-8")
    assert "secret-organ-name" not in raw
    assert "secret-pre" not in raw
    assert "secret-post" not in raw

    loaded, age_h, is_stale = C.read_cache(target, now=now)
    assert loaded is not None
    assert loaded.status == "ok"
    assert age_h == 6.0
    assert is_stale is False
    assert [s.id_space for s in loaded.snapshots] == ["member_hash", "carried"]

    # After 37 hours -> still readable, flagged is_stale=True
    later = datetime(2026, 12, 26, 6, 0, tzinfo=timezone.utc) + timedelta(hours=37)
    loaded2, age_h2, is_stale2 = C.read_cache(target, now=later)
    assert loaded2 is not None and loaded2.atlas is not None
    assert age_h2 == 37.0
    assert is_stale2 is True


def test_unread_receipt_preserves_prior_atlas_or_writes_unread_only(tmp_path: Path):
    target = tmp_path / "body_lens" / "atlas_latest.json"
    # Missing cache reads cleanly as None
    assert C.read_cache(target) == (None, None, False)

    # First failure with no prior atlas -> unread-only receipt
    r1 = C.write_unread_receipt("bus unreachable", target)
    assert r1.status == "unread" and r1.atlas is None

    # Valid write followed by failed refresh -> preserves prior atlas with unread status
    C.write_cache(_atlas(), target, snapshots=[])
    r2 = C.write_unread_receipt("timeout", target)
    assert r2.status == "unread"
    assert r2.atlas is not None
    assert r2.detail == "timeout"
