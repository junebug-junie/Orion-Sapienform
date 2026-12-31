"""app/vision_album.py: the fire-time album hook (walkway-album proj_4269e590371d).

Pure filesystem: a fake ring of named JPEGs, a tmp album dir. No DB, no wall
clock — ``now`` is a parameter for exactly this.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

from app.vision_album import capture_event_frame, frame_prefix, nearest, slugify

NOW = datetime(2026, 12, 31, 15, 0, 0, tzinfo=timezone.utc)


def _ring(tmp_path, ages_sec, prefix="walkway_walkway"):
    """Fake ring: one frame per age, named like orion-vision-host writes them."""
    ring = tmp_path / "ring"
    ring.mkdir()
    for age in ages_sec:
        ms = int((NOW - timedelta(milliseconds=age)).timestamp() * 1000)
        (ring / f"{prefix}_{ms}_abcd.jpg").write_bytes(b"jpeg-bytes-" + str(age).encode())
    return str(ring)


def _album(tmp_path):
    d = tmp_path / "album"
    d.mkdir()
    return str(d)


def _rows(album_dir):
    with open(os.path.join(album_dir, "album.jsonl"), "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_slugify_names_the_thing_not_the_hash():
    # the two frames kept live 2026-12-30 (proj_4269e590371d album.jsonl)
    assert slugify(["vehicle d84f38"], "vehicle d84f38 did not come by 16:16") == "vehicle-d84f38-absent"
    assert slugify([], "a grey car parked by the white fence") == "car-stopped"
    assert slugify([], "a grey sedan parked by the white fence") == "sedan-stopped"
    assert slugify(["vehicle"], "a vehicle stopped at the curb") == "vehicle-stopped"
    assert slugify(["dog"], "a dog I do not have a name for crossed the walkway") == "dog-unseen"
    assert slugify([], "nothing much happened out there") == "scene-noted"
    assert len(slugify(["a" * 60], "brand new sighting")) <= 40


def test_nearest_within_tolerance_only():
    frames = [(1000, "a"), (5000, "b"), (9000, "c")]
    assert nearest(frames, 5200, 3000) == (5000, "b")
    assert nearest(frames, 6000, 3000) == (5000, "b")   # closer side wins
    assert nearest(frames, 2500, 3000) == (1000, "a")   # and the other way
    assert nearest(frames, 5200, 100) is None           # outside tolerance
    assert nearest([], 5000, 3000) is None


def test_capture_keeps_the_freshest_mature_frame_and_is_idempotent(tmp_path):
    ring = _ring(tmp_path, ages_sec=[1000, 2000, 7000])  # the 1 s one may be half-written
    album = _album(tmp_path)
    row = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-sig-1",
        event_type="attention_worthy", narrative="a grey car parked by the fence",
        entities=[], ring_dir=ring, now=NOW)
    assert row is not None
    assert row["frame_at"] == "2026-12-31T14:59:58Z"    # the 2 s frame, not the 1 s one
    assert row["delta_ms"] == 2000
    assert row["sha256"] and row["event_id"] == "attention-sig-1"
    kept = os.listdir(os.path.join(album, "frames"))
    assert kept == ["car-stopped-20261231T145958Z.jpg"]
    with open(os.path.join(album, "frames", kept[0]), "rb") as fh:
        assert fh.read() == b"jpeg-bytes-2000"          # bytes of the 2 s frame, exactly

    assert capture_event_frame(                          # same event_id -> no second row
        album_dir=album, stream_id="walkway", event_id="attention-sig-1",
        event_type="attention_worthy", narrative="same", entities=["vehicle"],
        ring_dir=ring, now=NOW) is None
    assert len(_rows(album)) == 1
    assert len(os.listdir(os.path.join(album, "frames"))) == 1


def test_capture_declines_person_only(tmp_path):
    ring = _ring(tmp_path, ages_sec=[2000])
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-sig-2",
        event_type="attention_worthy", narrative="a person walked past",
        entities=["person"], ring_dir=ring, now=NOW) is None
    assert not os.path.exists(os.path.join(album, "album.jsonl"))


def test_capture_reports_frame_gone(tmp_path):
    ring = _ring(tmp_path, ages_sec=[400000, 401000])   # far older than any tolerance
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-sig-3",
        event_type="attention_worthy", narrative="a truck passed",
        entities=["vehicle"], ring_dir=ring, now=NOW) is None
    assert not os.path.exists(os.path.join(album, "album.jsonl"))


def test_capture_joins_only_its_own_stream_naming(tmp_path):
    # cam0 frames are named "frame_*", not "cam0_cam0_*": no false joins.
    ring = _ring(tmp_path, ages_sec=[2000], prefix="frame")
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="cam0", event_id="attention-sig-4",
        event_type="attention_worthy", narrative="a desk chair moved",
        entities=["chair"], ring_dir=ring, now=NOW) is None
    assert frame_prefix("walkway") == "walkway_walkway"


def test_capture_respects_the_growth_cap(tmp_path):
    ring = _ring(tmp_path, ages_sec=[2000])
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="e1",
        event_type="attention_worthy", narrative="a van turned in",
        entities=["vehicle"], ring_dir=ring, max_frames=1, now=NOW) is not None
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="e2",
        event_type="attention_worthy", narrative="a van left",
        entities=["vehicle"], ring_dir=ring, max_frames=1, now=NOW) is None
    assert len(_rows(album)) == 1
