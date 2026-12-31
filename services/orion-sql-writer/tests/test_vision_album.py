"""app/vision_album.py: the fire-time album hook (walkway-album proj_4269e590371d).

Pure filesystem: a fake ring of named JPEGs, a tmp album dir. No DB and no wall
clock — ``now`` (the fire moment) and ``event_at`` (the sighting's own time) are
both parameters, which is what makes the join testable: the fake ring is built
around a DIFFERENT moment than the fire, so a hook that joined on fire time
fails here. Frames carry real JPEG SOI/EOI markers because the keep is gated on
them; the fake ring sits at the offsets a walkway ring really has (~2 frames/s).
"""

from __future__ import annotations

import inspect
import json
import os
import re
from datetime import datetime, timedelta, timezone

import pytest

from app.vision_album import (
    capture_event_frame,
    frame_prefix,
    id_tail,
    is_person_subject,
    nearest,
    prune_album,
    slugify,
    whole_jpeg,
)

NOW = datetime(2026, 12, 31, 15, 0, 0, tzinfo=timezone.utc)
SOI, EOI = b"\xff\xd8", b"\xff\xd9"


def _jpg(marker: str) -> bytes:
    """A structurally whole JPEG-ish payload: SOI marker, body, EOI marker."""
    return SOI + (marker.encode() + b"x" * 200)[:200] + EOI


def _ring(tmp_path, offsets_ms, prefix="walkway_walkway", torn=()):
    """Fake ring: one frame per offset (ms before NOW), named the way
    orion-vision-host writes them. ``torn`` markers get a truncated body (SOI,
    200 bytes, no EOI) — what a half-finished ``cv2.imwrite`` leaves behind."""
    ring = tmp_path / "ring"
    ring.mkdir()
    for off in offsets_ms:
        ms = int((NOW - timedelta(milliseconds=off)).timestamp() * 1000)
        tag = f"m{off}"
        body = _jpg(tag) if tag not in torn else SOI + b"half-written" * 30
        (ring / f"{prefix}_{ms}_abcd.jpg").write_bytes(body)
    return str(ring)


def _frame_name(off_ms, prefix="walkway_walkway"):
    ms = int((NOW - timedelta(milliseconds=off_ms)).timestamp() * 1000)
    return f"{prefix}_{ms}_abcd.jpg"


def _album(tmp_path):
    d = tmp_path / "album"
    d.mkdir()
    return str(d)


def _rows(album_dir, name="album.jsonl"):
    p = os.path.join(album_dir, name)
    if not os.path.exists(p):
        return []
    with open(p, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _files(album_dir):
    d = os.path.join(album_dir, "frames")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def test_slugify_names_the_thing_and_the_id_tail():
    # The shape the shipping call site can produce: entities=[ind.kind], plus
    # the opaque individual-id tail (my 2026-12-30 standalone derived both from
    # an entities list that carried the id, which the hook never passes).
    assert slugify(["vehicle"], "a vehicle stopped at the curb", "ind_7f2ad84f38") == "vehicle-stopped-d84f38"
    assert slugify(["vehicle"], "vehicle d84f38 did not come by 16:16", "ind_9d84f38") == "vehicle-absent-d84f38"
    assert id_tail("ind_7f2ad84f38") == "d84f38"
    assert slugify([], "a grey car parked by the white fence") == "car-stopped"
    assert slugify([], "a grey sedan parked by the white fence") == "sedan-stopped"
    assert slugify(["dog"], "a dog I do not have a name for crossed the walkway") == "dog-unseen"
    assert slugify([], "nothing much happened out there") == "scene-noted"
    assert len(slugify(["a" * 60], "a brand new sighting", "ind_7f2ad84f38")) <= 40


def test_a_name_cannot_enter_the_filename_or_the_index(tmp_path):
    """Privacy follows structure, not a scrub pass: neither the slug builder nor
    the hook accepts a label, and the only id-derived part of a name is a tail."""
    for fn in (slugify, capture_event_frame):
        assert "label" not in inspect.signature(fn).parameters
    ring = _ring(tmp_path, offsets_ms=[2000])
    album = _album(tmp_path)
    row = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-labeled",
        event_type="attention_worthy", narrative="a vehicle stopped at the curb",
        entities=["vehicle"], individual_id="ind_7f2ad84f38", ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW)
    assert row is not None
    kept = _files(album)
    assert kept == ["vehicle-stopped-d84f38-20261231T145958Z.jpg"]
    assert row["frame"] == os.path.join("frames", kept[0])
    assert row["album_schema"] == 2
    assert row["individual_id"] == "ind_7f2ad84f38"
    assert row["subject_kinds"] == ["vehicle"]
    assert "label" not in row
    # idempotent by event_id, whatever the second call's narrative says
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-labeled",
        event_type="attention_worthy", narrative="same thing again",
        entities=["vehicle"], ring_dir=ring, event_at=NOW, now=NOW) is None
    assert len(_rows(album)) == 1 and len(_files(album)) == 1


def test_join_uses_the_events_own_time_not_the_fire_moment(tmp_path):
    """The defect my 2026-12-31 review raised: the individuals loop scores a
    sighting seconds after the frame was captured, so a fire-time join either
    loses the true frame or keeps a frame of an empty street under this
    event's narrative."""
    ring = _ring(tmp_path, offsets_ms=[2000, 3000, 7000])
    album = _album(tmp_path)
    fire = NOW + timedelta(milliseconds=4200)        # the loop ran 4.2 s late
    event_at = NOW - timedelta(milliseconds=6800)    # the sighting's own end

    row = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-sig-1",
        event_type="attention_worthy", narrative="a van stopped at the curb",
        entities=["vehicle"], individual_id="ind_7f2ad84f38", ring_dir=ring,
        event_at=event_at, now=fire)
    assert row is not None
    assert row["source"].endswith(_frame_name(7000))            # its OWN frame
    assert row["frame_at"] == "2026-12-31T14:59:53Z"
    assert row["delta_ms"] == 200
    assert row["event_at"] == "2026-12-31T14:59:53Z"            # kept as given
    assert row["fire_at"] == "2026-12-31T15:00:04Z"             # and kept apart
    assert _files(album) == ["vehicle-stopped-d84f38-20261231T145953Z.jpg"]

    # The same call joining on fire time (event_at=None — the pre-fix shape):
    # no mature frame is within tolerance of 15:00:04Z, so it declines rather
    # than filing a later frame under this narrative.
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-sig-2",
        event_type="attention_worthy", narrative="a van stopped at the curb",
        entities=["vehicle"], ring_dir=ring, now=fire) is None
    assert len(_rows(album)) == 1


def test_the_call_site_hands_the_hook_the_sightings_own_clock():
    from app import vision_individuals

    src = inspect.getsource(vision_individuals)
    block = src[src.index("capture_event_frame("):][:1200]
    assert "event_at=s.ended_at" in block, "the join must be on the sighting, not now()"
    assert "individual_id=ind.individual_id" in block
    assert not re.search(r"\blabel\s*=", block), "Juniper's typed name must not reach the album"


@pytest.mark.parametrize("kind", ["person", "man", "woman", "child", "kid", "stroller", "bicycle"])
def test_declines_every_person_kind_this_service_names(tmp_path, kind):
    """PEOPLE_KINDS covers ``kid`` (the album's own first guard missed it);
    vision_handoff.subject_kind covers stroller and bicycle."""
    assert is_person_subject(kind) is True
    ring = _ring(tmp_path, offsets_ms=[2000])
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id=f"attention-{kind}",
        event_type="attention_worthy", narrative=f"a {kind} walked past",
        entities=[kind], individual_id="ind_7f2ad84f38", ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW) is None
    assert _rows(album) == [] and _files(album) == []


def test_declines_a_mixed_person_and_thing(tmp_path):
    assert is_person_subject("vehicle") is False and is_person_subject("dog") is False
    ring = _ring(tmp_path, offsets_ms=[2000])
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-mixed",
        event_type="attention_worthy", narrative="a child pushed a stroller, a van behind",
        entities=["vehicle", "child"], ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW) is None
    assert _rows(album) == []


def test_torn_frame_is_not_kept_and_leaves_nothing_behind(tmp_path):
    ring = _ring(tmp_path, offsets_ms=[2000], torn=("m2000",))
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-torn",
        event_type="attention_worthy", narrative="a truck passed",
        entities=["vehicle"], ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW) is None
    assert _files(album) == [] and _rows(album) == []
    leftovers = [n for n in os.listdir(os.path.join(album, "frames")) if n.endswith(".tmp")]
    assert leftovers == []


def test_whole_jpeg_gate():
    path = "/tmp/album_test_frame.jpg"
    with open(path, "wb") as fh:
        fh.write(_jpg("whole"))
    assert whole_jpeg(path)
    with open(path, "wb") as fh:                      # 202 bytes, but no EOI
        fh.write(SOI + b"x" * 200)
    assert not whole_jpeg(path)
    with open(path, "wb") as fh:                      # right markers, too small to be real
        fh.write(SOI + b"x" * 10 + EOI)
    assert not whole_jpeg(path)
    assert not whole_jpeg("/tmp/album_test_missing.jpg")
    os.remove(path)


def test_album_rolls_past_the_cap_instead_of_freezing(tmp_path):
    """Juniper 2026-12-31: an album that freezes instead of rolls is wrong. The
    oldest FRAME times go first, which is also chronological fire order."""
    ring = _ring(tmp_path, offsets_ms=[2000, 6000])
    album = _album(tmp_path)
    first = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="e1",
        event_type="attention_worthy", narrative="a van turned in",
        entities=["vehicle"], individual_id="ind_old", ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=6000), now=NOW,
        max_frames=1, retention_days=0)
    assert first is not None and len(_files(album)) == 1
    second = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="e2",
        event_type="attention_worthy", narrative="a van left",
        entities=["vehicle"], individual_id="ind_new", ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW,
        max_frames=1, retention_days=0)
    assert second is not None, "a full album must roll, not freeze"
    assert _files(album) == [os.path.basename(second["frame"])]
    assert len(_rows(album)) == 2                       # the index stays honest
    drops = _rows(album, "album_prune.jsonl")
    assert [d["reason"] for d in drops] == ["cap"]
    assert drops[0]["frame"] == os.path.basename(first["frame"])


def test_retention_drops_old_keeps_and_leaves_foreign_files_alone(tmp_path):
    album = _album(tmp_path)
    frames = os.path.join(album, "frames")
    os.makedirs(frames)
    for name in ("van-stopped-20261228T150000Z.jpg",      # three days old
                 "van-stopped-20261231T145958Z.jpg",      # this minute
                 "hand-copied.jpg"):                      # not an album keep
        with open(os.path.join(frames, name), "wb") as fh:
            fh.write(_jpg(name))
    drops = prune_album(frames, NOW, max_frames=0, retention_days=1)
    assert drops == [("van-stopped-20261228T150000Z.jpg", "retention")]
    assert _files(album) == ["hand-copied.jpg", "van-stopped-20261231T145958Z.jpg"]
    assert _rows(album, "album_prune.jsonl")[0]["reason"] == "retention"
    assert prune_album(frames, NOW, max_frames=2, retention_days=1) == []


def test_capture_reports_frame_gone(tmp_path):
    ring = _ring(tmp_path, offsets_ms=[400_000, 401_000])   # older than any tolerance
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-gone",
        event_type="attention_worthy", narrative="a truck passed",
        entities=["vehicle"], ring_dir=ring, event_at=NOW, now=NOW) is None
    assert not os.path.exists(os.path.join(album, "album.jsonl"))


def test_capture_joins_only_its_own_stream_naming(tmp_path):
    # cam0's frames are named "frame_*", not "cam0_cam0_*": no false joins.
    ring = _ring(tmp_path, offsets_ms=[2000], prefix="frame")
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id="cam0", event_id="attention-cam0",
        event_type="attention_worthy", narrative="a desk chair moved",
        entities=["chair"], ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW) is None
    assert frame_prefix("walkway") == "walkway_walkway"


def test_the_roll_knobs_reach_the_config_from_the_env(monkeypatch):
    """The .env_example lines have to land in IndividualsConfig, or the roll is
    only theoretical: dark by default, 14-day retention like the sibling."""
    from app.settings import Settings
    from app.vision_individuals_loop import individuals_config

    cfg = individuals_config(Settings())
    assert cfg.album_enabled is False, "dark until Juniper mounts the album dir"
    assert cfg.album_streams == ("walkway",)
    assert cfg.album_retention_days == 14.0
    assert cfg.album_max_frames == 500
    monkeypatch.setenv("VISION_ALBUM_RETENTION_DAYS", "3")
    monkeypatch.setenv("VISION_ALBUM_MAX_FRAMES", "0")
    moved = individuals_config(Settings())
    assert (moved.album_retention_days, moved.album_max_frames) == (3.0, 0)


def test_nearest_within_tolerance_only():
    frames = [(1000, "a"), (5000, "b"), (9000, "c")]
    assert nearest(frames, 5200, 3000) == (5000, "b")
    assert nearest(frames, 6000, 3000) == (5000, "b")   # the closer side wins
    assert nearest(frames, 2500, 3000) == (1000, "a")   # and the other way round
    assert nearest(frames, 5200, 100) is None           # outside tolerance
    assert nearest([], 5000, 3000) is None
