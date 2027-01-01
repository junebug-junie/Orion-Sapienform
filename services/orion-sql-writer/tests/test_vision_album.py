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
import logging
import os
import re
from datetime import datetime, timedelta, timezone

import pytest

from app.vision_album import (
    OUTDOOR_STREAMS,
    _qualifier_from_components,
    capture_event_frame,
    frame_prefix,
    id_tail,
    is_person_subject,
    nearest,
    prune_album,
    slugify,
    whole_jpeg,
)
from app.vision_attention_score import attention_narrative, hour_history, score_sighting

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


def test_slugify_uses_real_attention_scoring_and_narrative():
    """Feed real score_sighting() + attention_narrative() output into slugify():
    unlabeled walkway sightings must differentiate dwell / offhour / first / rare
    instead of collapsing to vehicle-unseen."""
    local_time = datetime(2026, 12, 31, 10, 19, tzinfo=timezone.utc)
    hist = hour_history([(9, f"2026-12-{d:02d}") for d in range(1, 8)], "individual")

    dwell_res = score_sighting(
        labeled=False, local_hour=9, dwell_sec=220.0, dwell_rare_sec=120.0,
        prior_sightings=12, individual_history=hist, kind_history=None)
    dwell_narr = attention_narrative(
        kind="vehicle", zone="walkway", stream_id="walkway",
        local_time=local_time, dwell_sec=220.0, result=dwell_res)
    assert slugify(["vehicle"], dwell_narr, "ind_7f2ad84f38", components=dwell_res.components) == "vehicle-dwell-d84f38"
    assert slugify(["vehicle"], dwell_narr, "ind_7f2ad84f38") == "vehicle-dwell-d84f38"

    offhour_res = score_sighting(
        labeled=False, local_hour=22, dwell_sec=20.0, dwell_rare_sec=120.0,
        prior_sightings=12, individual_history=hist, kind_history=None)
    offhour_narr = attention_narrative(
        kind="vehicle", zone="walkway", stream_id="walkway",
        local_time=local_time, dwell_sec=20.0, result=offhour_res)
    assert slugify(["vehicle"], offhour_narr, "ind_7f2ad84f38", components=offhour_res.components) == "vehicle-offhour-d84f38"
    assert slugify(["vehicle"], offhour_narr, "ind_7f2ad84f38") == "vehicle-offhour-d84f38"

    first_res = score_sighting(
        labeled=False, local_hour=9, dwell_sec=20.0, dwell_rare_sec=120.0,
        prior_sightings=0, individual_history=hist, kind_history=None)
    first_narr = attention_narrative(
        kind="dog", zone="walkway", stream_id="walkway",
        local_time=local_time, dwell_sec=20.0, result=first_res)
    assert slugify(["dog"], first_narr, "ind_aa11bb", components=first_res.components) == "dog-first-aa11bb"

    rare_res = score_sighting(
        labeled=False, local_hour=9, dwell_sec=20.0, dwell_rare_sec=120.0,
        prior_sightings=2, individual_history=hist, kind_history=None)
    rare_narr = attention_narrative(
        kind="vehicle", zone="walkway", stream_id="walkway",
        local_time=local_time, dwell_sec=20.0, result=rare_res)
    assert slugify(["vehicle"], rare_narr, "ind_aa11bb", components=rare_res.components) == "vehicle-rare-aa11bb"

    unseen_res = score_sighting(
        labeled=False, local_hour=9, dwell_sec=20.0, dwell_rare_sec=120.0,
        prior_sightings=12, individual_history=hist, kind_history=None)
    unseen_narr = attention_narrative(
        kind="vehicle", zone="walkway", stream_id="walkway",
        local_time=local_time, dwell_sec=20.0, result=unseen_res)
    assert slugify(["vehicle"], unseen_narr, "ind_aa11bb", components=unseen_res.components) == "vehicle-unseen-aa11bb"

    assert id_tail("ind_7f2ad84f38") == "d84f38"
    assert slugify([], "nothing much happened out there") == "scene-noted"
    assert len(slugify(["a" * 60], dwell_narr, "ind_7f2ad84f38", components=dwell_res.components)) <= 40


def test_a_name_cannot_enter_the_filename_or_the_index(tmp_path):
    """Privacy follows structure, not a scrub pass: neither the slug builder nor
    the hook accepts a label, and the only id-derived part of a name is a tail."""
    for fn in (slugify, capture_event_frame):
        assert "label" not in inspect.signature(fn).parameters
    ring = _ring(tmp_path, offsets_ms=[2000])
    album = _album(tmp_path)
    res = score_sighting(
        labeled=False, local_hour=10, dwell_sec=220.0, dwell_rare_sec=120.0,
        prior_sightings=12, individual_history=None, kind_history=None)
    narr = attention_narrative(
        kind="vehicle", zone="walkway", stream_id="walkway",
        local_time=NOW, dwell_sec=220.0, result=res)
    row = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-labeled",
        event_type="attention_worthy", narrative=narr,
        entities=["vehicle"], individual_id="ind_7f2ad84f38",
        components=res.components, ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW)
    assert row is not None
    kept = _files(album)
    assert kept == ["vehicle-dwell-d84f38-20261231T145958Z.jpg"]
    assert row["frame"] == os.path.join("frames", kept[0])
    assert row["album_schema"] == 2
    assert row["individual_id"] == "ind_7f2ad84f38"
    assert row["subject_kinds"] == ["vehicle"]
    assert row["attention_components"]["long_dwell"] == res.components["long_dwell"]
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

    src = inspect.getsource(vision_individuals._score_and_maybe_event)
    block = src[src.index("pending_keeps.append("):]
    assert '"event_at": s.ended_at' in block, "the join must be on the sighting, not now()"
    assert '"individual_id": ind.individual_id' in block
    assert '"components": result.components' in block, "the slug must use the score components, not the narrative"
    assert not re.search(r"\blabel\s*=", block), "Juniper's typed name must not reach the album"
    # Every VISION_ALBUM_* knob has to reach the hook from the call site, not
    # just sit in the config (CallSyne's review 5/3, 2027-01-01).
    for knob, cfg_attr in (("tolerance_ms", "album_tolerance_ms"), ("max_frames", "album_max_frames"),
                           ("retention_days", "album_retention_days"), ("min_age_sec", "album_min_age_sec")):
        assert f'"{knob}": cfg.{cfg_attr}' in block, f"{cfg_attr} never reaches capture_event_frame"


def test_the_copy_runs_after_the_commit_never_inside_the_transaction():
    """Review 3/3 (2026-12-31): the event insert is the last statement of the
    batch's ``with engine.begin()`` block, so copying inside it means a later
    statement raising leaves frames and album.jsonl rows on disk whose
    ``vision_events`` row was rolled back — keeps I cannot tell are orphans.
    So the copy must not exist inside the scoring function at all, and must run
    after ``_one_stream``'s transaction closes. Queued, then committed, then
    copied."""
    from app import vision_individuals

    assert "capture_event_frame" not in inspect.getsource(vision_individuals._score_and_maybe_event), \
        "the scoring function must queue the keep, never copy it"
    one = inspect.getsource(vision_individuals._one_stream)
    assert "pending_keeps" in one[:one.index("with engine.begin()")], "the queue precedes the transaction"
    assert one.index("with engine.begin()") < one.index("_run_album_keeps("), \
        "the copy must run after the transaction block ends"
    # The queue is a required argument: no caller can fall back to an inline copy.
    sig = inspect.signature(vision_individuals._score_and_maybe_event)
    assert sig.parameters["pending_keeps"].default is inspect.Parameter.empty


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


def test_a_frame_younger_than_min_age_is_not_kept(tmp_path):
    """VISION_ALBUM_MIN_AGE_SEC is the half-written-frame guard. A whole JPEG
    that is still younger than the window must be declined, even when it is
    the nearest frame to the event. The integrity gate is a second check; this
    one has to fire first, or a torn write that still happens to carry EOI
    could be copied. An older frame of the same event is kept."""
    album = _album(tmp_path)
    young_root = tmp_path / "young"
    young_root.mkdir()
    young = _ring(young_root, offsets_ms=[1000])
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-young",
        event_type="attention_worthy", narrative="a van stayed where a stay is rare",
        entities=["vehicle"], ring_dir=young,
        event_at=NOW - timedelta(milliseconds=1000), now=NOW,
        min_age_sec=2.0, tolerance_ms=3000) is None
    assert _rows(album) == [] and _files(album) == []

    older_root = tmp_path / "older"
    older_root.mkdir()
    older = _ring(older_root, offsets_ms=[3000])
    kept = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-older",
        event_type="attention_worthy", narrative="a van stayed where a stay is rare",
        entities=["vehicle"], individual_id="ind_7f2ad84f38", ring_dir=older,
        event_at=NOW - timedelta(milliseconds=3000), now=NOW,
        min_age_sec=2.0, tolerance_ms=3000)
    assert kept is not None
    assert _files(album) == ["vehicle-dwell-d84f38-20261231T145957Z.jpg"]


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


def test_whole_jpeg_gate(tmp_path):
    path = str(tmp_path / "album_test_frame.jpg")
    with open(path, "wb") as fh:
        fh.write(_jpg("whole"))
    assert whole_jpeg(path)
    with open(path, "wb") as fh:                      # 202 bytes, but no EOI
        fh.write(SOI + b"x" * 200)
    assert not whole_jpeg(path)
    with open(path, "wb") as fh:                      # right markers, too small to be real
        fh.write(SOI + b"x" * 10 + EOI)
    assert not whole_jpeg(path)
    assert not whole_jpeg(str(tmp_path / "album_test_missing.jpg"))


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


@pytest.mark.parametrize("indoor", ["cam0", "carbon", "office", ""])
def test_declines_indoor_streams_even_when_ring_has_matching_prefix(tmp_path, indoor):
    """Live ring inspection confirmed cam0_cam0_* frames exist alongside frame_*;
    filename shape does NOT protect indoor streams. OUTDOOR_STREAMS enforces the
    privacy boundary in code regardless of VISION_ALBUM_STREAMS."""
    assert indoor not in OUTDOOR_STREAMS
    ring = _ring(tmp_path, offsets_ms=[2000], prefix=f"{indoor}_{indoor}" if indoor else "frame")
    album = _album(tmp_path)
    assert capture_event_frame(
        album_dir=album, stream_id=indoor, event_id=f"attention-{indoor or 'blank'}",
        event_type="attention_worthy", narrative="a desk chair moved",
        entities=["chair"], ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW) is None
    assert _rows(album) == [] and _files(album) == []
    assert frame_prefix("walkway") == "walkway_walkway"


def test_dedupe_works_alongside_pre_hook_v1_seeded_rows(tmp_path):
    """Pre-hook seeded rows from capture.py omit album_schema, frame, and stream_id;
    seen_event_ids must still dedupe them and allow new album_schema=2 rows."""
    ring = _ring(tmp_path, offsets_ms=[2000])
    album = _album(tmp_path)
    seeded = {
        "event_id": "rhythm-seeded-1",
        "source": "/mnt/telemetry/vision/frames/walkway_walkway_1798673751889_4bf1ac82.jpg",
        "event_type": "expected_absent",
        "entities": ["vehicle #d84f38"],
    }
    with open(os.path.join(album, "album.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(seeded) + "\n")
    assert capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="rhythm-seeded-1",
        event_type="attention_worthy", narrative="already seeded",
        entities=["vehicle"], ring_dir=ring,
        event_at=NOW - timedelta(milliseconds=2000), now=NOW) is None
    kept = capture_event_frame(
        album_dir=album, stream_id="walkway", event_id="attention-new-1",
        event_type="attention_worthy", narrative="fresh sighting",
        entities=["vehicle"], individual_id="ind_99aa11",
        components={"unknown": 1.0, "long_dwell": 0.8, "unusual_time": None, "few_prior_sightings": 0.0},
        ring_dir=ring, event_at=NOW - timedelta(milliseconds=2000), now=NOW)
    assert kept is not None and kept["album_schema"] == 2
    assert len(_rows(album)) == 2


def test_score_and_maybe_event_exercises_the_album_hook_end_to_end(tmp_path, monkeypatch):
    """Actually execute vision_individuals._score_and_maybe_event with album_enabled=True
    (not just inspect.getsource): verifies s.ended_at join, real attention_narrative +
    components, and that ind.label never reaches the filename or album.jsonl."""
    from zoneinfo import ZoneInfo
    from app import vision_album, vision_individuals

    ring = _ring(tmp_path, offsets_ms=[7000])
    album = _album(tmp_path)
    monkeypatch.setattr(vision_album, "RING_DIR", ring)

    class _FakeRes:
        def __init__(self, rowcount=1, rows=()):
            self.rowcount = rowcount
            self._rows = list(rows)

        def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        def execute(self, stmt, params=None):
            sql = str(stmt)
            if "SELECT" in sql:
                return _FakeRes(rowcount=0, rows=[])
            return _FakeRes(rowcount=1)

    sighting = vision_individuals.Sighting(
        sighting_id="sig_e2e_1",
        individual_id="ind_7f2ad84f38",
        stream_id="walkway",
        started_at=NOW - timedelta(seconds=247),
        ended_at=NOW - timedelta(milliseconds=6800),
        observation_count=10,
        zone_counts={"walkway": 10},
        stationary=False,
    )
    ind = vision_individuals.Individual(
        individual_id="ind_7f2ad84f38",
        stream_id="walkway",
        kind="vehicle",
        centroid=[0.0],
        centroid_n=1,
        sighting_count=1,
        first_seen_at=sighting.started_at,
        last_seen_at=sighting.ended_at,
        label="typed-label-xyz",
    )
    cfg = vision_individuals.IndividualsConfig(
        attention_threshold=0.2,
        album_enabled=True,
        album_dir=album,
        album_streams=("walkway",),
        album_tolerance_ms=3000,
        album_max_frames=10,
        album_retention_days=14.0,
    )
    # Pin datetime.now inside vision_album to NOW so min_age_sec sees the 7s-old frame as mature.
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW if tz is not None else NOW.replace(tzinfo=None)

    monkeypatch.setattr(vision_album, "datetime", _FixedDatetime)

    pending: list = []
    fired = vision_individuals._score_and_maybe_event(
        _FakeConn(), sighting, ind, {"walkway": 120.0}, ZoneInfo("UTC"), cfg, pending)
    assert fired is True
    # The keep is queued, not copied: inside the open transaction nothing may
    # reach the album, because the event row can still be rolled back.
    assert [k["event_id"] for k in pending] == ["attention-sig_e2e_1"]
    assert pending[0]["event_at"] == sighting.ended_at
    assert _rows(album) == [] and _files(album) == [], "the copy waits for the commit"
    assert vision_individuals._run_album_keeps(pending) == 1
    rows = _rows(album)
    assert len(rows) == 1
    assert rows[0]["event_id"] == "attention-sig_e2e_1"
    assert rows[0]["album_schema"] == 2
    assert rows[0]["delta_ms"] == 200
    assert rows[0]["frame"] == "frames/vehicle-dwell-d84f38-20261231T145953Z.jpg"
    assert "typed-label-xyz" not in json.dumps(rows[0])
    assert _files(album) == ["vehicle-dwell-d84f38-20261231T145953Z.jpg"]


def test_score_and_maybe_event_keeps_nothing_when_the_album_is_dark(tmp_path, monkeypatch):
    """album_enabled=False must skip the hook even when a matching ring frame exists."""
    from zoneinfo import ZoneInfo
    from app import vision_album, vision_individuals

    ring = _ring(tmp_path, offsets_ms=[7000])
    album = _album(tmp_path)
    monkeypatch.setattr(vision_album, "RING_DIR", ring)

    class _FakeRes:
        def __init__(self, rowcount=1, rows=()):
            self.rowcount = rowcount
            self._rows = list(rows)

        def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        def execute(self, stmt, params=None):
            sql = str(stmt)
            if "SELECT" in sql:
                return _FakeRes(rowcount=0, rows=[])
            return _FakeRes(rowcount=1)

    sighting = vision_individuals.Sighting(
        sighting_id="sig_dark_1",
        individual_id="ind_7f2ad84f38",
        stream_id="walkway",
        started_at=NOW - timedelta(seconds=247),
        ended_at=NOW - timedelta(milliseconds=6800),
        observation_count=10,
        zone_counts={"walkway": 10},
        stationary=False,
    )
    ind = vision_individuals.Individual(
        individual_id="ind_7f2ad84f38",
        stream_id="walkway",
        kind="vehicle",
        centroid=[0.0],
        centroid_n=1,
        sighting_count=1,
        first_seen_at=sighting.started_at,
        last_seen_at=sighting.ended_at,
        label=None,
    )
    cfg = vision_individuals.IndividualsConfig(
        attention_threshold=0.2,
        album_enabled=False,
        album_dir=album,
        album_streams=("walkway",),
    )

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW if tz is not None else NOW.replace(tzinfo=None)

    monkeypatch.setattr(vision_album, "datetime", _FixedDatetime)

    pending: list = []
    fired = vision_individuals._score_and_maybe_event(
        _FakeConn(), sighting, ind, {"walkway": 120.0}, ZoneInfo("UTC"), cfg, pending)
    assert fired is True
    # After the queue change, scoring never writes files even when the album
    # is on. The dark gate is that nothing is queued, so the post-commit flush
    # has nothing to copy.
    assert pending == []
    assert vision_individuals._run_album_keeps(pending) == 0
    assert _rows(album) == [] and _files(album) == []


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
    assert cfg.album_min_age_sec == 2.0, "the half-written-frame guard is the documented default"
    # Every knob in .env_example must actually reach the config, or the env line
    # is decoration (CallSyne's review 5/3, 2027-01-01: min_age_sec had no path).
    for name, env, want in (("album_retention_days", "VISION_ALBUM_RETENTION_DAYS", 3.0),
                            ("album_max_frames", "VISION_ALBUM_MAX_FRAMES", 0),
                            ("album_min_age_sec", "VISION_ALBUM_MIN_AGE_SEC", 0.5),
                            ("album_tolerance_ms", "VISION_ALBUM_TOLERANCE_MS", 1500)):
        monkeypatch.setenv(env, str(want))
        got = getattr(individuals_config(Settings()), name)
        assert got == want, f"{env} did not reach {name} (got {got!r})"


def test_an_album_directory_the_writer_invented_is_declined_loudly(tmp_path, caplog):
    """Review 3/3 (2026-12-31): the likeliest deploy mistake is
    ``VISION_ALBUM_ENABLED=true`` landing BEFORE the ``VISION_ALBUM_DIR`` mount.
    ``save_frame_atomic`` would makedirs the path inside the container's own
    writable layer, log ``album_kept``, and every keep would be bytes no one
    outside can read — gone at the next rebuild, and reported as a success. The
    live writer has no album mount (read 2026-12-31), so the dark-path tests
    cannot see this: they hand the hook a tmp_path that exists. It must decline,
    name the cause, and create nothing."""
    import logging

    from app import vision_album

    ring = _ring(tmp_path, offsets_ms=[2000])
    unmounted = str(tmp_path / "album")            # never created: no mount
    assert not os.path.isdir(unmounted)
    with caplog.at_level(logging.WARNING, logger="sql-writer.vision_album"):
        row = capture_event_frame(
            album_dir=unmounted, stream_id="walkway", event_id="attention-nomount",
            event_type="attention_worthy", narrative="a vehicle stayed 4.0 minutes where 2.0 minutes is rare",
            entities=["vehicle"], individual_id="ind_7f2ad84f38", ring_dir=ring,
            event_at=NOW - timedelta(milliseconds=2000), now=NOW)
    assert row is None
    assert not os.path.exists(unmounted), "the hook must not create the album directory itself"
    assert os.listdir(tmp_path) == ["ring"], "no index, no frames dir, nothing anywhere"
    assert "album_dir_absent" in caplog.text
    assert "album_kept" not in caplog.text
    assert vision_album.FRAMES_SUBDIR not in os.listdir(tmp_path)


def test_only_dwell_and_offhour_can_be_named_at_the_live_threshold():
    """Review 3/3 (2026-12-31): the live album will read ``dwell`` for
    essentially every keep — 115 of 116 walkway ``attention_worthy`` rows in the 7 d to 2027-01-01
    carry "they stayed … where … is already rare", and since
    ``long_dwell_component`` is ``min(1, dwell / (2*dwell_rare_sec))`` the 0.5
    gate here is exactly ``dwell >= dwell_rare_sec``, the same condition that
    emits that phrase. This pins WHY from the scorer's own weights, so the other
    qualifiers are not mistaken for live categories: with ``long_dwell`` and
    ``unusual_time`` both under 0.5 the best possible score is
    unknown 0.25 + few_prior 0.15 + 0.4999*(0.30 + 0.30) = 0.69994, under the
    live threshold of 0.70, so the event never fires at all. What makes a keep
    findable is the individual-id tail and the frame stamp, not the qualifier."""
    from app.vision_attention_score import WEIGHTS

    live_threshold = 0.70                      # IndividualsConfig.attention_threshold
    near_miss = 0.4999                         # largest 4-dp component strictly under the 0.5 gate
    best_without_a_gate = sum(
        WEIGHTS[k] * (near_miss if k in ("unusual_time", "long_dwell") else 1.0) for k in WEIGHTS)
    assert best_without_a_gate < live_threshold

    hist = hour_history([(9, f"2026-12-{d:02d}") for d in range(1, 8)], "individual")
    fired: set = set()
    below: set = set()
    for hour, dwell_sec, prior in ((22, 400.0, 0), (22, 120.0, 0), (22, 20.0, 0),
                                   (22, 100.0, 0), (9, 20.0, 0), (9, 100.0, 2), (9, 20.0, 12)):
        res = score_sighting(labeled=False, local_hour=hour, dwell_sec=dwell_sec,
                             dwell_rare_sec=120.0, prior_sightings=prior,
                             individual_history=hist, kind_history=None)
        qualifier = _qualifier_from_components(res.components)
        (fired if res.score >= live_threshold else below).add(qualifier)
    assert fired and fired <= {"dwell", "offhour"}, f"unexpected live qualifier: {fired}"
    assert "dwell" in fired and "offhour" in fired
    assert below - {"dwell", "offhour"}, "the other qualifiers must still exist below the threshold"
    assert (below - {"dwell", "offhour"}) <= {"first", "rare", "unseen", "noted"}


def test_the_name_and_the_sentence_use_the_same_dwell_boundary():
    """CallSyne's review 6/3 (2027-01-01) claimed the frame NAME says ``dwell``
    at ``dwell == rare`` while the NARRATIVE only says "stayed" at a STRICTLY
    greater dwell. It does not: the clause in
    ``vision_attention_score._reasons`` is ``dwell_sec >= dwell_rare_sec`` (the
    same ``>=`` as the 0.5 gate here, because ``long_dwell_component`` is
    ``dwell / (2*rare)``). Pinned here so the two cannot drift apart: at the
    boundary both name it dwell AND say it stayed; just under, neither does."""
    from app.vision_attention_score import attention_narrative

    hist = hour_history([(9, f"2026-12-{d:02d}") for d in range(1, 8)], "individual")
    for dwell_sec, wants_stay in ((120.0, True), (120.0001, True), (119.0, False)):
        res = score_sighting(labeled=False, local_hour=9, dwell_sec=dwell_sec,
                             dwell_rare_sec=120.0, prior_sightings=12,
                             individual_history=hist, kind_history=None)
        text = attention_narrative(kind="vehicle", zone="walkway", stream_id="walkway",
                                   local_time=NOW, dwell_sec=dwell_sec, result=res)
        says_stay = "is already rare" in text
        assert says_stay is wants_stay
        assert (_qualifier_from_components(res.components) == "dwell") is says_stay, \
            f"name and sentence disagree at dwell={dwell_sec}: {text}"


def test_a_keep_that_prunes_nothing_leaves_no_prune_file(tmp_path, monkeypatch):
    """CallSyne's review 9/3 (2027-01-01), finding 12, claimed ``prune_album``
    opens ``album_prune.jsonl`` for append on every call, so a plain keep
    leaves a 0-byte file. It does not: the ``open(..., "a")`` is inside
    ``if removed:`` (app/vision_album.py, the tail of ``prune_album``). Pinned
    here, because a reader who sees a prune file where nothing was pruned
    cannot tell a real drop from an artefact."""
    from app import vision_album
    from app.vision_album import PRUNE_INDEX

    ring = _ring(tmp_path, offsets_ms=[2000])
    album = _album(tmp_path)
    monkeypatch.setattr(vision_album, "RING_DIR", ring)
    assert capture_event_frame(album_dir=album, stream_id="walkway",
                               event_id="attention-noop", event_type="attention_worthy",
                               narrative="a vehicle stayed 4.0 minutes where 2.0 minutes is rare",
                               entities=["vehicle"], individual_id="ind_7f2ad84f38",
                               event_at=NOW - timedelta(milliseconds=2000),
                               max_frames=0, retention_days=14.0, now=NOW) is not None
    assert os.listdir(os.path.join(album, "frames"))
    assert PRUNE_INDEX not in os.listdir(album), "nothing was dropped, so nothing was logged"


def test_a_failing_keep_never_stops_the_others(tmp_path, monkeypatch):
    """The deferred runner is best-effort in the same way the inline hook was:
    one frame that cannot be kept (torn, vanished, unwritable) is a log line,
    not a lost cycle and not a lost second frame."""
    from app import vision_album, vision_individuals

    ring = _ring(tmp_path, offsets_ms=[2000, 3000])
    album = _album(tmp_path)
    monkeypatch.setattr(vision_album, "RING_DIR", ring)
    real = vision_album.capture_event_frame

    def flaky(**kwargs):
        if kwargs["event_id"] == "attention-bad":
            raise OSError("simulated disk fault")
        return real(**kwargs)

    monkeypatch.setattr(vision_album, "capture_event_frame", flaky)
    keep = [
        dict(album_dir=album, stream_id="walkway", event_id="attention-bad",
             event_type="attention_worthy", narrative="a vehicle stayed 4.0 minutes where 2.0 minutes is rare",
             entities=["vehicle"], individual_id="ind_7f2ad84f38",
             event_at=NOW - timedelta(milliseconds=2000), now=NOW),
        dict(album_dir=album, stream_id="walkway", event_id="attention-good",
             event_type="attention_worthy", narrative="a vehicle stayed 4.0 minutes where 2.0 minutes is rare",
             entities=["vehicle"], individual_id="ind_99aa887766", components={"long_dwell": 1.0},
             event_at=NOW - timedelta(milliseconds=3000), now=NOW),
    ]
    assert vision_individuals._run_album_keeps(keep) == 1
    assert [r["event_id"] for r in _rows(album)] == ["attention-good"]
    assert len(_files(album)) == 1


def test_nearest_within_tolerance_only():
    frames = [(1000, "a"), (5000, "b"), (9000, "c")]
    assert nearest(frames, 5200, 3000) == (5000, "b")
    assert nearest(frames, 6000, 3000) == (5000, "b")   # the closer side wins
    assert nearest(frames, 2500, 3000) == (1000, "a")   # and the other way round
    assert nearest(frames, 5200, 100) is None           # outside tolerance
    assert nearest([], 5000, 3000) is None
