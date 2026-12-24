"""Outdoor person crops kept at full size (2026-12-24): every one, beside its thumbnail, and gone with it."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app import crop_embeddings as ce
from app.crop_embeddings import ThumbRateLimiter, ThumbStore, Whereabouts, attach_crop_embeddings
from app.picture_files import delete_thumbs
from app.settings import Settings
from orion.vision.zones import Zone

ALL = [Zone(name="all", polygon=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), embed=True)]
ZONES = {"walkway": ALL, "cam0": ALL}


def _run(store, stream="walkway", label="person", limiter=None, full_fn=None, shade=0, streams=("walkway",), tier=None,
         left=600.0, where=None):
    obj = {"label": label, "score": 0.9, "box_xyxy": [left, 100.0, left + 100.0, 500.0]}
    stats = attach_crop_embeddings(
        [obj], Image.new("RGB", (1000, 1000), (shade, 90, 160)),
        request={"want_crop_embeddings": True, "stream_id": stream, "dispatch_tier": tier}, params={},
        embed_fn=lambda crops: np.ones((len(crops), 4), dtype=np.float32), zones_by_stream=ZONES, model_id="m",
        embed_profile="embed_image", min_score=0.35, thumb_fn=store.put, thumb_limiter=limiter,
        full_crop_fn=full_fn or store.put_full, full_crop_streams=streams,
        whereabouts=where)
    return obj, stats


def _full(root):
    return sorted((root / "full").glob("*.jpg")) if (root / "full").is_dir() else []


def test_the_crop_is_kept_at_its_own_size_under_the_thumbnails_name(tmp_path) -> None:
    obj, stats = _run(ThumbStore(tmp_path))
    kept, = _full(tmp_path)
    assert kept.name == obj["thumb_ref"].split(":", 1)[1] + ".jpg" and stats["full_crops"] == 1
    with Image.open(kept) as im:
        assert im.size == (100, 400)
    with Image.open(tmp_path / kept.name) as im:
        assert im.size == (40, 160)


def test_every_picture_of_a_passing_person_is_kept_but_not_of_a_parked_car(tmp_path) -> None:
    store, slot = ThumbStore(tmp_path), ThumbRateLimiter(1000.0)
    assert [bool(_run(store, limiter=slot, shade=s)[0]["thumb_ref"]) for s in (0, 100, 200)] == [True] * 3
    assert len(_full(tmp_path)) == 3
    assert [bool(_run(store, label="dog", limiter=slot, shade=s)[0]["thumb_ref"]) for s in (0, 100)] == [True, False]
    assert len(_full(tmp_path)) == 3


def test_the_first_look_at_somebody_is_kept_and_it_is_always_a_baseline_one(tmp_path) -> None:
    store = ThumbStore(tmp_path)
    assert _run(store, tier="baseline", where=Whereabouts())[0]["thumb_ref"] and len(_full(tmp_path)) == 1
    assert _run(store, tier="baseline", label="dog", shade=9)[0]["thumb_ref"] is None      # everything else as before
    assert _run(store, tier="baseline", stream="cam0", shade=9)[0]["thumb_ref"] is None


def test_a_figure_that_never_moves_does_not_fill_the_disk(tmp_path) -> None:
    now = [0.0]
    store, slot, where = ThumbStore(tmp_path), ThumbRateLimiter(10.0, clock=lambda: now[0]), Whereabouts(clock=lambda: now[0])
    small = 0
    for i in range(3600):                                       # two hours, a look every 2 seconds
        now[0] = i * 2.0
        small += bool(_run(store, limiter=slot, where=where, tier="triggered", shade=i % 250, left=600.0 + i % 3)[0]["thumb_ref"])
    assert small <= 722 and len(_full(tmp_path)) <= 32          # the 10 s slot, and full size for five minutes only
    now[0] += 2
    before = len(_full(tmp_path))
    _run(store, limiter=slot, where=where, tier="baseline", shade=251, left=300.0)          # somebody walks by it
    assert len(_full(tmp_path)) == before + 1


def test_a_person_walking_is_new_at_every_step_and_an_empty_spot_is_forgotten() -> None:
    now = [0.0]
    where = Whereabouts(clock=lambda: now[0])
    assert [where.still_for("walkway", [x, 0, x + 100, 400]) for x in (0, 30, 60, 90)] == [0.0] * 4
    now[0] = 5.0
    assert where.still_for("walkway", [92, 0, 192, 400]) == 5.0 and where.still_for("doorbell", [92, 0, 192, 400]) == 0.0
    now[0] += ce.SAME_SPOT_FORGET_SEC + 1
    assert where.still_for("walkway", [92, 0, 192, 400]) == 0.0


def test_a_camera_has_a_daily_share(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ce, "FULL_CROPS_PER_DAY", 2)
    now = [0.0]
    store, where = ThumbStore(tmp_path), Whereabouts(clock=lambda: now[0])
    for i in range(4):
        assert _run(store, where=where, shade=i * 50, left=200.0 * i)[0]["thumb_ref"]        # the small copy goes on
    assert len(_full(tmp_path)) == 2
    slot = ThumbRateLimiter(1000.0, clock=lambda: now[0])       # and through the slot: a wobbling box cannot flood the small ones
    got = [_run(store, where=where, limiter=slot, shade=90 + i, left=100.0 * i)[0]["thumb_ref"] for i in range(5)]
    assert [bool(r) for r in got] == [True, False, False, False, False]
    now[0] = 86400.0
    _run(store, where=where, shade=240, left=850.0)
    assert len(_full(tmp_path)) == 3


def test_each_full_size_picture_leaves_one_log_line_and_a_failed_one_none(tmp_path, monkeypatch) -> None:
    lines, where = [], Whereabouts()
    monkeypatch.setattr(ce.logger, "info", lines.append)

    def boom(_crop, _ref):
        raise OSError("disk full")

    for full_fn, left in ((None, 0.0), (boom, 200.0), (None, 400.0)):
        _run(ThumbStore(tmp_path), full_fn=full_fn, where=where, left=left, shade=int(left / 4))
    assert [ln.split(" of at most")[0] for ln in lines] == [f"[CROP] walkway: full-size person crop {n}" for n in (1, 3)]


def test_a_folder_that_refuses_full_size_pictures_does_not_open_the_gate_for_small_ones(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ce, "FULL_CROPS_PER_DAY", 2)

    def boom(_crop, _ref):
        raise OSError("read-only")

    store, where, slot = ThumbStore(tmp_path), Whereabouts(), ThumbRateLimiter(1000.0)
    got = [_run(store, full_fn=boom, where=where, limiter=slot, shade=i, left=100.0 * i)[0]["thumb_ref"] for i in range(9)]
    assert sum(map(bool, got)) == 3                       # two by the cap, one by the slot


def test_other_cameras_keep_only_the_small_copy(tmp_path) -> None:
    for kw in ({"stream": "cam0"}, {"streams": ()}):
        obj, stats = _run(ThumbStore(tmp_path), **kw)
        assert obj["thumb_ref"] and "full_crops" not in stats and _full(tmp_path) == []


def test_a_failed_write_costs_only_the_full_size_picture(tmp_path) -> None:
    def boom(_crop, _ref):
        raise OSError("disk full")

    obj, stats = _run(ThumbStore(tmp_path), full_fn=boom)
    assert obj["thumb_ref"] and obj["embedding"] and "full_crops" not in stats


def test_deleting_or_pruning_the_thumbnail_takes_both(tmp_path) -> None:
    ref = _run(ThumbStore(tmp_path))[0]["thumb_ref"]
    assert delete_thumbs(tmp_path, [ref]) == (1, 0, []) and _full(tmp_path) == []
    now = [1_000_000.0]
    store = ThumbStore(tmp_path, retention_days=1, clock=lambda: now[0])
    _run(store)
    now[0] += 2 * 86400
    assert store.prune() == 2 and _full(tmp_path) == []


def test_a_full_size_picture_that_cannot_go_is_a_no_and_keeps_its_thumbnail(tmp_path) -> None:
    ref = ThumbStore(tmp_path).put(Image.new("RGB", (40, 80)))
    (tmp_path / "full" / f"{ref.split(':', 1)[1]}.jpg").mkdir(parents=True)
    deleted, _gone, failed = delete_thumbs(tmp_path, [ref])
    assert deleted == 0 and failed and (tmp_path / f"{ref.split(':', 1)[1]}.jpg").exists()


def test_the_outdoor_cameras_are_on_by_default() -> None:
    assert Settings(_env_file=None).full_crop_streams == ["doorbell", "walkway"]
