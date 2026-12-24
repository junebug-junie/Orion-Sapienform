"""Outdoor person crops kept at full size (2026-12-24): every one, beside its thumbnail, and gone with it."""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.crop_embeddings import ThumbRateLimiter, ThumbStore, attach_crop_embeddings
from app.picture_files import delete_thumbs
from app.settings import Settings
from orion.vision.zones import Zone

ALL = [Zone(name="all", polygon=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), embed=True)]
ZONES = {"walkway": ALL, "cam0": ALL}
BOX = [600.0, 100.0, 700.0, 500.0]


def _run(store, stream="walkway", label="person", limiter=None, full_fn=None, shade=0, streams=("walkway",)):
    obj = {"label": label, "score": 0.9, "box_xyxy": list(BOX)}
    stats = attach_crop_embeddings(
        [obj], Image.new("RGB", (1000, 1000), (shade, 90, 160)),
        request={"want_crop_embeddings": True, "stream_id": stream}, params={},
        embed_fn=lambda crops: np.ones((len(crops), 4), dtype=np.float32), zones_by_stream=ZONES, model_id="m",
        embed_profile="embed_image", min_score=0.35, thumb_fn=store.put, thumb_limiter=limiter,
        full_crop_fn=full_fn or store.put_full, full_crop_streams=streams)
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
