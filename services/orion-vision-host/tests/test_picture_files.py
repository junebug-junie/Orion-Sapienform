"""Deleting saved picture files when orion-sql-writer asks (issue #5753, app/picture_files.py)."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from app import main as host_main
from app.crop_embeddings import ThumbStore
from app.face_frames import FaceFrameStore
from app.picture_files import delete_picture_files
from app.settings import Settings
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.schemas.vision import (
    PICTURE_FILES_DELETE_KIND,
    PICTURE_FILES_DELETE_REPLY_PREFIX,
    VisionPictureFilesDeleteResultV1,
    VisionPictureFilesDeleteV1,
)

REPO = Path(__file__).resolve().parents[3]
T = datetime(2026, 12, 20, 23, 59, 58, tzinfo=timezone.utc)


def _delete(req, thumbs="", frames=""):
    return delete_picture_files(VisionPictureFilesDeleteV1(**req), thumb_dir=str(thumbs), face_frames_dir=str(frames))


def test_only_the_named_thumbnails_go(tmp_path) -> None:
    store = ThumbStore(tmp_path)
    a, b = (store.put(Image.new("RGB", (40, 80), c)) for c in ("red", "blue"))
    out = _delete({"refs": [a, a, "thumb:" + "0" * 64]}, thumbs=tmp_path)
    assert (out.ok, out.deleted, out.already_gone) == (True, 1, 1)
    assert [p.name for p in tmp_path.glob("*.jpg")] == [f"{b[6:]}.jpg"]


def test_a_file_that_cannot_go_is_a_no(tmp_path) -> None:
    ref = "thumb:" + "1" * 64
    (tmp_path / f"{'1' * 64}.jpg").mkdir()      # unlink fails on a directory, whoever runs the test
    out = _delete({"refs": [ref]}, thumbs=tmp_path)
    assert not out.ok and out.failed and out.error == "1_files_not_deleted"


@pytest.mark.parametrize("folder", ["", "/nonexistent/thumbs"])
def test_a_folder_it_cannot_see_is_a_no_not_already_gone(folder) -> None:
    out = _delete({"refs": ["thumb:" + "1" * 64]}, thumbs=folder)
    assert not out.ok and out.error == "thumb_folder_unavailable"


@pytest.mark.parametrize("ref", ["thumb:../../etc/passwd", "thumb:" + "A" * 64, "x" * 64, "thumb:" + "a" * 63])
def test_only_a_content_hash_can_be_asked_for(ref) -> None:
    with pytest.raises(ValidationError):
        VisionPictureFilesDeleteV1(refs=[ref])


def _frame(root: Path, stream: str, taken: datetime, *, lag: float = 1.0) -> list[Path]:
    store = FaceFrameStore(root, min_interval_sec=0, clock=lambda: taken.timestamp() + lag)
    ms = int(taken.timestamp() * 1000)
    rel = store.save(stream, Image.new("RGB", (200, 100)), {
        "face_boxes": [[10, 10, 40, 40]], "candidates": [{"state": "unsure", "similarity": 0.2}],
        "image_path": f"/frames/{stream}_{stream}_{ms}_ab12cd34.jpg"})
    stem = str(root / rel)[:-len(".jpg")]       # not with_suffix: the similarity in the name has a dot
    return [Path(stem + end) for end in (".jpg", ".json", "_face0.jpg")]


def test_face_frames_go_by_camera_and_moment_across_midnight(tmp_path) -> None:
    hit = _frame(tmp_path, "cam0", T, lag=40)               # saved the next UTC day
    late = _frame(tmp_path, "cam0", T + timedelta(seconds=30))
    other = _frame(tmp_path, "porch", T)
    assert all(p.exists() for p in hit + late + other) and hit[0].parent.name == "2026-12-21"
    span = {"stream_id": "cam0", "start": T - timedelta(seconds=2), "end": T + timedelta(seconds=2)}
    out = _delete({"face_frames": [span]}, frames=tmp_path)
    assert out.ok and out.face_frames_deleted == 1
    assert not any(p.exists() for p in hit) and all(p.exists() for p in late + other)


def test_no_face_frames_folder_yet_is_fine(tmp_path) -> None:
    span = {"stream_id": "cam0", "start": T, "end": T}
    assert _delete({"face_frames": [span]}, frames=tmp_path / "face_frames").ok
    assert not _delete({"face_frames": [span]}, frames="/nonexistent/a/b").ok
    blank = delete_picture_files(VisionPictureFilesDeleteV1(face_frames=[span]), thumb_dir=None, face_frames_dir="")
    assert not blank.ok      # switched off: older frames may still be on disk


def test_the_listener_answers_and_refuses_a_stray_reply_channel(tmp_path, monkeypatch) -> None:
    ref = ThumbStore(tmp_path).put(Image.new("RGB", (40, 80), "red"))
    monkeypatch.setattr(host_main.settings, "VISION_CROP_THUMB_DIR", str(tmp_path))
    sent = []

    class Bus:
        codec = OrionCodec()

        async def publish(self, channel, env):
            sent.append((channel, env))

    svc = host_main.VisionHostService()
    svc.bus = Bus()

    def ask(payload, reply):
        env = BaseEnvelope(kind=PICTURE_FILES_DELETE_KIND, source=ServiceRef(name="orion-sql-writer", version="t"),
                           correlation_id=uuid.uuid4(), reply_to=reply, payload=payload)
        asyncio.run(svc._on_picture_files_delete({"data": Bus.codec.encode(env)}))
        return [(c, VisionPictureFilesDeleteResultV1.model_validate(
            json.loads(json.dumps(e.payload if isinstance(e.payload, dict) else e.payload.model_dump())))) for c, e in sent]

    reply = PICTURE_FILES_DELETE_REPLY_PREFIX + "1"
    ((channel, out),) = ask({"refs": [ref]}, reply)
    assert channel == reply and out.ok and out.deleted == 1
    sent.clear()
    ((_, out),) = ask({"refs": ["nope"]}, reply)
    assert not out.ok and out.error == "ValidationError"
    sent.clear()
    assert ask({"refs": [ref]}, "orion:somewhere:else") == []


def test_only_the_lane_that_owns_the_folder_answers(monkeypatch) -> None:
    assert Settings.model_fields["VISION_PICTURE_FILES_DELETE_ENABLED"].default is False
    here = REPO / "services" / "orion-vision-host"
    assert "VISION_PICTURE_FILES_DELETE_ENABLED=${VISION_PICTURE_FILES_DELETE_ENABLED:-true}" in (here / "docker-compose.yml").read_text()
    assert "VISION_PICTURE_FILES_DELETE" not in (here / "docker-compose.circe-qwen.yml").read_text()
    monkeypatch.setattr(host_main.settings, "VISION_CROP_THUMB_DIR", "/x")
    for on in (True, False):
        monkeypatch.setattr(host_main.settings, "VISION_PICTURE_FILES_DELETE_ENABLED", on)
        assert host_main.deletes_picture_files() is on
    monkeypatch.setattr(host_main.settings, "VISION_PICTURE_FILES_DELETE_ENABLED", True)
    monkeypatch.setattr(host_main.settings, "VISION_CROP_THUMB_DIR", " ")
    assert not host_main.deletes_picture_files()
