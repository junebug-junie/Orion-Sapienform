"""Delete saved picture files when orion-sql-writer asks (issue #5753).

This service writes the crop thumbnails (VISION_CROP_THUMB_DIR) and the saved face-check frames
(VISION_FACE_FRAMES_DIR), so it is the one that deletes them. orion-sql-writer owns the rows: it works
out which files no surviving row uses, asks here, and deletes its rows only on an ``ok`` reply.

``ok`` means every asked-for file was looked for and is not on disk now. A folder that is missing or
switched off is an error, not "nothing to delete": the files may well be somewhere this process cannot see.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from loguru import logger

from orion.schemas.vision import (
    VisionFaceFrameSpanV1,
    VisionPictureFilesDeleteResultV1,
    VisionPictureFilesDeleteV1,
)

from .crop_embeddings import FULL_CROP_DIR
from .face_frames import _safe

MAX_FAILED_LISTED = 20
# A frame is saved after it was captured: detection queues. The file name carries the save time.
SAVE_LAG = timedelta(minutes=5)
_STEM_RE = re.compile(r"^(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})_(?P<us>\d{6})_")
_CAPTURE_MS_RE = re.compile(r"_(\d{13})_[0-9a-fA-F]+\.[A-Za-z]+$")


def delete_thumbs(root: Path, refs: Sequence[str]) -> Tuple[int, int, List[str]]:
    """(deleted, already gone, failed). The schema has already checked each ref is a bare content hash."""
    deleted = gone = 0
    failed: List[str] = []
    for ref in dict.fromkeys(refs):
        path = root / f"{ref.split(':', 1)[1]}.jpg"
        full = root / FULL_CROP_DIR / path.name
        try:
            full.unlink(missing_ok=True)      # first: while it is left, so is the thumbnail that leads to it
            path.unlink()
            deleted += 1
        except FileNotFoundError:
            gone += 1
        except OSError as exc:
            failed.append(f"{ref[:18]}: {type(exc).__name__}")
            continue
        if path.exists() or full.exists():
            failed.append(f"{ref[:18]}: still on disk")
    return deleted, gone, failed


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def _captured_at(sidecar: Path, saved_at: datetime) -> datetime:
    """When the camera took the frame: from the source file name in the sidecar, else the save time."""
    try:
        meta = json.loads(sidecar.read_text())
        m = _CAPTURE_MS_RE.search(str(meta.get("image_path") or ""))
        if m:
            return datetime.fromtimestamp(int(m.group(1)) / 1000.0, tz=timezone.utc)
    except (OSError, ValueError, AttributeError):
        pass
    return saved_at


def delete_face_frames(root: Path, spans: Sequence[VisionFaceFrameSpanV1]) -> Tuple[int, List[str]]:
    """Every saved frame (with its sidecar and face crops) captured, or saved, inside a span."""
    by_stream: Dict[str, List[Tuple[datetime, datetime]]] = {}
    for sp in spans:
        by_stream.setdefault(_safe(sp.stream_id), []).append((_utc(sp.start), _utc(sp.end)))
    deleted = 0
    failed: List[str] = []
    for stream, windows in by_stream.items():
        days = set()
        for start, end in windows:
            day = start.date()
            while day <= (end + SAVE_LAG).date():
                days.add(day)
                day += timedelta(days=1)
        for day in sorted(days):
            folder = root / stream / day.isoformat()
            if not folder.is_dir():
                continue
            groups: Dict[str, List[Path]] = {}
            for p in folder.iterdir():
                if _STEM_RE.match(p.name) and p.suffix in (".jpg", ".json"):
                    groups.setdefault(re.sub(r"_face\d+$", "", p.stem), []).append(p)
            for stem, files in groups.items():
                m = _STEM_RE.match(stem + "_")
                saved = datetime(day.year, day.month, day.day, int(m["h"]), int(m["m"]), int(m["s"]),
                                 int(m["us"]), tzinfo=timezone.utc)
                near = [(a, b) for a, b in windows if a <= saved <= b + SAVE_LAG]
                if not near:
                    continue
                taken = _captured_at(folder / f"{stem}.json", saved)
                if not any(a <= t <= b for a, b in near for t in (taken, saved)):
                    continue
                # The sidecar goes last: while a picture is left, the capture time is too.
                ok = True
                for p in sorted(files, key=lambda f: f.suffix == ".json"):
                    if p.suffix == ".json" and not ok:
                        continue
                    try:
                        p.unlink(missing_ok=True)
                    except OSError as exc:
                        ok = False
                        failed.append(f"face frame {stream}: {type(exc).__name__}")
                deleted += ok
    return deleted, failed


def delete_picture_files(req: VisionPictureFilesDeleteV1, *, thumb_dir: Optional[str],
                         face_frames_dir: Optional[str]) -> VisionPictureFilesDeleteResultV1:
    deleted = gone = frames = 0
    failed: List[str] = []
    if req.refs:
        root = Path(thumb_dir) if (thumb_dir or "").strip() else None
        if root is None or not root.is_dir():
            return VisionPictureFilesDeleteResultV1(ok=False, error="thumb_folder_unavailable")
        deleted, gone, failed = delete_thumbs(root, req.refs)
    if req.face_frames:
        if not (face_frames_dir or "").strip():
            return VisionPictureFilesDeleteResultV1(ok=False, error="face_frames_folder_unavailable",
                                                    deleted=deleted, already_gone=gone)
        root = Path(face_frames_dir)
        if not root.is_dir():
            # The store creates it on the first save, so with the parent there it means "none saved yet".
            if not root.parent.is_dir():
                return VisionPictureFilesDeleteResultV1(ok=False, error="face_frames_folder_unavailable",
                                                        deleted=deleted, already_gone=gone)
        else:
            frames, bad = delete_face_frames(root, req.face_frames)
            failed.extend(bad)
    logger.info(f"[PICTURE_FILES] deleted={deleted} already_gone={gone} face_frames={frames} failed={len(failed)}")
    return VisionPictureFilesDeleteResultV1(
        ok=not failed, error=f"{len(failed)}_files_not_deleted" if failed else None, deleted=deleted,
        already_gone=gone, face_frames_deleted=frames, failed=failed[:MAX_FAILED_LISTED])
