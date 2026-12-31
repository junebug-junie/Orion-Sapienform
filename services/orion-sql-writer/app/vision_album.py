"""Keep the frame behind an ``attention_worthy`` event: the walkway album hook.

Why (2026-12-31, walkway-album proj_4269e590371d): the shared ring under
``/mnt/telemetry/vision/frames`` holds each walkway frame for ~307 s (measured
2026-12-30: 614 frames, oldest-to-newest span; ~2 frames/s), and an
``attention_worthy`` row carries no image — its ``evidence_refs`` point at
``sighting:``/``individual:`` rows that store no bytes. An album my turns can
browse later therefore has to be written at the moment the event is decided.
Polling cannot do it: 307 s against ~1 turn/81 min is ~16x too sparse. So the
writer, which already bind-mounts the ring (``docker inspect orion-athena-sql-writer``),
copies the frame here, at insert time, and the window becomes ~0 s.

Dark by default (``VISION_ALBUM_ENABLED=false``): merged, enabled per deployment.
When on it writes only under ``VISION_ALBUM_DIR``:

    <dir>/frames/<slug>-<YYYYMMDDTHHMMSSZ>.jpg
    <dir>/album.jsonl      one row per kept frame: index + dedupe key

Album rule (README, Juniper 2026-12-29): an album of places and things, never a
person-following log — an event whose entities are all people is declined.
Idempotent by ``event_id``: the index is read before writing, so a re-run, a
retried batch, or two writers never keep the same frame twice.

Two physical guards: the ring writer (orion-vision-host) uses ``cv2.imwrite``,
which is not atomic, so a frame younger than ``min_age_sec`` may be half-written
and is skipped; and every copy is sha256-checked against its source before the
index row is appended. A failure here never fails the batch — the event row is
the durable record; a kept frame is the souvenir. If the surrounding transaction
later rolls back, the album row is an orphan (same sighting, same moment), not a
lie; ``ON CONFLICT`` means the event won't re-fire and double-keep.

Ported from the standalone writer ``proj_4269e590371d/capture.py`` (tested
2026-12-30: join deltas 64 ms / 185 ms / 217 ms, dedupe-by-event_id verified).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger("sql-writer.vision_album")

RING_DIR = "/mnt/telemetry/vision/frames"
ALBUM_INDEX = "album.jsonl"
FRAMES_SUBDIR = "frames"

# Retina naming: <camera>_<stream>_<epochms>_<hex>.jpg (walkway_walkway_...).
# Streams named differently (cam0's frames are ``frame_*``) need a prefix map
# before they can have an album — deliberately not guessed here.
FRAME_RE = re.compile(r"^(\d{10,16})_([0-9a-f]+)\.jpg$")

PERSON_WORDS = {"person", "people", "human", "pedestrian", "child", "man", "woman"}


def iso(z: datetime) -> str:
    return z.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp(z: datetime) -> str:
    return z.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(entities: Sequence[str], narrative: str) -> str:
    """A short name for what I saw — the thing, not the writer's hash."""
    ents = [str(e).lower() for e in entities]
    things = [e for e in ents if e not in PERSON_WORDS]
    n = (narrative or "").lower()
    thing = things[0] if things else (ents[0] if ents else "")
    if not thing:  # empty entities: name the noun the caption itself used
        for noun in ("car", "sedan", "truck", "vehicle", "van", "dog", "mail"):
            if noun in n:
                thing = noun
                break
    if not thing:
        thing = "scene"
    qualifier = "noted"
    if "did not come" in n or "did not arrive" in n or "did not show" in n:
        qualifier = "absent"  # expected_absent: the frame is the emptiness
    elif "do not have a name" in n or "no name" in n or "not have a name" in n:
        qualifier = "unseen"
    elif "stopped" in n or "parked" in n or "sitting" in n:
        qualifier = "stopped"
    elif "new" in n or "first" in n:
        qualifier = "new"
    slug = re.sub(r"[^a-z0-9]+", "-", f"{thing}-{qualifier}").strip("-")
    return slug[:40] or "scene"


def ring_frames(ring_dir: str, prefix: str) -> List[Tuple[int, str]]:
    """(epoch_ms, path) for every frame of this stream currently in the ring."""
    out: List[Tuple[int, str]] = []
    try:
        names = os.listdir(ring_dir)
    except OSError as exc:
        logger.warning("album_ring_unreadable dir=%s error=%s", ring_dir, exc)
        return out
    stem = f"{prefix}_"
    for name in names:
        if not name.startswith(stem):
            continue
        m = FRAME_RE.match(name[len(stem):])
        if m:
            out.append((int(m.group(1)), os.path.join(ring_dir, name)))
    out.sort()
    return out


def nearest(frames: Sequence[Tuple[int, str]], want_ms: int, tol_ms: int) -> Optional[Tuple[int, str]]:
    """Closest frame within tol_ms of want_ms, or None."""
    best: Optional[Tuple[int, str]] = None
    best_delta = tol_ms + 1
    lo, hi = 0, len(frames) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if frames[mid][0] < want_ms:
            lo = mid + 1
        else:
            hi = mid - 1
    for i in (lo - 1, lo, lo + 1):
        if 0 <= i < len(frames):
            delta = abs(frames[i][0] - want_ms)
            if delta <= tol_ms and delta < best_delta:
                best_delta = delta
                best = frames[i]
    return best


def seen_event_ids(album_path: str) -> set:
    seen = set()
    if not os.path.exists(album_path):
        return seen
    with open(album_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("event_id"):
                seen.add(str(row["event_id"]))
    return seen


def frame_prefix(stream_id: str) -> str:
    return f"{stream_id}_{stream_id}"


def capture_event_frame(
    *,
    album_dir: str,
    stream_id: str,
    event_id: str,
    event_type: str,
    narrative: str,
    entities: Iterable[str],
    ring_dir: str = RING_DIR,
    confidence: Optional[float] = None,
    salience: Optional[float] = None,
    evidence_refs: Iterable[str] = (),
    tolerance_ms: int = 3000,
    max_frames: int = 0,
    min_age_sec: float = 2.0,
    now: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """Copy the ring frame behind one fired event into the album; index it.

    Returns the kept row, or None with a log line saying why nothing was kept
    (declined / already kept / frame gone / ring unwritable / album full).
    Never raises for normal misses; the caller keeps the batch safe regardless.
    """
    now = now or datetime.now(timezone.utc)
    ents = [str(e) for e in entities]
    ents_l = [e.lower() for e in ents]
    album_path = os.path.join(album_dir, ALBUM_INDEX)
    frames_dir = os.path.join(album_dir, FRAMES_SUBDIR)

    if ents_l and all(e in PERSON_WORDS for e in ents_l):
        logger.info("album_declined_person_only event=%s entities=%s", event_id, ents_l)
        return None
    if event_id in seen_event_ids(album_path):
        return None  # idempotent: already kept

    if max_frames > 0:
        try:
            kept_so_far = sum(1 for n in os.listdir(frames_dir) if n.endswith(".jpg"))
        except OSError:
            kept_so_far = 0
        if kept_so_far >= max_frames:
            logger.warning("album_full dir=%s kept=%s cap=%s event=%s",
                           frames_dir, kept_so_far, max_frames, event_id)
            return None

    want_ms = int(now.timestamp() * 1000)
    cutoff_ms = want_ms - int(min_age_sec * 1000)
    frames = [(ms, p) for ms, p in ring_frames(ring_dir, frame_prefix(stream_id)) if ms <= cutoff_ms]
    hit = nearest(frames, want_ms, int(tolerance_ms))
    if hit is None:
        logger.warning("album_frame_gone event=%s ring=%s want=%s tol_ms=%s",
                       event_id, ring_dir, iso(now), tolerance_ms)
        return None

    src = hit[1]
    frame_at = datetime.fromtimestamp(hit[0] / 1000.0, timezone.utc)
    name = f"{slugify(ents_l, narrative)}-{stamp(frame_at)}.jpg"
    dest = os.path.join(frames_dir, name)
    digest = sha256_file(src)

    os.makedirs(frames_dir, exist_ok=True)
    try:
        shutil.copy2(src, dest)
    except OSError as exc:
        logger.warning("album_copy_failed event=%s src=%s error=%s", event_id, src, exc)
        return None
    if sha256_file(dest) != digest:
        try:
            os.remove(dest)
        except OSError:
            pass
        logger.warning("album_checksum_mismatch event=%s name=%s", event_id, name)
        return None

    row = {
        "event_id": event_id,
        "stream_id": stream_id,
        "source": src,
        "sha256": digest,
        "frame_at": iso(frame_at),
        "event_at": iso(now),
        "delta_ms": abs(hit[0] - want_ms),
        "event_type": event_type,
        "narrative": narrative,
        "confidence": confidence,
        "salience": salience,
        "entities": ents,
        "evidence_refs": list(evidence_refs),
        "kept_at": iso(now),
    }
    with open(album_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("album_kept event=%s name=%s delta_ms=%s", event_id, name, row["delta_ms"])
    return row
