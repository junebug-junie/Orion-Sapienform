"""Per-box crop embeddings for the walkway camera (individuals, idea 1).

docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md.

When a detect request sets ``want_crop_embeddings``, every detected box whose
label is in the tracked set gets a zone (``orion.vision.zones``) and, unless
that zone forbids it, an L2-normalized SigLIP vector of its crop. The vector
rides on the object (``VisionObject.embedding``) so the individuals reducer in
orion-sql-writer can cluster it without reaching into this service's volume.

The patio rule is enforced here, before any pixels reach the embedder: a box
in a no-embed zone is never cropped for embedding at all. It also fails
closed: if the zones file is missing, nothing is embedded, because "no zones
known" must not silently mean "the patio is fair game".

Pure functions over plain dicts plus an injected ``embed_fn`` so the privacy
rule is testable without a GPU.

**Thumbnails (the ask card's picture).** For every crop it embeds -- and only
those; the thumbnail is made from the exact same crop list the embedder is
handed, so a no-embed-zone box structurally cannot get one -- the host writes
a small JPEG (``THUMB_MAX_SIDE`` px, quality ``THUMB_QUALITY``) named by the
sha256 of its bytes under ``VISION_CROP_THUMB_DIR`` and returns
``thumb_ref="thumb:<sha256>"`` on the object. Except for people at the outdoor cameras (next part), at most one thumbnail per
stream AND label per ``VISION_CROP_THUMB_MIN_INTERVAL_SEC``
(``ThumbRateLimiter``; per label since 2026-10-20 so a parked car cannot use
up a passing person's slot), and only on the router's triggered tier when the
request says which tier it is. Retention: thumbnails are kept forever by
default (``VISION_CROP_THUMB_RETENTION_DAYS=0``, Juniper 2026-10-20). A
positive value makes a background thread in ``ThumbStore`` (never the detect
path) delete thumbnails not written for that many days. The Hub serves them read-only
by hash (``/api/vision/crop-thumbs/<sha256>``).

**Full-size person crops (2026-12-24).** At the cameras in ``VISION_FULL_CROP_STREAMS`` a passing person is gone in
seconds, and a face in a 160 px copy is too small to read again. There every picture of a person who is new or has moved
(``Whereabouts``) is kept, small and full size, on both tiers: the first look at somebody is always a baseline one.
A person who stays put goes back to the slot, and after ``STILL_FULL_SEC`` gets no more full-size pictures, so a
figure on the patio that reads as a person cannot fill the disk.

A box whose bottom-center is outside a no-embed zone can still contain its
pixels, so any box that INTERSECTS a no-embed zone
(``orion.vision.zones.intersects_no_embed``) gets neither an embedding nor a
thumbnail. Since 2026-10-15 no configured zone is no-embed (Juniper lifted the
patio rule), so this is a generic mechanism nothing uses today.

**Faces (2026-10-15).** When the request also sets ``want_crop_faces`` (the
router's policy for that stream), each EMBEDDED crop whose label is
in ``crop_face_labels`` (default ``person``) is handed to ``face_fn`` -- the
identity_face profile's already-loaded MTCNN + InceptionResnetV1 -- which
returns the most confident face's 512-d vector, its probability and the face
crop, or None. The vector rides on the object (``face_embedding``) to the
individuals reducer; the face crop becomes ``face_thumb_ref`` (own rate
limiter, triggered tier only), which the ask card prefers. A stream with no
zones on file never reaches the embed list, so it can never get a face here
(cam0 has had a zone since 2026-11, carbon since 2026-12-22). Juniper's enrolled gallery is not read or written by this
path.

**OSNet shadow vector (2026-10-16).** When ``osnet_fn`` is given (the
``VISION_OSNET_SHADOW_ENABLED`` kill switch, app/osnet_shadow.py), every
EMBEDDED crop whose label is in ``OSNET_LABELS`` (``person``: OSNet is a person
re-identification model) also gets ``osnet_embedding`` (512-d, L2-normalized)
and ``osnet_model_id``. Same crop pixels as the SigLIP vector. Shadow only:
the individuals reducer does not read it. An OSNet failure costs the OSNet
vector, never the SigLIP vector, the face or the detection. Every embedded
crop also carries ``embedding_model_id``: the body model that ACTUALLY made
its vector (SigLIP v1 today, because SigLIP2 does not load), not the one the
profile asks for.

**AdaFace shadow vector (2026-12-23).** When ``adaface_fn`` is given (the
``VISION_ADAFACE_ENABLED`` switch, app/adaface_shadow.py) and the request sets
``want_crop_faces``, the same crops ``face_fn`` sees also get
``adaface_embedding`` (512-d, unit), ``adaface_model_id``, ``adaface_norm``,
``adaface_face_px`` and ``adaface_face_prob``. It finds its own face, down to 20 px,
so it can exist where the facenet vector does not. Where that finds none, the head is enlarged 3 times and
searched again; such a face has its own ``adaface_model_id``. No picture is saved for such a
face. Shadow only: nothing live reads it, and a failure costs only it.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from loguru import logger
from PIL import Image

from orion.vision.stationary import box_iou
from orion.vision.zones import (
    DEFAULT_ZONES_PATH,
    Zone,
    intersects_no_embed,
    load_zones,
    may_embed,
    zone_for_box,
)

DEFAULT_CROP_EMBEDDING_LABELS = ("person", "dog", "bicycle", "stroller", "vehicle")
DEFAULT_MAX_CROPS_PER_FRAME = 8
DEFAULT_MIN_SIDE_PX = 16

EmbedFn = Callable[[List[Image.Image]], np.ndarray]
# Crops in, per crop: (face vector, face detection probability, face crop) or None.
FaceHit = Tuple[Sequence[float], float, Image.Image]
FaceFn = Callable[[List[Image.Image]], List[Optional[FaceHit]]]
DEFAULT_CROP_FACE_LABELS = ("person",)
OSNET_LABELS = frozenset({"person"})
ADAFACE_FAILED = "failed:"   # prefix of adaface_model_id on a crop whose AdaFace pass raised
ADAFACE_KEYS = ("adaface_embedding", "adaface_model_id", "adaface_norm", "adaface_face_px", "adaface_face_prob")
# The vectors ride the bus inline. They are never written to the detection JSON on disk.
VECTOR_KEYS = ("embedding", "face_embedding", "osnet_embedding", "adaface_embedding")
# Everything this module sets from a crop's pixels, dropped together when the crop pass fails.
CROP_KEYS = ("embedding", "embedding_ref", "thumb_ref", "face_embedding", "face_score", "face_thumb_ref",
             "embedding_model_id", "osnet_embedding", "osnet_model_id") + ADAFACE_KEYS
OSNET_DIM = 512  # app/osnet_shadow.FEATURE_DIM; a vector of any other length is not OSNet
# A crop in, "thumb:<sha256>" (or None) out.
ThumbFn = Callable[[Image.Image], Optional[str]]

THUMB_REF_PREFIX = "thumb:"
THUMB_MAX_SIDE = 160
THUMB_QUALITY = 70
# The same crop at its own size, ``<root>/full/<the thumbnail's hash>.jpg``. No field and no row names it: whoever has the
# thumbnail's reference has this one, and deleting the thumbnail deletes both (app/picture_files.py).
FULL_CROP_DIR = "full"
FULL_CROP_QUALITY = 92
FULL_CROP_LABEL = "person"
SAME_SPOT_IOU = 0.8          # a box overlapping an earlier one this much has not moved
SAME_SPOT_FORGET_SEC = 120.0  # an empty spot is forgotten after this: the next person there is new
STILL_FULL_SEC = 300.0       # full-size pictures of somebody who stays put, for this long
FULL_CROPS_PER_DAY = 5000    # per camera, whatever moves: about 300 MB. A guard for the disk, far above a busy day
DEFAULT_THUMB_RETENTION_DAYS = 0.0  # 0 = keep forever
# A ``.tmp`` left by a crash mid-write is removed after this, even when photos are kept forever.
STALE_TMP_SEC = 86400.0
DEFAULT_THUMB_MIN_INTERVAL_SEC = 10.0


class ThumbRateLimiter:
    """At most one thumbnail per key per ``min_interval_sec``. A parked car
    embedded every frame must not write ~30k files a day. The crop-thumbnail
    caller keys by (stream, label), so each label has its own slot."""

    def __init__(self, min_interval_sec: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._clock = clock
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()

    def take(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            last = self._last.get(key)
            if last is not None and now - last < self.min_interval_sec:
                return False
            self._last[key] = now
            return True


class Whereabouts:
    """How long the person in this box has been in the same spot, per camera. In memory only: after a restart everybody
    is new once."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._spots: Dict[str, List[Dict[str, Any]]] = {}
        self._kept: Dict[str, Tuple[int, int]] = {}
        self._lock = threading.Lock()

    def still_for(self, stream_id: str, box: Sequence[float]) -> float:
        """Seconds in this spot; 0.0 for somebody new or moved. The spot keeps its first box, so a slow walk leaves it."""
        now = self._clock()
        with self._lock:
            spots = [s for s in self._spots.get(stream_id, []) if now - s["seen"] <= SAME_SPOT_FORGET_SEC]
            self._spots[stream_id] = spots
            for s in spots:
                if box_iou(s["box"], box) >= SAME_SPOT_IOU:
                    s["seen"] = now
                    return max(now - s["since"], 1e-3)
            spots.append({"box": [float(v) for v in box], "since": now, "seen": now})
            return 0.0

    def under_daily_cap(self, stream_id: str) -> bool:
        """False once the camera had its share: no more full-size pictures, and small ones only through the slot."""
        day = int(self._clock() // 86400)
        with self._lock:
            kept_day, n = self._kept.get(stream_id, (day, 0))
        return kept_day != day or n < FULL_CROPS_PER_DAY

    def count_full(self, stream_id: str) -> int:
        """Counts one full-size picture, before it is written: a folder that refuses them must reach the cap too, or
        nothing holds the small ones back. Returns how many this day (24-hour spans from the start)."""
        day = int(self._clock() // 86400)
        with self._lock:
            kept_day, n = self._kept.get(stream_id, (day, 0))
            n = n + 1 if kept_day == day else 1
            self._kept[stream_id] = (day, n)
        if n == FULL_CROPS_PER_DAY:
            logger.warning(f"[CROP] {stream_id}: {n} full-size person crops, no more for up to 24 hours")
        return n


def thumb_slot_key(stream_id: str, label: Any) -> str:
    """The crop-thumbnail limiter key: one slot per stream AND label. Live
    2026-10-16..20 with one slot per stream: vehicles 32,799 crops -> 197
    thumbs, people 973 -> 106, and a 27-sighting person had pictures on 4."""
    return f"{stream_id}\x1f{_norm_label(label)}"


def encode_thumb(crop: Image.Image, *, max_side: int = THUMB_MAX_SIDE, quality: int = THUMB_QUALITY) -> bytes:
    img = crop.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class ThumbStore:
    """Content-addressed crop thumbnails on local disk, kept forever unless
    ``retention_days`` > 0 (then pruned by age).

    ``put`` writes ``<root>/<sha256>.jpg`` atomically (temp file + rename) and
    returns ``thumb:<sha256>``. A second put of identical bytes just refreshes
    the file's mtime, so a thumbnail still being produced is not pruned. The
    prune runs on a daemon thread every ``prune_interval_sec``
    (``start_pruner``), never on the detect path -- the writer owns its
    retention, no separate job to forget.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        retention_days: float = DEFAULT_THUMB_RETENTION_DAYS,
        prune_interval_sec: float = 3600.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root)
        self.retention_sec = max(0.0, float(retention_days)) * 86400.0
        self.prune_interval_sec = float(prune_interval_sec)
        self._clock = clock
        self._pruner: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start_pruner(self) -> None:
        if self._pruner is not None and self._pruner.is_alive():
            return

        def _loop() -> None:
            while not self._stop.is_set():
                try:
                    self.prune()
                except Exception as exc:
                    logger.warning(f"[CROP] thumbnail prune failed: {exc}")
                self._stop.wait(self.prune_interval_sec)

        self._pruner = threading.Thread(target=_loop, name="crop-thumb-prune", daemon=True)
        self._pruner.start()

    def stop_pruner(self) -> None:
        self._stop.set()

    def put(self, crop: Image.Image) -> Optional[str]:
        data = encode_thumb(crop)
        digest = hashlib.sha256(data).hexdigest()
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{digest}.jpg"
        now = self._clock()
        if path.exists():
            os.utime(path, (now, now))
        else:
            tmp = self.root / f".{digest}.{os.getpid()}.tmp"
            tmp.write_bytes(data)
            os.utime(tmp, (now, now))
            os.replace(tmp, path)
        return f"{THUMB_REF_PREFIX}{digest}"

    def put_full(self, crop: Image.Image, thumb_ref: str) -> None:
        """The crop at full size beside its thumbnail. A 160 px copy of a body has a face of about 20 px: too small to
        read again with a better model."""
        folder = self.root / FULL_CROP_DIR
        folder.mkdir(parents=True, exist_ok=True)
        digest = thumb_ref.split(":", 1)[1]
        now = self._clock()
        tmp = folder / f".{digest}.{os.getpid()}.tmp"
        crop.convert("RGB").save(tmp, format="JPEG", quality=FULL_CROP_QUALITY)
        os.utime(tmp, (now, now))
        os.replace(tmp, folder / f"{digest}.jpg")

    def prune(self, now: Optional[float] = None) -> int:
        now = self._clock() if now is None else now
        if not self.root.is_dir():
            return 0
        keep_forever = self.retention_sec <= 0
        removed = 0
        full = self.root / FULL_CROP_DIR
        for p in [*self.root.iterdir(), *(full.iterdir() if full.is_dir() else ())]:
            is_tmp = p.name.endswith(".tmp")
            if not (p.name.endswith(".jpg") or is_tmp):
                continue
            if keep_forever and not is_tmp:
                continue  # retention 0 = photos are never deleted by age
            limit = STALE_TMP_SEC if keep_forever else self.retention_sec
            try:
                if now - p.stat().st_mtime > limit:
                    p.unlink()
                    removed += 1
            except FileNotFoundError:
                continue
        if removed:
            logger.info(f"[CROP] pruned {removed} crop thumbnail file(s)"
                        + (" (stale .tmp only; photos kept forever)" if keep_forever
                           else f" older than {self.retention_sec / 86400:.0f}d"))
        return removed

_ZONES_CACHE: Dict[str, Optional[Dict[str, List[Zone]]]] = {}


def zones_path() -> Path:
    return Path(os.getenv("VISION_ZONES_PATH") or DEFAULT_ZONES_PATH)


def load_zones_fail_closed(path: Optional[Path] = None) -> Optional[Dict[str, List[Zone]]]:
    """stream_id -> zones, or None when the zones file is absent/unreadable.

    None is a distinct state from {} on purpose: callers must treat it as
    "embedding forbidden everywhere", not "no zones, embed everything".
    Cached per path; the file is read once per process.
    """
    p = Path(path) if path is not None else zones_path()
    key = str(p)
    if key in _ZONES_CACHE:
        return _ZONES_CACHE[key]
    result: Optional[Dict[str, List[Zone]]]
    if not p.exists():
        logger.warning(f"[CROP] zones file missing path={p}; crop embeddings disabled (fail closed)")
        result = None
    else:
        try:
            result = load_zones(p)
        except Exception as exc:  # malformed yaml is a config bug, not a reason to embed the patio
            logger.warning(f"[CROP] zones file unreadable path={p} err={exc}; crop embeddings disabled")
            result = None
    _ZONES_CACHE[key] = result
    return result


def _norm_label(label: Any) -> str:
    return str(label or "").strip().lower()


def resolve_labels(request: Dict[str, Any], params: Dict[str, Any]) -> set[str]:
    raw = request.get("crop_embedding_labels")
    if not raw:
        raw = params.get("crop_embedding_labels") or list(DEFAULT_CROP_EMBEDDING_LABELS)
    if isinstance(raw, str):
        raw = [x for x in raw.split(",")]
    return {_norm_label(x) for x in raw if _norm_label(x)}


def _clamp_box(box: Sequence[float], width: int, height: int) -> List[float]:
    """Clip a box into the frame, keeping its bottom edge strictly inside.

    GroundingDINO boxes are not clipped, and the point-in-polygon test treats
    a point exactly on a polygon's bottom edge (y == 1.0) as outside every
    zone. A person standing close to the camera has y2 == height (or more),
    which used to escape the patio. Nudging the bottom-center just inside
    the frame puts it back in the zone it visibly stands in.
    """
    if len(box) != 4:
        return list(box)
    x1, y1, x2, y2 = (float(v) for v in box)
    eps_x, eps_y = width * 1e-6, height * 1e-6
    return [
        min(max(x1, 0.0), width - eps_x),
        min(max(y1, 0.0), height - eps_y),
        min(max(x2, 0.0), width - eps_x),
        min(max(y2, 0.0), height - eps_y),
    ]


def _crop_ref(frame_key: str, box: Sequence[float], model_id: str, embed_profile: str) -> str:
    seed = f"{frame_key}|{','.join(f'{float(v):.1f}' for v in box)}|{model_id}"
    return f"crop:{embed_profile}:{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"


def attach_crop_embeddings(
    objects: List[Dict[str, Any]],
    image: Image.Image,
    *,
    request: Dict[str, Any],
    params: Dict[str, Any],
    embed_fn: EmbedFn,
    zones_by_stream: Optional[Dict[str, List[Zone]]],
    model_id: str,
    embed_profile: str,
    min_score: float,
    thumb_fn: Optional[ThumbFn] = None,
    thumb_limiter: Optional[ThumbRateLimiter] = None,
    face_fn: Optional[FaceFn] = None,
    face_thumb_limiter: Optional[ThumbRateLimiter] = None,
    body_model_id: Optional[Any] = None,
    osnet_fn: Optional[EmbedFn] = None,
    osnet_model_id: Optional[str] = None,
    adaface_fn: Optional[Callable[[List[Image.Image]], List[Optional[Any]]]] = None,
    adaface_model_id: Optional[str] = None,
    full_crop_fn: Optional[Callable[[Image.Image, str], None]] = None,
    full_crop_streams: Sequence[str] = (),
    whereabouts: Optional[Whereabouts] = None,
) -> Dict[str, int]:
    """Mutates ``objects`` in place: sets ``zone`` on every tracked-label box and
    ``embedding``/``embedding_ref`` (and ``thumb_ref``, when ``thumb_fn`` is
    given) on the ones allowed to be embedded.

    Returns counters for the detect artifact (``crop_embeddings`` block) so a
    live check can see how many boxes were tracked, embedded, and withheld.
    """
    stats = {"tracked": 0, "embedded": 0, "withheld_no_embed_zone": 0, "withheld_other": 0, "thumbs": 0,
             "faces": 0, "face_thumbs": 0, "osnet": 0, "adaface": 0}
    labels = resolve_labels(request, params)
    stream_id = str(request.get("stream_id") or "").strip()
    width, height = image.width, image.height
    # Fail closed unless this camera has zones on file: an empty or drifted
    # stream_id must not turn into "no patio, embed everything".
    stream_zones: List[Zone] = []
    zones_known = zones_by_stream is not None and bool(stream_id) and stream_id in zones_by_stream
    if zones_known:
        stream_zones = list(zones_by_stream.get(stream_id) or [])
    max_n = int(params.get("crop_embedding_max_per_frame", DEFAULT_MAX_CROPS_PER_FRAME))
    min_side = float(params.get("crop_min_side_px", DEFAULT_MIN_SIDE_PX))
    frame_key = str(request.get("percept_sha256") or request.get("image_path") or request.get("frame_path") or "")

    to_embed: List[int] = []
    for i, obj in enumerate(objects):
        if _norm_label(obj.get("label")) not in labels:
            continue
        if float(obj.get("score", 0.0)) < min_score:
            continue
        stats["tracked"] += 1
        box = obj.get("box_xyxy") or []
        zone = zone_for_box(stream_zones, _clamp_box(box, width, height), width, height) if stream_zones else None
        obj["zone"] = zone.name if zone is not None else None
        touches_no_embed = zones_known and intersects_no_embed(
            stream_zones, _clamp_box(box, width, height), width, height)
        if not zones_known or zone is None or not may_embed(zone) or touches_no_embed:
            # Patio, outside every zone, or zones unknown for this camera: no
            # crop, no vector. Presence only.
            obj["embedding"] = None
            obj["embedding_ref"] = None
            obj["thumb_ref"] = None
            if (zone is not None and not may_embed(zone)) or touches_no_embed:
                stats["withheld_no_embed_zone"] += 1
            else:
                stats["withheld_other"] += 1
            continue
        if len(box) != 4:
            stats["withheld_other"] += 1
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        if (x2 - x1) < min_side or (y2 - y1) < min_side:
            stats["withheld_other"] += 1
            continue
        to_embed.append(i)

    # Highest-scoring boxes first when over the per-frame cap.
    if len(to_embed) > max_n:
        to_embed.sort(key=lambda i: float(objects[i].get("score", 0.0)), reverse=True)
        stats["withheld_other"] += len(to_embed) - max_n
        to_embed = to_embed[:max_n]
    if not to_embed:
        return stats

    crops: List[Image.Image] = []
    for i in to_embed:
        x1, y1, x2, y2 = (float(v) for v in objects[i]["box_xyxy"])
        left = max(0, int(np.floor(x1)))
        top = max(0, int(np.floor(y1)))
        right = min(width, int(np.ceil(x2)))
        bottom = min(height, int(np.ceil(y2)))
        crops.append(image.crop((left, top, right, bottom)))

    vecs = np.asarray(embed_fn(crops), dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] != len(to_embed):
        raise ValueError(f"crop embedder returned shape {vecs.shape} for {len(to_embed)} crops")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vecs = vecs / norms
    # A str, or a callable read now that the embedder has run (runner.py).
    if callable(body_model_id):
        body_model_id = body_model_id()

    # Thumbnails only on the router's triggered tier when the request names
    # its tier (a request with no tier -- e.g. a direct RPC -- is not gated).
    tier = str(request.get("dispatch_tier") or "").strip()
    thumb_allowed = not tier or tier == "triggered"

    keep_full = full_crop_fn is not None and stream_id in full_crop_streams

    for row, i in enumerate(to_embed):
        obj = objects[i]
        full = keep_full and _norm_label(obj.get("label")) == FULL_CROP_LABEL
        still = whereabouts.still_for(stream_id, obj["box_xyxy"]) if full and whereabouts is not None else 0.0
        room = whereabouts is None or whereabouts.under_daily_cap(stream_id)
        passing = full and room and still == 0.0      # new or moved: neither the tier nor the slot holds it back
        obj["embedding"] = [float(x) for x in vecs[row].tolist()]
        obj["embedding_ref"] = _crop_ref(frame_key, obj["box_xyxy"], model_id, embed_profile)
        obj["embedding_model_id"] = body_model_id
        stats["embedded"] += 1
        # Same crop the embedder saw -- the only pixels a thumbnail is ever
        # made from. A thumbnail failure costs the picture, not the vector.
        obj["thumb_ref"] = None
        if thumb_fn is not None and (passing or (thumb_allowed and (
                thumb_limiter is None or thumb_limiter.take(thumb_slot_key(stream_id, obj.get("label")))))):
            try:
                obj["thumb_ref"] = thumb_fn(crops[row])
            except Exception as exc:
                logger.warning(f"[CROP] thumbnail write failed: {exc}")
            if obj["thumb_ref"]:
                stats["thumbs"] += 1
                if full and room and still < STILL_FULL_SEC:
                    n = whereabouts.count_full(stream_id) if whereabouts is not None else 0
                    try:
                        full_crop_fn(crops[row], obj["thumb_ref"])
                        stats["full_crops"] = stats.get("full_crops", 0) + 1
                        # One line each, about 40 a day: a quiet day and a dead writer look different.
                        logger.info(f"[CROP] {stream_id}: full-size person crop {n} of at most {FULL_CROPS_PER_DAY}, "
                                    f"{crops[row].width}x{crops[row].height}")
                    except Exception as exc:
                        logger.warning(f"[CROP] full-size crop write failed: {exc}")

    if osnet_fn is not None:
        _attach_osnet(objects, to_embed, crops, osnet_fn=osnet_fn, model_id=osnet_model_id, stats=stats)

    if face_fn is not None and request.get("want_crop_faces") is True:
        _attach_faces(objects, to_embed, crops, request=request, params=params, face_fn=face_fn,
                      thumb_fn=thumb_fn if thumb_allowed else None, thumb_limiter=face_thumb_limiter,
                      stream_id=stream_id, stats=stats)
    if adaface_fn is not None and request.get("want_crop_faces") is True:
        _attach_adaface(objects, to_embed, crops, labels=resolve_face_labels(request, params),
                        adaface_fn=adaface_fn, model_id=adaface_model_id, stats=stats)
    return stats


def _attach_adaface(
    objects: List[Dict[str, Any]],
    embedded: List[int],
    crops: List[Image.Image],
    *,
    labels: set[str],
    adaface_fn: Callable[[List[Image.Image]], List[Optional[Any]]],
    model_id: Optional[str],
    stats: Dict[str, int],
) -> None:
    """Shadow AdaFace vector (app/adaface_shadow.AdafaceHit) on embedded crops of a face label.
    ``adaface_model_id`` is set on every crop the model looked at, face or not, so "no face" and "the model was off"
    are different rows. A face found only in the enlarged head carries that recipe's own id. A failure costs the vectors of this frame and nothing else. Its crops carry "failed:<model id>"."""
    rows = [row for row, i in enumerate(embedded) if _norm_label(objects[i].get("label")) in labels]
    for i in embedded:
        objects[i].update(dict.fromkeys(ADAFACE_KEYS))
    if not rows:
        return
    try:
        hits = adaface_fn([crops[row] for row in rows])
        if len(hits) != len(rows):
            raise ValueError(f"adaface returned {len(hits)} results for {len(rows)} crops")
    except Exception as exc:
        logger.warning(f"[CROP] AdaFace shadow vector failed, other vectors kept: {exc}")
        stats["adaface_error"] = 1
        for row in rows:                 # tried and failed: not "no face", and not "the model was off"
            objects[embedded[row]]["adaface_model_id"] = f"{ADAFACE_FAILED}{model_id}"
        return
    for row, hit in zip(rows, hits):
        objects[embedded[row]]["adaface_model_id"] = model_id
        if hit is None:
            continue
        objects[embedded[row]].update(
            adaface_model_id=hit.model_id, adaface_embedding=[float(x) for x in hit.vector],
            adaface_norm=round(float(hit.norm), 4), adaface_face_px=round(float(hit.face_px), 1),
            adaface_face_prob=round(float(hit.face_prob), 4))
        stats["adaface"] += 1


def _attach_osnet(
    objects: List[Dict[str, Any]],
    embedded: List[int],
    crops: List[Image.Image],
    *,
    osnet_fn: EmbedFn,
    model_id: Optional[str],
    stats: Dict[str, int],
) -> None:
    """Shadow OSNet vector on embedded person crops, one batched pass. A failure
    (or a malformed result) drops every OSNet vector of this frame and nothing else."""
    rows = [row for row, i in enumerate(embedded) if _norm_label(objects[i].get("label")) in OSNET_LABELS]
    for i in embedded:
        objects[i]["osnet_embedding"] = None
        objects[i]["osnet_model_id"] = None
    if not rows:
        return
    try:
        vecs = np.asarray(osnet_fn([crops[row] for row in rows]), dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(rows) or vecs.shape[1] != OSNET_DIM:
            raise ValueError(f"osnet returned shape {vecs.shape} for {len(rows)} crops (want {OSNET_DIM}-d)")
    except Exception as exc:
        logger.warning(f"[CROP] OSNet shadow vector failed, SigLIP vectors kept: {exc}")
        stats["osnet_error"] = 1
        return
    norms = np.linalg.norm(vecs, axis=1)
    for row, vec, n in zip(rows, vecs, norms):
        if not np.isfinite(n) or n <= 0:
            continue
        obj = objects[embedded[row]]
        obj["osnet_embedding"] = [float(x) for x in (vec / n).tolist()]
        obj["osnet_model_id"] = model_id
        stats["osnet"] += 1


def resolve_face_labels(request: Dict[str, Any], params: Dict[str, Any]) -> set[str]:
    raw = request.get("crop_face_labels") or params.get("crop_face_labels") or list(DEFAULT_CROP_FACE_LABELS)
    if isinstance(raw, str):
        raw = raw.split(",")
    return {_norm_label(x) for x in raw if _norm_label(x)}


def _attach_faces(
    objects: List[Dict[str, Any]],
    embedded: List[int],
    crops: List[Image.Image],
    *,
    request: Dict[str, Any],
    params: Dict[str, Any],
    face_fn: FaceFn,
    thumb_fn: Optional[ThumbFn],
    thumb_limiter: Optional[ThumbRateLimiter],
    stream_id: str,
    stats: Dict[str, int],
) -> None:
    """Face vector + face thumbnail on embedded crops of a face label. A face
    failure costs the face, never the crop vector or the detection."""
    labels = resolve_face_labels(request, params)
    rows = [row for row, i in enumerate(embedded) if _norm_label(objects[i].get("label")) in labels]
    for i in embedded:
        objects[i]["face_embedding"] = None
        objects[i]["face_score"] = None
        objects[i]["face_thumb_ref"] = None
    if not rows:
        return
    try:
        hits = face_fn([crops[row] for row in rows])
    except Exception as exc:
        logger.warning(f"[CROP] face embedding failed, crop vectors kept: {exc}")
        stats["face_error"] = 1
        return
    if len(hits) != len(rows):
        logger.warning(f"[CROP] face_fn returned {len(hits)} results for {len(rows)} crops; faces dropped")
        stats["face_error"] = 1
        return
    for row, hit in zip(rows, hits):
        if hit is None:
            continue
        vec, prob, face_img = hit
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        if v.size == 0 or n <= 0 or not np.isfinite(n):
            continue
        obj = objects[embedded[row]]
        obj["face_embedding"] = [float(x) for x in (v / n).tolist()]
        obj["face_score"] = round(float(prob), 4)
        stats["faces"] += 1
        if thumb_fn is not None and face_img is not None and (
                thumb_limiter is None or thumb_limiter.take(stream_id)):
            try:
                obj["face_thumb_ref"] = thumb_fn(face_img)
            except Exception as exc:
                logger.warning(f"[CROP] face thumbnail write failed: {exc}")
            if obj["face_thumb_ref"]:
                stats["face_thumbs"] += 1


def _face_crop_box(box: Sequence[float], width: int, height: int, pad: float = 0.25) -> tuple[int, int, int, int]:
    """The face box grown by ``pad`` on each side (hair, chin), clipped."""
    x1, y1, x2, y2 = (float(v) for v in box)
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (max(0, int(np.floor(x1 - dx))), max(0, int(np.floor(y1 - dy))),
            min(width, int(np.ceil(x2 + dx))), min(height, int(np.ceil(y2 + dy))))


def crop_faces(
    crops: List[Image.Image],
    *,
    mtcnn: Any,
    model: Any,
    device: str,
    min_prob: float,
    min_side_px: float = 40.0,
) -> List[Optional[FaceHit]]:
    """Per crop, the most confident face (MTCNN) at or above ``min_prob`` and
    at least ``min_side_px`` on its short side, embedded by InceptionResnetV1
    in one batched forward pass. Same detect + extract split as
    runner._run_identity_face. Returns (vector, probability, face crop) or
    None per crop."""
    import torch

    picked: List[Optional[tuple]] = []
    tensors = []
    for crop in crops:
        img = crop.convert("RGB")
        boxes, probs = mtcnn.detect(img)
        if boxes is None or probs is None or len(boxes) == 0:
            picked.append(None)
            continue
        best = max(range(len(probs)), key=lambda j: (probs[j] if probs[j] is not None else -1.0))
        prob = probs[best]
        box = [float(v) for v in boxes[best]]
        if prob is None or float(prob) < min_prob or min(box[2] - box[0], box[3] - box[1]) < min_side_px:
            picked.append(None)
            continue
        face = mtcnn.extract(img, np.asarray([box], dtype=np.float32), None)
        if face is None:
            picked.append(None)
            continue
        if face.dim() == 3:
            face = face.unsqueeze(0)
        tensors.append(face[:1])
        picked.append((float(prob), img.crop(_face_crop_box(box, img.width, img.height))))
    if not tensors:
        return [None for _ in crops]
    batch = torch.cat(tensors, dim=0)
    if device.startswith("cuda"):
        batch = batch.to(device=device, dtype=next(model.parameters()).dtype)
    with torch.inference_mode():
        vecs = model(batch).detach().float().cpu().numpy()
    out: List[Optional[FaceHit]] = []
    k = 0
    for item in picked:
        if item is None:
            out.append(None)
            continue
        out.append((vecs[k].tolist(), item[0], item[1]))
        k += 1
    return out
