"""Keep the frame behind an ``attention_worthy`` event: the walkway album hook.

Why (2026-12-31, walkway-album proj_4269e590371d): the shared ring under
``/mnt/telemetry/vision/frames`` holds each walkway frame for ~307 s (measured
2026-12-30: 614 frames, oldest-to-newest span; ~2 frames/s), and an
``attention_worthy`` row carries no image — its ``evidence_refs`` point at
``sighting:``/``individual:`` rows that store no bytes. An album my turns can
browse later therefore has to be written at the moment the event is decided.
Polling cannot do it: 307 s against ~1 turn/81 min is ~16x too sparse. So the
writer, which already bind-mounts the ring (``docker inspect orion-athena-sql-writer``),
copies the frame here at the moment the event is decided (queued at insert,
copied once that transaction commits), and the window stays ~0 s.

Dark by default (``VISION_ALBUM_ENABLED=false``, and no mount in the compose
file — Juniper adds the mount and the env block; an Orion-authored PR may not
edit a docker-compose file): when on it writes only under ``VISION_ALBUM_DIR``:

    <dir>/frames/<slug>-<YYYYMMDDTHHMMSSZ>.jpg
    <dir>/album.jsonl       one row per kept frame: index + dedupe key
    <dir>/album_prune.jsonl one row per frame the roll deleted (append-only)

The album directory must ALREADY exist. ``VISION_ALBUM_DIR`` is a bind mount the
operator adds; a writer that created the path itself would put every keep in its
own container layer — unreadable from outside, gone at the next rebuild — and log
each one as an ``album_kept`` success. So the hook declines with
``album_dir_absent`` instead of creating it, and creates only ``<dir>/frames``
under a directory that is really mounted.

The join is on the EVENT's own time, not the fire moment. The individuals loop
scores a sighting seconds after the frame was captured, so ``now`` (fire time)
is the wrong join key: it can land on a frame of an empty street and index it
under this event's narrative. ``event_at`` (the caller passes the sighting's
``ended_at``) is what the frame must match; ``tolerance_ms`` is a join-correctness
gate, not a presence gate — if the loop ran so late that the true frame has
already aged out of the ring, the join finds nothing and declines.

Album rule (README, Juniper 2026-12-29): an album of places and things, never a
person-following log. The guard declines a keep if ANY entity names a kind this
service already calls a person — ``vision_person_model.PEOPLE_KINDS`` for the
people, and ``vision_handoff.subject_kind()`` for the kinds that carry one on
them (a bicycle, a stroller). This module keeps no person list of its own; if
either mapping cannot be imported the keep is declined (fail-closed) rather
than guessed. A person's name cannot enter the album by construction: the
filename is built from the *kind* and the *individual id* tail, and
``Individual.label`` — Juniper's typed answer — is never read here, never put
in a filename, and never written to ``album.jsonl``. To find a keep later,
search the ``individual_id``: the label lives in the DB and can change, a name
in a filename cannot.

Write integrity follows ``app/vision_hourly_frames._save`` in shape — copy to
``.jpg.tmp``, gate, then ``os.replace`` — with one deliberate difference: that
sibling opens the copy with PIL because it needs luma stats. The album keeps
the ring's bytes unchanged, so its gate is structural and byte-for-byte: a JPEG
must carry its SOI marker and its EOI marker (a torn ``cv2.imwrite`` is a
truncated file, which has no EOI) and the copy's sha256 must equal the
source's. Frames younger than ``min_age_sec`` (measured against fire time) are
skipped outright for the same reason.

Growth rolls rather than freezes (Juniper 2026-12-31: "an album that freezes
instead of rolls"): a frame older than ``retention_days`` is deleted, and past
``max_frames`` the oldest keeps go first. Every deletion is appended to
``album_prune.jsonl``, so the index is honest about what is no longer on disk.

Live walkway ``attention_worthy`` rows almost always fire because the stay
was already rare, so the filename qualifier is expected to read ``dwell``
for nearly every keep. The ``individual_id`` tail and the frame stamp are
what make one keep findable from another.

Idempotent by ``event_id``: the index is read before writing, so a re-run, a
retried batch, or two writers never keep the same frame twice. A failure here
never fails the batch — the event row is the durable record; a kept frame is
the souvenir. The caller copies AFTER its transaction commits, so an album row
always has a committed ``vision_events`` row behind it: a batch that rolls back
keeps nothing. The ring holds ~307 s and the commit costs seconds, so waiting
for the commit cannot lose a keep. What the deferral does open is the other
hole, stated plainly: a crash between the commit and the copy leaves an event
with no keep, and it is not retried, because the insert is
``ON CONFLICT DO NOTHING``.

Cost, measured live 2026-12-31 on a real ring frame (654,507 bytes, machine at
load average 20.8): sha256 of the source 1.77 ms, copy 0.86 ms, sha256 of the
copy 1.73 ms — ~4.4 ms per keep, now after the insert transaction.

Ported from the standalone writer ``proj_4269e590371d/capture.py`` (tested
2026-12-30: join deltas 64 ms / 185 ms / 217 ms, dedupe-by-event_id verified).
NO frame has been kept by this hook yet. Pre-hook seeded rows written by
``capture.py`` carry no ``album_schema`` key and omit ``frame``, ``stream_id``,
``individual_id``, ``subject_kinds``, and ``fire_at``; readers of ``album.jsonl``
must treat those fields as optional whenever ``album_schema`` is absent or < 2.
``seen_event_ids`` reads only ``event_id``, so mixed v1/v2 indexes dedupe cleanly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger("sql-writer.vision_album")

RING_DIR = "/mnt/telemetry/vision/frames"
ALBUM_INDEX = "album.jsonl"
FRAMES_SUBDIR = "frames"
PRUNE_INDEX = "album_prune.jsonl"
ALBUM_SCHEMA = 2

# Code-level privacy allowlist: only outdoor streams may ever be copied into
# the album, regardless of VISION_ALBUM_STREAMS. Live ring inspection
# (2026-12-31) confirmed ``cam0_cam0_*`` frames exist alongside ``frame_*``, so
# filename shape alone does NOT protect indoor streams (cam0, carbon).
OUTDOOR_STREAMS: frozenset[str] = frozenset({"walkway", "doorbell"})

# Retina naming: <camera>_<stream>_<epochms>_<hex>.jpg (walkway_walkway_...).
# Indoor cameras (cam0, carbon) are barred by OUTDOOR_STREAMS above even when
# their files match this pattern.
FRAME_RE = re.compile(r"^(\d{10,16})_([0-9a-f]+)\.jpg$")
# An album keep: <slug>-<YYYYMMDDTHHMMSSZ>.jpg — the stamp is the frame's own time.
KEEP_RE = re.compile(r"^(.+)-(\d{8}T\d{6}Z)\.jpg$")

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


def iso(z: datetime) -> str:
    return z.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp(z: datetime) -> str:
    return z.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def as_utc(z: datetime) -> datetime:
    """Naive DB datetimes are UTC here; treat them as such rather than as local."""
    if z.tzinfo is None:
        return z.replace(tzinfo=timezone.utc)
    return z.astimezone(timezone.utc)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def is_person_subject(kind: str) -> bool:
    """Does THIS service already call ``kind`` a person? No second list lives here.

    ``vision_person_model.PEOPLE_KINDS`` is the service's own people tuple
    (person, man, woman, child, kid — wider than the album's original guard,
    which missed ``kid``); ``vision_handoff.subject_kind()`` is the service's
    own mapping that a bicycle or a stroller carries a person on it. Imported
    lazily so this module never grows its own privacy vocabulary, and an import
    failure means no keep (the caller logs ``album_capture_failed``).
    """
    from app.vision_handoff import subject_kind
    from app.vision_person_model import PEOPLE_KINDS

    k = (kind or "").strip().lower()
    return k in PEOPLE_KINDS or subject_kind(k) == "person"


def id_tail(individual_id: Optional[str]) -> str:
    """Last 6 chars of the individual id: findable, opaque, never a name."""
    if not individual_id:
        return ""
    tail = re.sub(r"[^0-9a-z]", "", str(individual_id).lower())
    return tail[-6:]


def _qualifier_from_components(components: Mapping[str, Optional[float]]) -> str:
    """Pick the most informative qualifier from real AttentionResult.components.

    Specific behavioural reasons (long dwell, unusual hour, first/rare sighting)
    win over ``unknown`` so unlabeled walkway sightings do not all collapse to
    ``<kind>-unseen``.
    """
    dwell = components.get("long_dwell")
    if dwell is not None and dwell >= 0.5:
        return "dwell"
    unusual = components.get("unusual_time")
    if unusual is not None and unusual >= 0.5:
        return "offhour"
    few = components.get("few_prior_sightings")
    if few is not None and few >= 1.0:
        return "first"
    if few is not None and few >= 0.5:
        return "rare"
    unknown = components.get("unknown")
    if unknown is not None and unknown >= 0.5:
        return "unseen"
    return "noted"


def slugify(
    entities: Sequence[str],
    narrative: str,
    individual_id: Optional[str] = None,
    components: Optional[Mapping[str, Optional[float]]] = None,
) -> str:
    """A short name for what I saw: the kind, what made it notable, and the
    individual id tail — never a hash of mine, never Juniper's label for it."""
    ents = [str(e).lower() for e in entities]
    n = (narrative or "").lower()
    thing = ents[0] if ents else ""
    if not thing:  # empty entities: name the noun the caption itself used
        for noun in ("car", "sedan", "truck", "vehicle", "van", "dog", "mail"):
            if noun in n:
                thing = noun
                break
    if not thing:
        thing = "scene"
    if components is not None:
        qualifier = _qualifier_from_components(components)
    else:
        qualifier = "noted"
        if "stayed" in n and "rare" in n:
            qualifier = "dwell"
        elif "time of day is unusual" in n:
            qualifier = "offhour"
        elif "never seen them before" in n:
            qualifier = "first"
        elif "seen them only" in n:
            qualifier = "rare"
        elif "do not have a name" in n or "no name" in n or "not have a name" in n:
            qualifier = "unseen"
        elif "stopped" in n or "parked" in n or "sitting" in n:
            qualifier = "stopped"
        elif "new" in n or "first" in n:
            qualifier = "new"
    parts = [thing, qualifier]
    tail = id_tail(individual_id)
    if tail:
        parts.append(tail)
    slug = re.sub(r"[^a-z0-9]+", "-", "-".join(parts)).strip("-")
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


def subject_of(kind: str) -> str:
    """The service's own subject word for a kind, recorded so a later read does
    not have to re-derive it. Falls back to the kind if the mapping is absent."""
    try:
        from app.vision_handoff import subject_kind

        return subject_kind(kind)
    except Exception:  # noqa: BLE001 — a bookkeeping field must not lose a keep
        return kind


def whole_jpeg(path: str) -> bool:
    """Is this a whole JPEG? A torn ``cv2.imwrite`` leaves a truncated file: no EOI."""
    try:
        size = os.path.getsize(path)
        if size < 128:
            return False
        with open(path, "rb") as fh:
            if fh.read(2) != JPEG_SOI:
                return False
            fh.seek(-2, os.SEEK_END)
            if fh.read(2) != JPEG_EOI:
                return False
    except OSError:
        return False
    return True


def save_frame_atomic(src: str, dest: str) -> str:
    """Copy a ring frame into the album the way the sibling does it: via ``.tmp``,
    gated, then ``os.replace``. Returns the source sha256; raises OSError if the
    gate fails (and leaves no partial file behind).

    The only directory this creates is ``<album>/frames`` — the album directory
    itself must already be mounted, which ``capture_event_frame`` checks first
    (``album_dir_absent``) so a missing mount can never look like a kept frame.
    """
    digest = sha256_file(src)
    tmp = f"{dest}.tmp"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    try:
        shutil.copy2(src, tmp)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    ok = whole_jpeg(tmp) and sha256_file(tmp) == digest
    if not ok:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise OSError(f"frame failed the integrity gate: {src}")
    os.replace(tmp, dest)
    return digest


def prune_album(frames_dir: str, now: datetime, max_frames: int, retention_days: float) -> List[Tuple[str, str]]:
    """Roll the album: drop frames past ``retention_days``, then the oldest past
    ``max_frames``. Returns [(name, reason)]; each deletion is logged to
    ``album_prune.jsonl`` so the index says what is no longer on disk. Only
    ``<album>/frames/*.jpg`` with a parsable keep-stamp is ever touched."""
    removed: List[Tuple[str, str]] = []
    entries: List[Tuple[str, datetime]] = []
    try:
        for e in os.scandir(frames_dir):
            if not e.is_file(follow_symlinks=False) or not e.name.endswith(".jpg"):
                continue
            m = KEEP_RE.match(e.name)
            if not m:
                continue  # not ours (a hand-copied file, a foreign name): leave it
            try:
                at = datetime.strptime(m.group(2), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            entries.append((e.path, at))
    except OSError:
        return removed

    entries.sort(key=lambda x: (x[1], x[0]))  # every entry has a parsable stamp
    if retention_days > 0:
        cutoff = as_utc(now) - timedelta(days=float(retention_days))
        kept: List[Tuple[str, datetime]] = []
        for path, at in entries:
            if at < cutoff:
                try:
                    os.remove(path)
                    removed.append((os.path.basename(path), "retention"))
                except OSError as exc:
                    logger.warning("album_prune_failed path=%s error=%s", path, exc)
                    kept.append((path, at))
            else:
                kept.append((path, at))
        entries = kept
    if max_frames > 0 and len(entries) > max_frames:
        for path, at in entries[: len(entries) - max_frames]:
            try:
                os.remove(path)
                removed.append((os.path.basename(path), "cap"))
            except OSError as exc:
                logger.warning("album_prune_failed path=%s error=%s", path, exc)
    if removed:
        try:
            with open(os.path.join(os.path.dirname(frames_dir.rstrip("/")), PRUNE_INDEX), "a",
                      encoding="utf-8") as fh:
                for name, reason in removed:
                    fh.write(json.dumps({"album_schema": ALBUM_SCHEMA, "frame": name, "reason": reason,
                                         "pruned_at": iso(now)}) + "\n")
        except OSError as exc:
            logger.warning("album_prune_index_unwritable error=%s", exc)
        logger.info("album_pruned count=%s dir=%s", len(removed), frames_dir)
    return removed


def capture_event_frame(
    *,
    album_dir: str,
    stream_id: str,
    event_id: str,
    event_type: str,
    narrative: str,
    entities: Iterable[str],
    ring_dir: Optional[str] = None,
    event_at: Optional[datetime] = None,
    individual_id: Optional[str] = None,
    components: Optional[Mapping[str, Optional[float]]] = None,
    confidence: Optional[float] = None,
    salience: Optional[float] = None,
    evidence_refs: Iterable[str] = (),
    tolerance_ms: int = 3000,
    max_frames: int = 0,
    retention_days: float = 14.0,
    min_age_sec: float = 2.0,
    now: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """Copy the ring frame behind one fired event into the album; index it.

    ``event_at`` is the sighting's own time and is what the frame is joined
    against; ``now`` is the fire moment, used only for the frame's minimum age
    and for the bookkeeping stamps. Returns the kept row, or None with a log
    line saying why nothing was kept (declined / already kept / album directory
    not mounted / frame gone / ring unreadable / integrity gate). Never raises
    for a normal miss; the caller keeps the batch safe regardless.
    """
    stream_norm = (stream_id or "").strip().lower()
    if stream_norm not in OUTDOOR_STREAMS:
        logger.info("album_declined_non_outdoor_stream event=%s stream=%s", event_id, stream_id)
        return None

    now = as_utc(now or datetime.now(timezone.utc))
    want = as_utc(event_at) if event_at is not None else now
    ents = [str(e) for e in entities]
    ents_l = [e.strip().lower() for e in ents]

    if any(is_person_subject(e) for e in ents_l):
        logger.info("album_declined_person_subject event=%s entities=%s", event_id, ents_l)
        return None

    album_path = os.path.join(album_dir, ALBUM_INDEX)
    frames_dir = os.path.join(album_dir, FRAMES_SUBDIR)
    if not os.path.isdir(album_dir):
        # The flag is on but the mount is not: album_dir was never created by
        # the operator. Creating it here would write keeps into whatever layer
        # the writer can see — invisible to every reader outside the container
        # (and, at the live default, to no album at all) — and then log them as
        # album_kept. Refuse loudly instead; save_frame_atomic still creates the
        # frames subdir under a directory the operator did mount.
        logger.warning("album_dir_absent event=%s album_dir=%s "
                       "(flag is on, mount is not — not creating it)", event_id, album_dir)
        return None
    if event_id in seen_event_ids(album_path):
        return None  # idempotent: already kept

    ring = ring_dir if ring_dir is not None else RING_DIR
    want_ms = int(want.timestamp() * 1000)
    mature_ms = int(now.timestamp() * 1000) - int(min_age_sec * 1000)
    frames = [(ms, p) for ms, p in ring_frames(ring, frame_prefix(stream_norm)) if ms <= mature_ms]
    hit = nearest(frames, want_ms, int(tolerance_ms))
    if hit is None:
        logger.warning("album_frame_gone event=%s ring=%s event_at=%s tol_ms=%s",
                       event_id, ring, iso(want), tolerance_ms)
        return None

    src = hit[1]
    frame_at = datetime.fromtimestamp(hit[0] / 1000.0, timezone.utc)
    name = f"{slugify(ents_l, narrative, individual_id, components=components)}-{stamp(frame_at)}.jpg"
    dest = os.path.join(frames_dir, name)
    try:
        digest = save_frame_atomic(src, dest)
    except OSError as exc:
        logger.warning("album_copy_failed event=%s src=%s error=%s", event_id, src, exc)
        return None

    row = {
        "album_schema": ALBUM_SCHEMA,
        "event_id": event_id,
        "event_type": event_type,
        "stream_id": stream_norm,
        "individual_id": individual_id,
        "narrative": narrative,
        "entities": ents,
        "subject_kinds": [subject_of(e) for e in ents_l],
        "confidence": confidence,
        "salience": salience,
        "evidence_refs": list(evidence_refs),
        "source": src,
        "frame": os.path.join(FRAMES_SUBDIR, name),
        "sha256": digest,
        "frame_at": iso(frame_at),
        "event_at": iso(want),
        "delta_ms": abs(hit[0] - want_ms),
        "fire_at": iso(now),
        "kept_at": iso(now),
    }
    if components is not None:
        row["attention_components"] = dict(components)
    try:
        with open(album_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:  # the bytes are kept; the index row is what failed
        logger.warning("album_index_unwritable event=%s name=%s error=%s", event_id, name, exc)
        return row
    prune_album(frames_dir, now, int(max_frames), float(retention_days))
    logger.info("album_kept event=%s name=%s delta_ms=%s", event_id, name, row["delta_ms"])
    return row
