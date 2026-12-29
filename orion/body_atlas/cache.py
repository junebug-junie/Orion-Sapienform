"""Write half of the body lens cache: a structure-only copy of the live carried body for Hub's Body tab.

Design: ``docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`` (PR #5952).
Lives at ``$ORION_DIG_HOME/body_lens/atlas_latest.json`` (never under ``self/``).

This module opens two self ledgers, ``reminiscence_body.jsonl`` and ``organ_ids.jsonl``, and copies ids, members and
statuses out of them. So it counts as a ledger module in ``tests/test_organ_names_partition.py``: only the atlas, dig
and the durable-runs ticker may import it. Hub reads with ``cache_read.py``.

- Organ names are stripped. Capacities keep who holds which job and the open gap ids, no text.
- A failed rebuild writes an ``unread`` receipt and keeps the last good body.
- A ledger that cannot be read sets ``history_status``. It never reads as "no history".
- Every write, good or failed, adds one line to ``publishes.jsonl`` beside the cache, so Orion can see when their
  body map was published and what was in it.
"""
from __future__ import annotations

import fcntl
import gzip
import json
import logging
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, NamedTuple

from orion.body_atlas.cache_read import (
    ARCHIVE_KEEP_DAYS,
    PUBLISH_LOG_FILENAME,
    _DAY_RE,
    archive_days,
    archive_dir,
    BodyLensCacheV1,
    CachedCapacitiesV1,
    CachedGapV1,
    CachedRoleV1,
    CachedSnapshotV1,
    CachedStaleV1,
    CachedWordsV1,
    default_cache_path,
    models_stamp,
    read_cache,
    read_cache_why,
)
from orion.body_atlas.capacities import (
    CapacityClaimV1,
    CapacityReadingV1,
    CapacityV1,
    attach_ledgers,
    read_capacities,
)
from orion.body_atlas.claims import ClaimError, load_confirmed, load_ledger, recheck
from orion.body_atlas.lenses import moment_id_space, strip_snapshot_names
from orion.body_atlas.model import BodyAtlasV1
from orion.body_atlas.names import apply_names, load as load_organ_names
from orion.body_atlas.organ_ids import LEDGER_FILE as ORGAN_IDS_FILE
from orion.body_atlas.organ_ids import OrganIdV1, load as load_organ_ids
from orion.body_atlas.portrait import PortraitLineV1, read_portrait
from orion.body_atlas.reminiscence import BODY_FILE as REMINISCENCE_BODY_FILE
from orion.body_atlas.reminiscence import BodySnapshotV1, load_bodies

log = logging.getLogger("orion.body_atlas.cache")
SNAPSHOT_LIMIT = 60


class HistoryRead(NamedTuple):
    snapshots: list[BodySnapshotV1]
    organ_ids: list[OrganIdV1]
    status: Literal["read", "partial", "unread"]
    detail: str


def _cannot_open(path: Path) -> str:
    """Why the file cannot be opened, or "". ``organ_ids.load`` answers a missing or refused file with an empty list,
    which would label every past day ``member_hash``; so ask first."""
    try:
        with path.open("rb"):
            return ""
    except FileNotFoundError:
        return f"{path.name} is missing"
    except OSError as exc:
        return f"{path.name} could not be opened ({type(exc).__name__})"


def read_history(self_dir: Path | None, *, expect_organs: bool = False) -> HistoryRead:
    """The daily body snapshots and the organ-id ledger, or why the past cannot be read."""
    if self_dir is None:
        return HistoryRead([], [], "unread", "no ledger directory was given")
    body_path, ids_path = self_dir / REMINISCENCE_BODY_FILE, self_dir / ORGAN_IDS_FILE
    for path in (body_path, ids_path):
        why = _cannot_open(path)
        if why:
            return HistoryRead([], [], "unread", why)
    try:
        snaps, bad_snaps = load_bodies(body_path)
        records, bad_ids = load_organ_ids(ids_path)
    except (OSError, UnicodeDecodeError) as exc:
        return HistoryRead([], [], "unread", f"a ledger read failed ({type(exc).__name__})")
    if not records and (snaps or bad_ids or expect_organs):
        msg = (f"{ORGAN_IDS_FILE} has no readable line ({bad_ids} unreadable)"
               if bad_ids else f"{ORGAN_IDS_FILE} is empty (0 records)")
        return HistoryRead([], [], "unread", msg)
    if bad_snaps and not snaps:
        return HistoryRead([], [], "unread", f"{REMINISCENCE_BODY_FILE} has no readable line ({bad_snaps} unreadable)")
    if not snaps and expect_organs:
        return HistoryRead([], records, "unread", f"{REMINISCENCE_BODY_FILE} is empty (0 snapshots)")
    if bad_snaps or bad_ids:
        return HistoryRead(snaps, records, "partial",
                           f"unreadable lines skipped: {bad_snaps} snapshot, {bad_ids} organ-id")
    return HistoryRead(snaps, records, "read", "")


def live_id_space(atlas: BodyAtlasV1, records: list[OrganIdV1]) -> Literal["carried", "member_hash"]:
    """``carried`` when the ledger knows at least one of the live organs' ids. One organ it does not know is a new organ;
    when it knows none, the ids are plain member hashes and must not be joined to a carried day."""
    multi = {o.organ_id for o in atlas.organs if len(o.members) > 1}
    return "carried" if not multi or multi & {r.organ_id for r in records} else "member_hash"


SOURCE_DETAIL_CAP = 160


def _strip_atlas_names(atlas: BodyAtlasV1) -> BodyAtlasV1:
    organs = [o.model_copy(update={"name": None, "named_by": None}) for o in atlas.organs]
    reads = [
        r.model_copy(update={"detail": " ".join(r.detail.split())[:SOURCE_DETAIL_CAP]})
        for r in atlas.sources.reads
    ]
    sources = atlas.sources.model_copy(update={"reads": reads})
    return atlas.model_copy(update={"organs": organs, "sources": sources})


def strip_capacities(reading: CapacityReadingV1) -> CachedCapacitiesV1:
    roles: list[CachedRoleV1] = []
    seen: set[tuple[str, str]] = set()
    for r in (*reading.roles, *reading.confirmed, *reading.claimed):
        key = (r.part_id, r.role)
        if key not in seen:
            seen.add(key)
            roles.append(CachedRoleV1(part_id=r.part_id, role=r.role, strength=r.strength))
    return CachedCapacitiesV1(
        atlas_as_of=reading.atlas_as_of,
        rules_version=reading.rules_version,
        roles=roles,
        gaps=[CachedGapV1(gap_id=g.gap_id, job=g.job) for g in reading.gaps],
    )


def read_words(
    atlas: BodyAtlasV1,
    self_dir: Path | None,
    *,
    now_root: Path | None = None,
) -> tuple[CachedWordsV1, CapacityReadingV1 | None]:
    """Patch 4: read Orion's organ names, capacity sentences, portrait lines, and STALE checks from ``self_dir``.

    Never copies ``because``, ``notes``, reminiscence hops, field notes, or review briefs.
    """
    if self_dir is None or not self_dir.is_dir():
        return CachedWordsV1(ledgers_status="unread", ledgers_detail="ledger directory missing"), None

    root = now_root or Path(os.environ.get("ORION_DIG_NOW_ROOT") or "/mnt/scripts/Orion-Sapienform")
    names_file = self_dir / "organ_names.jsonl"
    claims_file = self_dir / "capacity_claims.jsonl"
    caps_file = self_dir / "capacities.jsonl"
    portrait_file = self_dir / "portrait.jsonl"

    present = [p for p in (names_file, claims_file, caps_file, portrait_file) if p.is_file()]
    if not present:
        return CachedWordsV1(ledgers_status="unread", ledgers_detail="no word ledger present in self_dir"), None

    bad_total = 0
    errors: list[str] = []
    name_recs = []
    if names_file.is_file():
        try:
            name_recs, bad_n = load_organ_names(names_file)
            bad_total += bad_n
        except OSError as exc:
            errors.append(f"organ_names.jsonl ({type(exc).__name__})")

    named_atlas = apply_names(atlas, name_recs) if name_recs else atlas
    organ_names = {o.organ_id: o.name for o in named_atlas.organs if len(o.members) > 1 and o.name}
    organ_named_by = {o.organ_id: o.named_by for o in named_atlas.organs if len(o.members) > 1 and o.name and o.named_by}

    try:
        vsm = load_confirmed(root) if root.is_dir() else None
    except ClaimError:
        vsm = None
    reading = read_capacities(named_atlas, vsm=vsm)

    claim_recs: list[CapacityClaimV1] = []
    written_caps: list[CapacityV1] = []
    portrait_recs: list[PortraitLineV1] = []
    for path, model, dest in (
        (claims_file, CapacityClaimV1, claim_recs),
        (caps_file, CapacityV1, written_caps),
        (portrait_file, PortraitLineV1, portrait_recs),
    ):
        if not path.is_file():
            continue
        try:
            recs, bad_n = load_ledger(path, model)
            dest.extend(recs)
            bad_total += bad_n
        except OSError as exc:
            errors.append(f"{path.name} ({type(exc).__name__})")

    full_reading = attach_ledgers(
        reading, named_atlas, vsm, claim_recs, written_caps,
        recheck=recheck(reading, named_atlas, root),
    )

    cap_sentences: dict[str, str] = {}
    cap_status: dict[str, Literal["written", "stale", "not written", "gap"]] = {}
    stale: list[CachedStaleV1] = []
    for cv in full_reading.capacities:
        cap_status[cv.cap_id] = cv.status
        if cv.sentence:
            cap_sentences[cv.cap_id] = cv.sentence
        if cv.status == "stale":
            stale.append(CachedStaleV1(id=cv.cap_id, failed=cv.text[:200]))

    portrait_lines: dict[str, str] = {}
    portrait_status: dict[str, Literal["holds", "stale", "not written", "cannot be checked"]] = {}
    if portrait_recs:
        pv = read_portrait(named_atlas, full_reading, portrait_recs, root=root, watts="body_lens cache skips watts")
        portrait_status["whole"] = pv.whole.line
        if pv.whole.sentence:
            portrait_lines["whole"] = pv.whole.sentence
        if pv.whole.line == "stale":
            stale.append(CachedStaleV1(id="whole", failed="; ".join(pv.whole.failed[:3])[:200] or "stale"))
        for mv in pv.machines:
            hid = f"host:{mv.name}"
            portrait_status[hid] = mv.line
            if mv.sentence:
                portrait_lines[hid] = mv.sentence
            if mv.line == "stale":
                stale.append(CachedStaleV1(id=hid, failed="; ".join(mv.failed[:3])[:200] or "stale"))

    status: Literal["read", "partial", "unread"] = "partial" if (bad_total or errors) else "read"
    detail_parts = []
    if bad_total:
        detail_parts.append(f"{bad_total} unreadable line(s) skipped")
    if errors:
        detail_parts.append("could not open: " + ", ".join(errors))
    return CachedWordsV1(
        organ_names=organ_names,
        organ_named_by=organ_named_by,
        capacity_sentences=cap_sentences,
        capacity_status=cap_status,
        portrait_lines=portrait_lines,
        portrait_status=portrait_status,
        stale=stale,
        ledgers_status=status,
        ledgers_detail="; ".join(detail_parts),
    ), full_reading


def _clean_snapshots(snaps: list[BodySnapshotV1], records: list[OrganIdV1]) -> list[CachedSnapshotV1]:
    out = []
    for raw in snaps[-SNAPSHOT_LIMIT:]:
        clean = strip_snapshot_names(raw)
        out.append(CachedSnapshotV1(
            episode=clean.episode,
            taken_at=clean.taken_at,
            atlas_as_of=clean.atlas_as_of,
            id_space=moment_id_space(clean, records),
            parts=dict(clean.parts),
            organs=[{"organ_id": o.organ_id, "members": list(o.members)} for o in clean.organs],
        ))
    return out


@contextmanager
def _cache_lock(target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / f".{target.stem}.lock"
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".atlas_latest.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _append_publish_log(
    target: Path,
    cache: BodyLensCacheV1,
    writer: str,
    *,
    byte_count: int,
    kept_existing: bool = False,
    archived_day: str = "",
) -> None:
    line = {
        "written_at": cache.written_at,
        "writer": writer,
        "status": cache.status,
        "detail": cache.detail,
        "atlas_as_of": cache.atlas_as_of,
        "parts": len(cache.atlas.parts) if cache.atlas else 0,
        "flows": len(cache.atlas.flows) if cache.atlas else 0,
        "organs": len(cache.atlas.organs) if cache.atlas else 0,
        "snapshots": len(cache.snapshots),
        "snapshots_total": max(len(cache.snapshots), cache.snapshots_total),
        "history_status": cache.history_status,
        "history_detail": cache.history_detail,
        "words_status": cache.words.ledgers_status if cache.words else "off",
        "bytes": byte_count,
        "writer_models": cache.writer_models,
        "kept_existing": kept_existing,
        "archived_day": archived_day,
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with (target.parent / PUBLISH_LOG_FILENAME).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
    except OSError as exc:
        log.warning("body_lens_publish_not_logged status=%s err=%s", cache.status, exc)


def _archive_day(target: Path, cache: BodyLensCacheV1) -> str:
    """Keep the carried live atlas of this atlas's UTC day (the last good one of that day wins), and drop days past
    ``ARCHIVE_KEEP_DAYS``. Returns the day kept, or "" when nothing was (a failed refresh, or a write error).
    Call with the lock held. A failure here never fails the publish."""
    if cache.status != "ok" or cache.atlas is None or not cache.atlas_as_of:
        return ""
    day = cache.atlas_as_of[:10]
    if not _DAY_RE.fullmatch(day):
        return ""
    folder = archive_dir(target)
    tmp_name: str | None = None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        # The reminiscence snapshots already live in the ledger; the archive keeps only structure + flows (no words).
        payload = gzip.compress(cache.model_copy(update={"snapshots": [], "snapshots_total": 0, "words": None})
                                .model_dump_json().encode("utf-8"), compresslevel=6)
        fd, tmp_name = tempfile.mkstemp(prefix=".day.", suffix=".tmp", dir=str(folder))
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, folder / f"{day}.json.gz")
        tmp_name = None
        for old in archive_days(target)[:-ARCHIVE_KEEP_DAYS]:
            (folder / f"{old}.json.gz").unlink(missing_ok=True)
    except OSError as exc:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        log.warning("body_lens_archive_failed day=%s err=%s", day, exc)
        return ""
    return day


def _publish(target: Path, cache: BodyLensCacheV1, writer: str) -> None:
    """Swap the file in, then record it. Call with the lock held."""
    payload = cache.model_dump_json()
    _atomic_write_json(target, payload)
    kept = _archive_day(target, cache)
    _append_publish_log(target, cache, writer, byte_count=len(payload.encode("utf-8")), kept_existing=False,
                        archived_day=kept)


def last_publish(cache_dir: Path) -> dict | None:
    """The newest line of ``publishes.jsonl``, or None."""
    try:
        lines = (cache_dir / PUBLISH_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
        got = json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None
    return got if isinstance(got, dict) else None


def write_cache(
    atlas: BodyAtlasV1,
    path: Path | None = None,
    *,
    self_dir: Path | None = None,
    capacities: CapacityReadingV1 | None = None,
    snapshots: list[BodySnapshotV1] | None = None,
    organ_id_records: list[OrganIdV1] | None = None,
    now: datetime | None = None,
    writer: str = "unnamed",
    include_words: bool = False,
    now_root: Path | None = None,
) -> BodyLensCacheV1:
    """Atomically write the carried atlas cache.

    ``atlas`` and ``capacities`` always stay structure-only (no names, no sentences). When ``include_words=True``
    (Patch 4), Orion's checked organ names, capacity sentences, portrait lines, and STALE checks are read from
    ``self_dir`` into ``cache.words`` (guarded by ``tests/test_organ_names_partition.py``).
    """
    target = path or default_cache_path()
    clean_atlas = _strip_atlas_names(atlas)
    ts = (now or datetime.now(timezone.utc)).isoformat()

    resolved_self = self_dir
    if resolved_self is None and snapshots is None:
        env_self = os.environ.get("REMINISCENCE_LEDGER_DIR")
        resolved_self = Path(env_self) if env_self else Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "self"

    words: CachedWordsV1 | None = None
    full_reading: CapacityReadingV1 | None = None
    if include_words:
        words, full_reading = read_words(clean_atlas, resolved_self, now_root=now_root)
    reading = capacities or full_reading or read_capacities(clean_atlas)

    if snapshots is not None:
        history = HistoryRead(snapshots, list(organ_id_records or []), "read", "")
    else:
        has_multi_organs = any(len(o.members) > 1 for o in clean_atlas.organs)
        history = read_history(resolved_self, expect_organs=has_multi_organs)
    if history.status == "unread":
        log.warning("body_lens_history_unread detail=%s", history.detail)

    clean_snaps = _clean_snapshots(history.snapshots, history.organ_ids)
    cache = BodyLensCacheV1(
        writer_models=models_stamp(),
        written_at=ts,
        status="ok",
        atlas_as_of=clean_atlas.as_of,
        # With no ledger there is nothing to check the ids against, and no snapshot to join them to.
        id_space=live_id_space(clean_atlas, history.organ_ids) if history.organ_ids else "carried",
        atlas=clean_atlas,
        capacities=strip_capacities(reading),
        words=words,
        snapshots=clean_snaps,
        snapshots_total=len(history.snapshots),
        history_status=history.status,
        history_detail=history.detail,
    )
    with _cache_lock(target):
        _publish(target, cache, writer)
    return cache


def write_unread_receipt(
    detail: str,
    path: Path | None = None,
    *,
    now: datetime | None = None,
    writer: str = "unnamed",
) -> BodyLensCacheV1:
    """Record a failed rebuild receipt without blanking a prior body on disk.

    - If a readable prior cache with an atlas exists, preserve its atlas/snapshots under ``status="unread"``.
    - If a file already exists on disk but fails validation (for example, written by an older build with different
      models), leave that file untouched so an older Hub can keep drawing it and a newer Hub keeps naming the
      version mismatch instead of seeing an empty atlas. Still log the failed tick in ``publishes.jsonl``.
    - If no prior file exists (or its atlas was already None), write an unread-only receipt.
    """
    target = path or default_cache_path()
    ts = (now or datetime.now(timezone.utc)).isoformat()
    with _cache_lock(target):
        got = read_cache_why(target)
        existing = got.cache
        if existing is not None and existing.atlas is not None:
            receipt = existing.model_copy(update={
                "written_at": ts,
                "status": "unread",
                "detail": detail[:300],
                "writer_models": models_stamp(),  # this code is what writes the file now
            })
            _publish(target, receipt, writer)
            return receipt
        if existing is None and target.exists():
            kept_detail = f"{detail[:200]} (existing file left untouched: {got.why[:120]})"[:300]
            receipt = BodyLensCacheV1(
                writer_models=models_stamp(),
                written_at=ts,
                status="unread",
                detail=kept_detail,
                history_status="unread",
                history_detail=got.why[:200],
            )
            try:
                byte_count = target.stat().st_size
            except OSError:
                byte_count = 0
            _append_publish_log(target, receipt, writer, byte_count=byte_count, kept_existing=True)
            return receipt
        receipt = BodyLensCacheV1(
            writer_models=models_stamp(), written_at=ts, status="unread", detail=detail[:300],
            history_status="unread", history_detail="no body was read",
        )
        _publish(target, receipt, writer)
    return receipt
