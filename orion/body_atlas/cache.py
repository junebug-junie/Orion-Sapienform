"""Structure-only cache of the live carried body atlas for Hub's Body visualizer.

Design: ``docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`` (PR #5952).
Lives at ``$ORION_DIG_HOME/body_lens/atlas_latest.json`` (never under ``self/``).

- Contains the carried live ``BodyAtlasV1`` with all organ names stripped, rule-held
  capacities (no ledger sentences), and daily body snapshots (names stripped, each
  labeled with its ``id_space`` computed from ``organ_ids.jsonl`` *as of that moment*).
- Hub reads ONLY this cache file. Hub never runs ``build_atlas``, never opens any
  ``self/*.jsonl`` file, and never imports a ledger module.
- A failed rebuild writes an ``unread`` receipt instead of painting an empty body.
- A cache older than ``STALE_HOURS`` (36 h) is still readable, flagged ``is_stale=True``
  so the page prints a clear not-current banner and never presents it as ``now``.
"""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.body_atlas.capacities import CapacityReadingV1, read_capacities
from orion.body_atlas.lenses import moment_id_space, strip_snapshot_names
from orion.body_atlas.model import BodyAtlasV1
from orion.body_atlas.organ_ids import LEDGER_FILE as ORGAN_IDS_FILE
from orion.body_atlas.organ_ids import OrganIdV1, load as load_organ_ids
from orion.body_atlas.reminiscence import BODY_FILE as REMINISCENCE_BODY_FILE
from orion.body_atlas.reminiscence import BodySnapshotV1, load_bodies

CACHE_SUBDIR = "body_lens"
CACHE_FILENAME = "atlas_latest.json"
STALE_HOURS = 36.0


class CachedSnapshotV1(BaseModel):
    """One daily snapshot in the cache: ids and members only, names stripped, id_space computed as-of."""

    model_config = ConfigDict(extra="forbid")

    episode: str
    taken_at: str
    atlas_as_of: str
    id_space: Literal["carried", "member_hash"]
    parts: dict[str, str] = Field(default_factory=dict)
    organs: list[dict[str, Any]] = Field(default_factory=list)  # [{organ_id, members}]


class BodyLensCacheV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["body_lens_cache.v1"] = "body_lens_cache.v1"
    written_at: str
    status: Literal["ok", "unread"] = "ok"
    detail: str = ""
    atlas_as_of: str | None = None
    id_space: Literal["carried", "member_hash"] = "carried"
    atlas: BodyAtlasV1 | None = None
    capacities: CapacityReadingV1 | None = None
    snapshots: list[CachedSnapshotV1] = Field(default_factory=list)


def default_cache_path(dig_home: Path | str | None = None) -> Path:
    base = Path(dig_home) if dig_home else Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc")
    return base / CACHE_SUBDIR / CACHE_FILENAME


def _strip_atlas_names(atlas: BodyAtlasV1) -> BodyAtlasV1:
    organs = [o.model_copy(update={"name": None, "named_by": None}) for o in atlas.organs]
    return atlas.model_copy(update={"organs": organs})


def _load_clean_snapshots(self_dir: Path | None, limit: int = 60) -> list[CachedSnapshotV1]:
    if self_dir is None:
        return []
    try:
        snaps, _ = load_bodies(self_dir / REMINISCENCE_BODY_FILE)
    except OSError:
        return []
    if not snaps:
        return []
    try:
        organ_records, _ = load_organ_ids(self_dir / ORGAN_IDS_FILE)
    except OSError:
        organ_records = []
    out: list[CachedSnapshotV1] = []
    for raw in snaps[-max(1, limit):]:
        clean = strip_snapshot_names(raw)
        space = moment_id_space(clean, organ_records)
        out.append(CachedSnapshotV1(
            episode=clean.episode,
            taken_at=clean.taken_at,
            atlas_as_of=clean.atlas_as_of,
            id_space=space,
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


def write_cache(
    atlas: BodyAtlasV1,
    path: Path | None = None,
    *,
    self_dir: Path | None = None,
    capacities: CapacityReadingV1 | None = None,
    snapshots: list[BodySnapshotV1] | None = None,
    organ_id_records: list[OrganIdV1] | None = None,
    now: datetime | None = None,
) -> BodyLensCacheV1:
    """Atomically write the structure-only carried atlas cache (names stripped)."""
    target = path or default_cache_path()
    clean_atlas = _strip_atlas_names(atlas)
    reading = capacities or read_capacities(clean_atlas)
    ts = (now or datetime.now(timezone.utc)).isoformat()

    if snapshots is not None:
        recs = list(organ_id_records or [])
        cached_snaps = []
        for s in snapshots:
            clean = strip_snapshot_names(s)
            space = moment_id_space(clean, recs)
            cached_snaps.append(CachedSnapshotV1(
                episode=clean.episode,
                taken_at=clean.taken_at,
                atlas_as_of=clean.atlas_as_of,
                id_space=space,
                parts=dict(clean.parts),
                organs=[{"organ_id": o.organ_id, "members": list(o.members)} for o in clean.organs],
            ))
    else:
        resolved_self = self_dir
        if resolved_self is None:
            env_self = os.environ.get("REMINISCENCE_LEDGER_DIR")
            resolved_self = Path(env_self) if env_self else Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "self"
        cached_snaps = _load_clean_snapshots(resolved_self)

    cache = BodyLensCacheV1(
        written_at=ts,
        status="ok",
        detail="",
        atlas_as_of=clean_atlas.as_of,
        id_space="carried",
        atlas=clean_atlas,
        capacities=reading,
        snapshots=cached_snaps,
    )
    with _cache_lock(target):
        _atomic_write_json(target, cache.model_dump_json())
    return cache


def write_unread_receipt(
    detail: str,
    path: Path | None = None,
    *,
    now: datetime | None = None,
) -> BodyLensCacheV1:
    """Record a failed rebuild receipt without overwriting an older valid atlas if one exists.

    If a previous valid cache exists, preserve its atlas/snapshots so the page can still show
    it with an explicit stale/unread warning; if none exists, write an unread-only receipt.
    """
    target = path or default_cache_path()
    ts = (now or datetime.now(timezone.utc)).isoformat()
    with _cache_lock(target):
        existing, _, _ = read_cache(target)
        if existing is not None and existing.atlas is not None:
            receipt = existing.model_copy(update={
                "written_at": ts,
                "status": "unread",
                "detail": detail[:300],
            })
        else:
            receipt = BodyLensCacheV1(
                written_at=ts,
                status="unread",
                detail=detail[:300],
                atlas_as_of=None,
                atlas=None,
                capacities=None,
                snapshots=[],
            )
        _atomic_write_json(target, receipt.model_dump_json())
    return receipt


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def read_cache(
    path: Path | None = None,
    *,
    now: datetime | None = None,
    stale_hours: float = STALE_HOURS,
) -> tuple[BodyLensCacheV1 | None, float | None, bool]:
    """Read the cache file. Returns ``(cache_or_none, age_hours_or_none, is_stale)``.

    Never raises on missing or malformed files; callers treat ``None`` as UNREAD.
    """
    target = path or default_cache_path()
    if not target.is_file():
        return None, None, False
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        cache = BodyLensCacheV1.model_validate(raw)
    except (OSError, ValueError, ValidationError):
        return None, None, False
    ref_dt = _parse_iso(cache.atlas_as_of) or _parse_iso(cache.written_at)
    cur = now or datetime.now(timezone.utc)
    if cur.tzinfo is None:
        cur = cur.replace(tzinfo=timezone.utc)
    if ref_dt is None:
        return cache, None, True
    age_h = max(0.0, (cur - ref_dt).total_seconds() / 3600.0)
    return cache, round(age_h, 2), age_h > stale_hours


def snapshot_from_cached(entry: CachedSnapshotV1) -> BodySnapshotV1:
    """Convert a cached snapshot entry back into a name-stripped ``BodySnapshotV1``."""
    return BodySnapshotV1.model_validate({
        "episode": entry.episode,
        "taken_at": entry.taken_at,
        "atlas_as_of": entry.atlas_as_of,
        "parts": dict(entry.parts),
        "organs": [{"organ_id": o["organ_id"], "name": None, "members": list(o.get("members") or [])}
                   for o in entry.organs if o.get("organ_id")],
    })
