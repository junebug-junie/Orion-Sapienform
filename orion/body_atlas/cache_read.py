"""Read half of the body lens cache: the models, and one reader. It opens the cache file and nothing else.

Hub imports this module, never ``cache.py``: the writer opens Orion's body-snapshot and organ-id ledgers, and
``tests/test_organ_names_partition.py`` fails when anything but the atlas, dig and the durable-runs ticker imports it.

What the file can hold is decided by the types here. ``CachedCapacitiesV1`` has no field for a sentence, a note or a
claim's reason, so a caller that passes a full ``CapacityReadingV1`` cannot put Orion's words on the page.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import typing
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.body_atlas.capacities import RULES_VERSION, Job
from orion.body_atlas.model import BodyAtlasV1

CACHE_SUBDIR = "body_lens"
CACHE_FILENAME = "atlas_latest.json"
PUBLISH_LOG_FILENAME = "publishes.jsonl"
ARCHIVE_SUBDIR = "daily"
ARCHIVE_KEEP_DAYS = 120
_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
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


class CachedRoleV1(BaseModel):
    """``strength`` is who says so: a ``rule``, Juniper (``confirmed``, config/body_atlas/vsm_confirmed.yaml), or
    Orion (``claimed``, a claim whose evidence check passes). A ``candidate`` holds nothing."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    role: Job
    strength: Literal["rule", "candidate", "confirmed", "claimed"]


class CachedGapV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gap_id: str
    job: Job


class CachedCapacitiesV1(BaseModel):
    """Who holds which job, and which gaps are open. No sentence, note, claim or gap text."""

    model_config = ConfigDict(extra="forbid")

    atlas_as_of: str
    rules_version: str
    roles: list[CachedRoleV1] = Field(default_factory=list)
    # False: rules only. True: Juniper's confirmations and Orion's claims were read too. Two days that differ here
    # are compared on rules only (``lenses._fill_capacities_time``).
    ledgers_read: bool = False
    gaps: list[CachedGapV1] = Field(default_factory=list)


class CachedStaleV1(BaseModel):
    """One written ledger line that no longer holds on this atlas (``stale``), or whose check failed while a source it
    may need was not read (``unchecked``)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    failed: str  # why the check broke; never Orion's sentence (that stays in capacity_sentences / portrait_lines)


class CachedCheckV1(BaseModel):
    """The last check of a written line that could say yes or no: which atlas, who read it, and the answer."""

    model_config = ConfigDict(extra="forbid")

    at: str
    writer: str
    held: bool
    line_written_at: str  # a later line on the same subject starts over


class CachedUnwornNameV1(BaseModel):
    """An organ name Orion gave that no organ wears now, and the live organs that hold parts of it, at most three."""

    model_config = ConfigDict(extra="forbid")

    organ_id: str  # the organ it was given to
    name: str
    written_at: str
    parts_now_in: list[str] = Field(default_factory=list)
    blind: str = ""  # sources not read this time: a part they would show is missing here, not gone


class CachedWordsV1(BaseModel):
    """Patch 4 (PR #5952): Orion's already-checked words for the Body tab — organ names, capacity sentences,
    portrait lines, and STALE checks. Never holds hop text, field notes, review briefs, or ``because`` reasons. A STALE
    reason may name a part, an organ or a capacity that the reason cited; any other token of it is left out."""

    model_config = ConfigDict(extra="forbid")

    organ_names: dict[str, str] = Field(default_factory=dict)
    organ_named_by: dict[str, str] = Field(default_factory=dict)
    capacity_sentences: dict[str, str] = Field(default_factory=dict)
    capacity_status: dict[str, Literal["written", "stale", "not written", "gap", "cannot be checked"]] = Field(
        default_factory=dict)
    portrait_lines: dict[str, str] = Field(default_factory=dict)
    portrait_status: dict[str, Literal["holds", "stale", "not written", "cannot be checked"]] = Field(default_factory=dict)
    stale: list[CachedStaleV1] = Field(default_factory=list)
    # The check failed, but on a read with a blind spot. Never shown as STALE: the reader may be what is missing.
    unchecked: list[CachedStaleV1] = Field(default_factory=list)
    unworn_names: list[CachedUnwornNameV1] = Field(default_factory=list)
    # cap / host id or "whole" -> the last check that could tell. Carried from publish to publish, so a line one writer
    # cannot check still says when another could.
    last_check: dict[str, CachedCheckV1] = Field(default_factory=dict)
    # Machine lines that hold, though only a service list says what runs there: nothing saw it run on that machine.
    declared_only: list[str] = Field(default_factory=list)
    # organ / cap / host id or "whole" -> when Orion wrote the words shown for it
    written_at: dict[str, str] = Field(default_factory=dict)
    ledgers_status: Literal["read", "partial", "unread"] = "unread"
    ledgers_detail: str = ""


class BodyLensCacheV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["body_lens_cache.v1"] = "body_lens_cache.v1"
    writer_models: str = ""  # models_stamp() of the code that wrote the file
    written_at: str
    status: Literal["ok", "unread"] = "ok"
    detail: str = ""
    atlas_as_of: str | None = None
    id_space: Literal["carried", "member_hash"] = "carried"
    atlas: BodyAtlasV1 | None = None
    capacities: CachedCapacitiesV1 | None = None
    words: CachedWordsV1 | None = None
    snapshots: list[CachedSnapshotV1] = Field(default_factory=list)
    snapshots_total: int = 0  # total days in the ledger before SNAPSHOT_LIMIT capping
    # Apart from ``status``: the live body can be good while the ledgers behind the Time frame could not be read.
    history_status: Literal["read", "partial", "unread"] = "read"
    history_detail: str = ""


class CacheRead(NamedTuple):
    cache: BodyLensCacheV1 | None
    age_hours: float | None
    is_stale: bool
    why: str  # why ``cache`` is None; "" when it was read


def default_cache_path(dig_home: Path | str | None = None) -> Path:
    base = Path(dig_home) if dig_home else Path(os.environ.get("ORION_DIG_HOME") or "/mnt/orion-fcc")
    return base / CACHE_SUBDIR / CACHE_FILENAME


def _field_lines(model: type[BaseModel], seen: dict[str, list[str]]) -> None:
    if model.__name__ in seen:
        return
    lines = seen[model.__name__] = []
    for name, info in model.model_fields.items():
        lines.append(f"{name}:{info.annotation!r}:{info.is_required()}")
        todo = [info.annotation]
        while todo:
            t = todo.pop()
            # A generic such as dict[str, Any] can pass isinstance(t, type) on Python 3.10, and issubclass then raises.
            if typing.get_origin(t) is None and isinstance(t, type) and issubclass(t, BaseModel):
                _field_lines(t, seen)
            todo += [a for a in typing.get_args(t) if not isinstance(a, str)]


def models_stamp() -> str:
    """The shape of every model in the file, plus the capacity rules version. Two images that agree on it can read
    each other's file."""
    seen: dict[str, list[str]] = {}
    _field_lines(BodyLensCacheV1, seen)
    return hashlib.sha256(json.dumps(seen, sort_keys=True).encode()).hexdigest()[:12] + f"/{RULES_VERSION}"


def _why_invalid(raw: bytes, exc: ValidationError) -> str:
    try:
        data = json.loads(raw)
    except ValueError:
        return "cache file is not JSON"
    first = exc.errors()[0]
    at = ".".join(str(p) for p in first["loc"])[:120]
    wrote = str(data.get("writer_models") or "no stamp") if isinstance(data, dict) else "no stamp"
    mine = models_stamp()
    if wrote != mine:
        return (f"version mismatch: the writer's models are {wrote}, this reader's are {mine} "
                f"(first difference at {at}: {first['type']}). Rebuild the older service")
    return f"cache file is malformed at {at}: {first['type']}"


def _validate(raw: bytes) -> tuple[BodyLensCacheV1 | None, str]:
    try:
        return BodyLensCacheV1.model_validate_json(raw), ""
    except ValidationError as exc:
        return None, _why_invalid(raw, exc)


def _parse(path: Path, *, reuse: bool = False) -> tuple[BodyLensCacheV1 | None, str]:
    try:
        return _validate_once(path) if reuse else _validate(path.read_bytes())
    except FileNotFoundError:
        return None, "cache file is missing: no publish has landed yet"
    except OSError as exc:
        return None, f"cache file could not be opened ({type(exc).__name__})"


_memo_lock = threading.Lock()
_memo: tuple[tuple, BodyLensCacheV1 | None, str] | None = None


def _validate_once(path: Path) -> tuple[BodyLensCacheV1 | None, str]:
    """``_validate``, reused until the file is replaced. The writer swaps the whole file, so a new publish is a new
    inode. A file that cannot be opened raises and is not remembered: the next request tries again."""
    global _memo
    st = path.stat()
    key = (str(path), st.st_ino, st.st_mtime_ns, st.st_size)
    with _memo_lock:
        if _memo is None or _memo[0] != key:
            _memo = (key, *_validate(path.read_bytes()))
        return _memo[1], _memo[2]


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def read_cache_why(
    path: Path | None = None,
    *,
    now: datetime | None = None,
    stale_hours: float = STALE_HOURS,
    reuse: bool = False,
) -> CacheRead:
    """Read the cache file. Never raises: ``cache`` is None and ``why`` says what went wrong.

    ``reuse`` keeps the parsed file in memory until the file changes. Callers must not change what they get back.
    """
    target = path or default_cache_path()
    cache, why = _parse(target, reuse=reuse)
    if cache is None:
        return CacheRead(None, None, False, why)
    ref_dt = _parse_iso(cache.atlas_as_of) or _parse_iso(cache.written_at)
    cur = now or datetime.now(timezone.utc)
    if cur.tzinfo is None:
        cur = cur.replace(tzinfo=timezone.utc)
    if ref_dt is None:
        return CacheRead(cache, None, True, "")
    age_h = max(0.0, (cur - ref_dt).total_seconds() / 3600.0)
    return CacheRead(cache, round(age_h, 2), age_h > stale_hours, "")


def read_cache(
    path: Path | None = None,
    *,
    now: datetime | None = None,
    stale_hours: float = STALE_HOURS,
) -> tuple[BodyLensCacheV1 | None, float | None, bool]:
    """``read_cache_why`` without the reason."""
    got = read_cache_why(path, now=now, stale_hours=stale_hours)
    return got.cache, got.age_hours, got.is_stale


# --- the daily full-atlas archive (spec 2026-12-25, Patch 6) -------------------------------------
# One structure-only copy of the carried live atlas per UTC day, ``daily/<day>.json.gz``: what the flows and
# capacities rungs need to say what changed across days. A snapshot in the reminiscence ledger has no flows.

_day_lock = threading.Lock()
_day_memo: dict[tuple, tuple[BodyLensCacheV1 | None, str]] = {}


def archive_dir(cache_path: Path) -> Path:
    return cache_path.parent / ARCHIVE_SUBDIR


def archive_days(cache_path: Path) -> list[str]:
    """Days that have an archive file, oldest first. An unreadable directory is no days, not an error."""
    try:
        names = [p.name[: -len(".json.gz")] for p in archive_dir(cache_path).iterdir() if p.name.endswith(".json.gz")]
    except OSError:
        return []
    return sorted(d for d in names if _DAY_RE.fullmatch(d))


def read_archive_day(cache_path: Path, day: str) -> tuple[BodyLensCacheV1 | None, str]:
    """One archived day, or why not. ``day`` is ``YYYY-MM-DD`` (a longer timestamp is cut to its date)."""
    day = str(day or "")[:10]
    if not _DAY_RE.fullmatch(day):
        return None, f"{day!r} is not a day"
    path = archive_dir(cache_path) / f"{day}.json.gz"
    try:
        st = path.stat()
        key = (str(path), st.st_ino, st.st_mtime_ns, st.st_size)
        with _day_lock:
            if key in _day_memo:
                return _day_memo[key]
        got = _validate(gzip.decompress(path.read_bytes()))
    except FileNotFoundError:
        return None, f"no archived atlas for {day}"
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        return None, f"the archive for {day} could not be read ({type(exc).__name__})"
    with _day_lock:  # a few days at most: a page clicks through one or two
        _day_memo[key] = got
        while len(_day_memo) > 3:
            _day_memo.pop(next(iter(_day_memo)))
    return got
