"""Body map for a pull request's file list.

The same stack ``orion.dig`` uses in ``_field_note_packet``: the live atlas when it can be
read, importer scan of ``now_root()``, then ``field_notes.body_map``. An atlas that cannot
be read is None. Service paths still map, with ``atlas_gap``. This never returns an empty
map in place of that scan (the field-note poll's ``bmap=[]`` is a different path).
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("orion.dig.body_map")

_UNSET = object()
# One round-up asks for a map per pull request. The live atlas read is the slow part
# (measured about 52s on 2026-12-09). Keep a successful read for ten minutes so the
# next pull request in that round-up does not pay it again. A failure is not cached.
_ATLAS_TTL_SEC = 600.0
_atlas_cache: tuple[float, Any] | None = None
_importer_cache: dict[tuple, tuple[float, dict]] = {}


class MappedBody(list):
    """Body-map entries, plus whether the live atlas itself could not be read.

    ``atlas_unavailable`` is not the same as one entry's ``atlas_gap``. A gap means that
    one service is not in a map that was built. Unavailable means the atlas read failed,
    so an empty organ list is not "this pull request touches nothing."
    """

    def __init__(self, entries, *, atlas_unavailable: bool = False):
        super().__init__(entries)
        self.atlas_unavailable = bool(atlas_unavailable)


def now_root() -> Path:
    """Today's deployed main. Same env key as ``orion.dig``."""
    return Path(os.environ.get("ORION_DIG_NOW_ROOT") or "/mnt/scripts/Orion-Sapienform")


def privacy_denylist(root: Path | str | None = None) -> set[str] | None:
    """The personal-terms hashes, or None when the list cannot be read (the brief then refuses)."""
    from orion.privacy.personal_terms import DENYLIST_REL, load_denylist

    base = Path(root) if root else now_root()
    try:
        hashes = load_denylist(base / DENYLIST_REL)[0]
    except (OSError, ValueError):
        return None
    return hashes or None


def _try_atlas() -> Any:
    """The named live atlas, or None. A missing graph is not a reason to skip the map.

    The exception is logged. Returning None used to hide it, so every service path
    looked like a calm gap and the prompt said organ ids ``(none)``.
    """
    try:
        from orion.body_atlas import names
        from orion.dig.__main__ import _live_atlas, names_path

        records, _skipped = names.load(names_path())
        return names.apply_names(_live_atlas(), records)
    except Exception:
        log.warning("body_map_atlas_unavailable", exc_info=True)
        return None


def _cached_live_atlas() -> Any:
    """The live atlas, reused for ten minutes after a successful read."""
    global _atlas_cache
    now = time.monotonic()
    if _atlas_cache is not None and now - _atlas_cache[0] < _ATLAS_TTL_SEC:
        log.info("body_map_atlas_cache hit")
        return _atlas_cache[1]
    log.info("body_map_atlas_cache miss")
    atlas = _try_atlas()
    if atlas is not None:
        _atlas_cache = (now, atlas)
    return atlas


def _cached_importers(root: Path, shared: set[str]) -> dict:
    """The importer scan for this root and these packages, reused for ten minutes."""
    from orion.body_atlas import field_notes as fn

    key = (str(root), tuple(sorted(shared)))
    now = time.monotonic()
    expired = [k for k, (ts, _found) in _importer_cache.items() if now - ts >= _ATLAS_TTL_SEC]
    for k in expired:
        _importer_cache.pop(k, None)
    hit = _importer_cache.get(key)
    if hit is not None and now - hit[0] < _ATLAS_TTL_SEC:
        return hit[1]
    found = fn.orion_importers(root, shared)
    _importer_cache[key] = (now, found)
    return found


def map_changed_paths(
    paths: list[str],
    *,
    root: Path | str | None = None,
    atlas: Any = _UNSET,
    importers: Any = _UNSET,
    load_live: bool = True,
) -> list:
    """One map entry per service or shared package the paths touch.

    Pass ``atlas`` (including None) to skip the live read. Pass ``importers`` to skip the scan.
    Tests do both. A live call leaves them unset.
    """
    from orion.body_atlas import field_notes as fn

    root_path = Path(root) if root else now_root()
    atlas_unavailable = False
    if atlas is _UNSET:
        if load_live:
            atlas = _cached_live_atlas()
            atlas_unavailable = atlas is None
        else:
            atlas = None
    if importers is _UNSET:
        shared = {key for kind, key in map(fn.classify, paths) if kind == "shared"}
        if shared and root_path.is_dir():
            try:
                importers = _cached_importers(root_path, shared)
            except OSError:
                importers = {}
        else:
            importers = {}
    return MappedBody(
        fn.body_map(list(paths), atlas, importers or {}),
        atlas_unavailable=atlas_unavailable,
    )
