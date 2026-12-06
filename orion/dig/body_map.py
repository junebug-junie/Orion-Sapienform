"""Body map for a pull request's file list.

The same stack ``orion.dig`` uses in ``_field_note_packet``: the live atlas when it can be
read, importer scan of ``now_root()``, then ``field_notes.body_map``. An atlas that cannot
be read is None. Service paths still map, with ``atlas_gap``. This never returns an empty
map in place of that scan (the field-note poll's ``bmap=[]`` is a different path).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_UNSET = object()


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
    """The named live atlas, or None. A missing graph is not a reason to skip the map."""
    try:
        from orion.body_atlas import names
        from orion.dig.__main__ import _live_atlas, names_path

        records, _skipped = names.load(names_path())
        return names.apply_names(_live_atlas(), records)
    except Exception:
        return None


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
    if atlas is _UNSET:
        atlas = _try_atlas() if load_live else None
    if importers is _UNSET:
        shared = {key for kind, key in map(fn.classify, paths) if kind == "shared"}
        if shared and root_path.is_dir():
            try:
                importers = fn.orion_importers(root_path, shared)
            except OSError:
                importers = {}
        else:
            importers = {}
    return fn.body_map(list(paths), atlas, importers or {})
