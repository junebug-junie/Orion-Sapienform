"""Live body voyage JSON for Hub. Reads the cached carried atlas; never hop text."""
from __future__ import annotations

from typing import Any

from orion.body_atlas.capacities import read_capacities
from orion.body_atlas.model import BodyAtlasV1
from orion.body_atlas.voyage import build_voyage, recent_snapshot_ids
from orion.dig.body_map import _cached_live_atlas


def _as_atlas(raw: Any) -> BodyAtlasV1 | None:
    if raw is None:
        return None
    if isinstance(raw, BodyAtlasV1):
        return raw
    if isinstance(raw, dict):
        return BodyAtlasV1.model_validate(raw)
    if hasattr(raw, "model_dump"):
        return BodyAtlasV1.model_validate(raw.model_dump())
    return None


def unread_voyage(detail: str) -> dict[str, Any]:
    return {
        "schema_version": "body_voyage.v1",
        "atlas_as_of": None,
        "id_space": "carried",
        "source": "unread",
        "focus": {"capacity": "cap:s2", "holder": None, "organ": None, "host": None},
        "unread": [{"source": "live_atlas", "detail": detail, "status": "unread"}],
        "frames": [],
        "holder_part": None,
        "holder_organ": None,
    }


def live_voyage() -> dict[str, Any]:
    """The eight-frame voyage, or an UNREAD payload when the live atlas could not be read."""
    atlas = _as_atlas(_cached_live_atlas())
    if atlas is None:
        return unread_voyage("live atlas unavailable")
    reading = read_capacities(atlas)
    snapshots = recent_snapshot_ids(limit=7)
    snapshot = snapshots[-1] if snapshots else None
    payload = build_voyage(atlas, reading=reading, snapshot=snapshot, snapshots=snapshots)
    payload["source"] = "live_atlas"
    return payload
