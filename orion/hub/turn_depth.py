"""Which path answered a chat turn, as it travels on the turn itself (``TurnDepthV1``).

The path rides in ``client_meta``, which only Hub writes: it reaches the saved row, and a durable run carries it in its
brief, so a deeper reply still knows its first reply after a restart.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md. The path itself runs in ``orion/hub/thin_turn.py``.
"""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import ValidationError

from orion.hub.cockpit_emit import emit_progress_hop
from orion.schemas.thin_turn import THIN_THEN_DEEP, TurnDepthV1

META_DEPTH = "turn_depth"
META_REASON = "turn_depth_reason"
META_SURFACE = "turn_depth_surface"
META_PARENT = "parent_correlation_id"
# On a deeper reply only: true when its judge says it changes what the first reply said. Absent: the judge did not say.
META_REVISES = "revises_parent"


def depth_meta(depth: TurnDepthV1) -> dict[str, Any]:
    """The ``client_meta`` keys of one turn's path."""
    meta: dict[str, Any] = {META_DEPTH: depth.depth, META_REASON: depth.reason, META_SURFACE: depth.surface}
    if depth.parent_correlation_id:
        meta[META_PARENT] = depth.parent_correlation_id
    return meta


def depth_of(client_meta: Mapping[str, Any] | None, *, correlation_id: str) -> TurnDepthV1 | None:
    """The path ``client_meta`` names, or None for a turn that never came near the thin path."""
    meta = client_meta or {}
    if not meta.get(META_DEPTH):
        return None
    try:
        return TurnDepthV1(correlation_id=correlation_id, depth=meta[META_DEPTH], reason=meta.get(META_REASON) or "unstated",
                           surface=meta.get(META_SURFACE), parent_correlation_id=meta.get(META_PARENT) or None)
    except ValidationError:
        return None


def deep_parent_of(client_meta: Mapping[str, Any] | None) -> str | None:
    """The first reply's id when this turn is the deeper reply behind it, else None.

    Such a turn answers a message that was already heard, counted and stored by its first reply."""
    meta = client_meta or {}
    parent = meta.get(META_PARENT)
    return str(parent) if meta.get(META_DEPTH) == THIN_THEN_DEEP and parent else None


def deep_link_fields(client_meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """What the page needs to draw a deeper reply under its first one."""
    parent = deep_parent_of(client_meta)
    if parent is None:
        return {}
    revises = (client_meta or {}).get(META_REVISES)
    return {META_PARENT: parent, **({META_REVISES: revises} if isinstance(revises, bool) else {})}


def turn_depth_hop(depth: TurnDepthV1, **extra: Any) -> dict[str, Any]:
    """The cockpit frame that says which path answered. ``extra``: measured times."""
    summary = {**depth.model_dump(mode="json", exclude={"schema_version", "correlation_id"}, exclude_none=True),
               **{key: value for key, value in extra.items() if value is not None}}
    return emit_progress_hop(depth.correlation_id, stage="turn_depth", status="ok",
                             visor_line=f"path · {depth.depth} ({depth.reason})", summary=summary, raw=dict(summary))


__all__ = ["META_DEPTH", "META_PARENT", "META_REASON", "META_REVISES", "META_SURFACE", "deep_link_fields", "deep_parent_of",
           "depth_meta", "depth_of", "turn_depth_hop"]
