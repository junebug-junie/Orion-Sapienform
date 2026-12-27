"""Live body voyage JSON & scheduled structure-only cache producer for Hub.

Reads the live carried atlas via ``_cached_live_atlas()`` (never hop text or ledger names)
and writes ``$BODY_LENS_CACHE_DIR/atlas_latest.json`` on a scheduled cadence so Hub reads
only that cache file and never blocks a UI click on a 75–200 s rebuild.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orion.body_atlas.cache import (
    CACHE_FILENAME,
    BodyLensCacheV1,
    read_cache,
    write_cache,
    write_unread_receipt,
)
from orion.body_atlas.capacities import read_capacities
from orion.body_atlas.model import BodyAtlasV1
from orion.body_atlas.voyage import build_voyage, recent_snapshot_ids
from orion.dig.body_map import _cached_live_atlas

log = logging.getLogger("orion.durable_runs.body_voyage")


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


def refresh_body_lens_cache(
    cache_dir: str | Path,
    *,
    self_dir: str | Path | None = None,
) -> BodyLensCacheV1:
    """Rebuild-or-reuse the live carried atlas and write ``atlas_latest.json`` atomically."""
    target = Path(cache_dir) / CACHE_FILENAME
    try:
        atlas = _as_atlas(_cached_live_atlas())
    except Exception as exc:
        log.warning("body_lens_cache_rebuild_error err=%s", exc)
        return write_unread_receipt(f"live atlas error: {type(exc).__name__}", target)
    if atlas is None:
        return write_unread_receipt("live atlas unavailable", target)
    reading = read_capacities(atlas)
    resolved_self = Path(self_dir) if self_dir else None
    return write_cache(atlas, target, self_dir=resolved_self, capacities=reading)


def live_voyage() -> dict[str, Any]:
    """The eight-frame voyage, or an UNREAD payload when the live atlas could not be read."""
    atlas = _as_atlas(_cached_live_atlas())
    if atlas is None:
        return unread_voyage("live atlas unavailable")
    reading = read_capacities(atlas)
    snapshots = recent_snapshot_ids(limit=14)
    snapshot = snapshots[-1] if snapshots else None
    payload = build_voyage(atlas, reading=reading, snapshot=snapshot, snapshots=snapshots)
    payload["source"] = "live_atlas"
    return payload


class BodyLensCacheTicker:
    """Scheduled producer that refreshes ``$BODY_LENS_CACHE_DIR/atlas_latest.json``."""

    def __init__(self, *, settings: Any) -> None:
        self._settings = settings
        self.last_status: str = "init"
        self.last_as_of: str | None = None

    def _cache_path(self) -> Path:
        return Path(self._settings.body_lens_cache_dir) / CACHE_FILENAME

    def _needs_refresh(self) -> bool:
        cache, age_h, _ = read_cache(self._cache_path())
        if cache is None:
            return True
        if cache.status != "ok":
            # Back off after a recent failed refresh instead of hammering 200 s rebuilds every poll.
            retry_after_sec = min(float(self._settings.body_lens_cache_refresh_sec), 1800.0)
            try:
                written = datetime.fromisoformat(cache.written_at.replace("Z", "+00:00"))
                if written.tzinfo is None:
                    written = written.replace(tzinfo=timezone.utc)
                elapsed = (datetime.now(timezone.utc) - written).total_seconds()
                return elapsed >= retry_after_sec
            except ValueError:
                return True
        if cache.atlas is None or age_h is None:
            return True
        return age_h * 3600.0 >= float(self._settings.body_lens_cache_refresh_sec)

    async def tick_once(self) -> BodyLensCacheV1:
        from app.body_map_pool import for_hub
        from app.pr_review_brief_preview import publish_atlas_env

        publish_atlas_env(self._settings.falkordb_uri, self._settings.falkordb_bus_graph)
        receipt = await for_hub(
            refresh_body_lens_cache,
            self._settings.body_lens_cache_dir,
            self_dir=self._settings.reminiscence_ledger_dir,
        )
        self.last_status = receipt.status
        self.last_as_of = receipt.atlas_as_of
        log.info("body_lens_cache_tick status=%s as_of=%s", receipt.status, receipt.atlas_as_of)
        return receipt

    async def run_forever(self, stop: asyncio.Event) -> None:
        poll_sec = max(60.0, min(600.0, float(self._settings.body_lens_cache_refresh_sec) / 4.0))
        while not stop.is_set():
            try:
                if self._needs_refresh():
                    await self.tick_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_status = f"error:{type(exc).__name__}"
                log.warning("body_lens_cache_tick_failed err=%s", exc)
            try:
                await asyncio.wait_for(stop.wait(), timeout=poll_sec)
            except asyncio.TimeoutError:
                continue
