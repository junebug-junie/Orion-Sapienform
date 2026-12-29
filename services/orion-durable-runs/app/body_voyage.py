"""The scheduled producer of the structure-only body cache Hub's Body tab reads.

Reads the live carried atlas via ``_cached_live_atlas()`` and writes ``$BODY_LENS_CACHE_DIR/atlas_latest.json``
(``orion/body_atlas/cache.py``), so Hub reads only that file and a click never waits for a 75-200 s rebuild.

Proof that it ran: the log line ``body_lens_cache_tick status=...``, and one line in ``publishes.jsonl`` beside the file.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orion.body_atlas.cache import last_publish, write_cache, write_unread_receipt
from orion.body_atlas.cache_read import CACHE_FILENAME, BodyLensCacheV1, read_cache
from orion.body_atlas.model import BodyAtlasV1
from orion.dig.body_map import _cached_live_atlas

log = logging.getLogger("orion.durable_runs.body_voyage")
WRITER = "orion-durable-runs ticker"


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


def refresh_body_lens_cache(
    cache_dir: str | Path,
    *,
    self_dir: str | Path | None = None,
    include_words: bool = False,
    now_root: str | Path | None = None,
) -> BodyLensCacheV1:
    """Rebuild-or-reuse the live carried atlas and write ``atlas_latest.json`` atomically."""
    target = Path(cache_dir) / CACHE_FILENAME
    try:
        atlas = _as_atlas(_cached_live_atlas())
    except Exception as exc:
        log.warning("body_lens_cache_rebuild_error err=%s", exc)
        return write_unread_receipt(f"live atlas error: {type(exc).__name__}", target, writer=WRITER,
                                    include_words=include_words)
    if atlas is None:
        return write_unread_receipt("live atlas unavailable", target, writer=WRITER, include_words=include_words)
    return write_cache(
        atlas,
        target,
        self_dir=Path(self_dir) if self_dir else None,
        writer=WRITER,
        include_words=include_words,
        now_root=Path(now_root) if now_root else None,
    )


class BodyLensCacheTicker:
    """Scheduled producer that refreshes ``$BODY_LENS_CACHE_DIR/atlas_latest.json``."""

    def __init__(self, *, settings: Any) -> None:
        self._settings = settings
        self.last_status: str = "init"
        self.last_as_of: str | None = None

    def _cache_path(self) -> Path:
        return Path(self._settings.body_lens_cache_dir) / CACHE_FILENAME

    def _include_words(self) -> bool:
        return bool(getattr(self._settings, "body_lens_include_words", True))

    def _in_unread_backoff(self, written_at: str | None) -> bool:
        if not written_at:
            return False
        retry_after_sec = min(float(self._settings.body_lens_cache_refresh_sec), 1800.0)
        try:
            written = datetime.fromisoformat(written_at.replace("Z", "+00:00"))
            if written.tzinfo is None:
                written = written.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - written).total_seconds() < retry_after_sec
        except ValueError:
            return False

    def _needs_refresh(self) -> bool:
        cache_path = self._cache_path()
        cache, age_h, _ = read_cache(cache_path)
        if cache is None:
            # When an unreadable/skewed prior file was left untouched on disk, still honor unread backoff.
            pub = last_publish(cache_path.parent)
            if pub and not self._include_words() and pub.get("words_status") != "off":
                return True  # the switch is off and the log does not say so yet: a writer that follows it would not know
            if pub and pub.get("status") != "ok" and self._in_unread_backoff(pub.get("written_at")):
                return False
            return True
        if cache.words is not None and not self._include_words():
            return True  # the switch is off: take the words down now, back-off or not (even a failed rebuild drops them)
        if cache.status != "ok":
            # Back off after a recent failed refresh instead of hammering 200 s rebuilds every poll.
            return not self._in_unread_backoff(cache.written_at)
        if cache.atlas is None or age_h is None:
            return True
        if cache.words is None and self._include_words():
            return True  # the switch was turned on, or another writer made the first file: do not wait six hours
        return age_h * 3600.0 >= float(self._settings.body_lens_cache_refresh_sec)

    async def tick_once(self) -> BodyLensCacheV1:
        from app.body_map_pool import for_hub
        from app.pr_review_brief_preview import publish_atlas_env

        publish_atlas_env(
            self._settings.falkordb_uri,
            self._settings.falkordb_bus_graph,
            getattr(self._settings, "orion_mesh_edge_pg_dsn", ""),
        )
        receipt = await for_hub(
            refresh_body_lens_cache,
            self._settings.body_lens_cache_dir,
            self_dir=self._settings.reminiscence_ledger_dir,
            include_words=self._include_words(),
            now_root=getattr(self._settings, "review_brief_now_root", "/mnt/scripts/Orion-Sapienform"),
        )
        self.last_status = receipt.status
        self.last_as_of = receipt.atlas_as_of
        log.info("body_lens_cache_tick status=%s as_of=%s history=%s detail=%s", receipt.status, receipt.atlas_as_of,
                 receipt.history_status, receipt.detail or receipt.history_detail)
        return receipt

    async def run_forever(self, stop: asyncio.Event) -> None:
        poll_sec = max(60.0, min(600.0, float(self._settings.body_lens_cache_refresh_sec) / 4.0))
        while not stop.is_set():
            try:
                # On a thread: it parses the whole file.
                if await asyncio.to_thread(self._needs_refresh):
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
