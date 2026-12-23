"""Body map for a pull request's file list.

The same stack ``orion.dig`` uses in ``_field_note_packet``: the live atlas when it can be
read, importer scan of ``now_root()``, then ``field_notes.body_map``. An atlas that cannot
be read is None. Service paths still map, with ``atlas_gap``. This never returns an empty
map in place of that scan (the field-note poll's ``bmap=[]`` is a different path).
"""
from __future__ import annotations

import logging
import multiprocessing
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("orion.dig.body_map")

_UNSET = object()
# One round-up asks for a map per pull request. The live atlas read is the slow part
# (52s on 2026-12-09, about 115s on 2026-12-23). Keep a successful read for half an
# hour, counted from when it is ready, so the next pull requests do not pay it again. Rounds came
# 11 to 12 minutes apart on 2026-12-23, so ten minutes expired between them (Orion, PR #5837 r1 Q1).
# A failure is not cached.
_ATLAS_TTL_SEC = 1800.0
# The importer scan reads the deployed code, which a pull changes at once, and costs 7 to 9s.
_IMPORTER_TTL_SEC = 600.0
_atlas_cache: tuple[float, Any] | None = None
# A rebuild that takes longer than this is killed, and reads as "atlas unavailable". Below Hub's
# 240s wait for the whole answer, so Hub hears "unavailable" and does not give up on a good map.
_REBUILD_LIMIT_SEC = 200.0
# After a kill, no new rebuild for this long. The next one would most likely be killed too, and each
# costs a round nearly its whole wait (Orion, PR #5837 r3 Q1). Callers hear "unavailable" at once.
_AFTER_KILL_SEC = 600.0
# After any other failure, a short pause: callers queued behind the failed one would else each start
# another rebuild in turn.
_AFTER_FAILURE_SEC = 60.0
_no_rebuild_before = 0.0
_rebuild_lock = threading.Lock()
_rebuild: "_Rebuild | None" = None
_importer_cache: dict[tuple, tuple[float, dict]] = {}
_importer_lock = threading.Lock()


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


class _Rebuild:
    """One rebuild in progress. Callers that arrive while it runs wait for ``done``."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.atlas: Any = None


def _child_main(conn: Any, build: Callable[[], Any]) -> None:
    """In the child: build once, send ``(atlas, error text)``, exit.

    Garbage collection is off: the scan keeps many parsed files, and walking them again and
    again was a third of its time (120s with it, 81s without, 2026-12-23). The process ends
    right after, so the memory it holds (2 GB at most) goes back to the host.
    """
    import gc

    gc.disable()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("orion.body_atlas.organ_ids").setLevel(logging.INFO)   # says when the id ledger gets a line
    try:
        result = (build(), None)
    except BaseException:  # noqa: BLE001 -- the parent logs it; a silent child reads as a crash
        result = (None, traceback.format_exc())
    conn.send(result)
    conn.close()


def _atlas_in_child(build: Callable[[], Any] = _try_atlas, *, limit_sec: float | None = None) -> Any:
    """``build()`` in a process of its own, or None when it fails, dies or passes the limit.

    Not a thread: the scan's full garbage collections stop every thread in the process for up
    to 5s, so a thread froze the durable-runs main loop (issue #5219). There is no fallback to
    a thread, for the same reason. ``spawn``, not ``fork``: forking a process that runs threads
    can copy a held lock into the child. ``build`` is a module-level function (sent by name).
    """
    global _no_rebuild_before
    limit = _REBUILD_LIMIT_SEC if limit_sec is None else limit_sec
    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child_main, args=(send, build), name="body-map-rebuild", daemon=True)
    started = time.monotonic()
    try:
        proc.start()
        send.close()   # the child holds the only write end now, so its death reads as end-of-file
        if not recv.poll(limit):
            _no_rebuild_before = time.monotonic() + _AFTER_KILL_SEC
            log.warning("body_map_rebuild_killed after_sec=%.0f limit_sec=%.0f next_try_in_sec=%.0f",
                        time.monotonic() - started, limit, _AFTER_KILL_SEC)
            return None
        atlas, error = recv.recv()
        if error:
            log.warning("body_map_atlas_unavailable\n%s", error)
        log.info("body_map_rebuild_done sec=%.1f ok=%s", time.monotonic() - started, atlas is not None)
        return atlas
    except EOFError:
        proc.join(5)
        log.warning("body_map_rebuild_died exit_code=%s after_sec=%.0f", proc.exitcode, time.monotonic() - started)
        return None
    except Exception:
        log.warning("body_map_rebuild_failed", exc_info=True)
        return None
    finally:
        recv.close()
        send.close()
        if proc.pid is not None:
            proc.join(1)
            if proc.is_alive():
                proc.kill()
                proc.join(5)


def _cached_live_atlas() -> Any:
    """The live atlas, reused for ``_ATLAS_TTL_SEC`` after a successful read.

    One rebuild at a time. A caller that arrives while one runs waits for it and gets the same
    answer, a failure included. After a failure every caller gets None at once for
    ``_AFTER_FAILURE_SEC``, or ``_AFTER_KILL_SEC`` when the child was killed; then one tries again.
    """
    global _atlas_cache, _rebuild, _no_rebuild_before
    with _rebuild_lock:
        now = time.monotonic()
        if _atlas_cache is not None and now - _atlas_cache[0] < _ATLAS_TTL_SEC:
            log.info("body_map_atlas_cache hit")
            return _atlas_cache[1]
        running = _rebuild
        if running is None and now < _no_rebuild_before:
            log.warning("body_map_rebuild_refused after_a_failure next_try_in_sec=%.0f", _no_rebuild_before - now)
            return None
        if running is None:
            mine = _rebuild = _Rebuild()
    if running is not None:
        log.info("body_map_atlas_cache joined a running rebuild")
        running.done.wait()
        return running.atlas
    log.info("body_map_atlas_cache miss")
    try:
        mine.atlas = _atlas_in_child()
    finally:
        with _rebuild_lock:
            if mine.atlas is not None:
                _atlas_cache = (time.monotonic(), mine.atlas)
            else:
                _no_rebuild_before = max(_no_rebuild_before, time.monotonic() + _AFTER_FAILURE_SEC)
            _rebuild = None
        mine.done.set()
    return mine.atlas


def _cached_importers(root: Path, shared: set[str]) -> dict:
    """The importer scan for this root and these packages, reused for ten minutes.

    One scan at a time: callers that waited for the same atlas all arrive here together, and
    the second one finds the first one's answer.
    """
    from orion.body_atlas import field_notes as fn

    key = (str(root), tuple(sorted(shared)))
    with _importer_lock:
        now = time.monotonic()
        expired = [k for k, (ts, _found) in _importer_cache.items() if now - ts >= _IMPORTER_TTL_SEC]
        for k in expired:
            _importer_cache.pop(k, None)
        hit = _importer_cache.get(key)
        if hit is not None:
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
