"""Daily retention: after 90 days, gzip JSONL in place and keep append-only on the .gz (A2)."""
from __future__ import annotations

import gzip
import logging
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from app.door import FS_APPEND_FL, FS_IOC_GETFLAGS, FS_IOC_SETFLAGS, set_append_only

logger = logging.getLogger("orion.docker_door.retention")

PREFIXES = ("docker", "steps", "census")
KEEP_PLAIN_DAYS = 90


def clear_append_only(fd: int) -> bool:
    import fcntl
    import struct

    try:
        flags = struct.unpack("i", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
        if not (flags & FS_APPEND_FL):
            return True
        fcntl.ioctl(fd, FS_IOC_SETFLAGS, struct.pack("i", flags & ~FS_APPEND_FL))
        after = struct.unpack("i", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
        return not (after & FS_APPEND_FL)
    except OSError as exc:
        logger.error("DOCKER_DOOR retention_clear_a_failed error=%r", exc)
        return False


def _gzip_readable(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(1024 * 1024):
                pass
        return path.stat().st_size > 0
    except OSError:
        return False


def archive_one(path: Path, *, seal: Callable[[int], bool] = set_append_only,
                clear: Callable[[int], bool] = clear_append_only) -> Path:
    """Gzip ``path`` in place to ``path.gz`` with append-only on the archive.

    If a prior crash left a truncated ``.gz`` beside the plain file, rebuild.
    The plain file is removed only after the gzip round-trips.
    """
    gz_path = path.with_suffix(path.suffix + ".gz")
    if gz_path.exists() and not path.exists():
        return gz_path
    if gz_path.exists() and path.exists():
        # Truncated archive from a crash: drop it and rebuild (clear append-only first).
        with gz_path.open("a+b") as fh:
            clear(fh.fileno())
        gz_path.unlink()
    with path.open("a+b") as fh:
        if not clear(fh.fileno()):
            raise OSError(f"could not clear append-only on {path}")
    with path.open("rb") as src, gzip.open(gz_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    if not _gzip_readable(gz_path):
        with gz_path.open("a+b") as fh:
            clear(fh.fileno())
        gz_path.unlink(missing_ok=True)
        raise OSError(f"gzip verify failed for {path}")
    path.unlink()
    with gz_path.open("a+b") as fh:
        if not seal(fh.fileno()):
            logger.error("DOCKER_DOOR retention_gz_seal_failed path=%s", gz_path)
    return gz_path


def due_files(folder: Path, *, today: datetime, keep_days: int = KEEP_PLAIN_DAYS) -> list[Path]:
    cutoff = (today.astimezone(timezone.utc) - timedelta(days=keep_days)).date()
    out: list[Path] = []
    for prefix in PREFIXES:
        for path in sorted(folder.glob(f"{prefix}-*.jsonl")):
            try:
                day = datetime.strptime(path.stem.split("-", 1)[1], "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < cutoff:
                out.append(path)
    return out


def run_once(folder: Path, *, today: datetime | None = None) -> list[Path]:
    today = today or datetime.now(timezone.utc)
    done: list[Path] = []
    for path in due_files(folder, today=today):
        try:
            done.append(archive_one(path))
            logger.info("DOCKER_DOOR retention_archived path=%s", done[-1])
        except OSError as exc:
            logger.error("DOCKER_DOOR retention_failed path=%s error=%r", path, exc)
    return done


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    folder = Path(os.environ.get("DOCKER_DOOR_RECORD_DIR", "/record"))
    while True:
        run_once(folder)
        # Sleep until ~01:17 UTC next day (stagger off midnight).
        now = datetime.now(timezone.utc)
        nxt = (now + timedelta(days=1)).replace(hour=1, minute=17, second=0, microsecond=0)
        time.sleep(max(60.0, (nxt - now).total_seconds()))


if __name__ == "__main__":
    main()
