"""Content-addressed percept blob storage.

Percepts are camera frames, and -- since 2026-08-22 (AffectGPT multimodal
affect capture) -- short audio/video clips. They exist so a model can look
at (or listen to) one, once, and they are the shortest-lived artifact in the
system -- the *interpretation* is what gets kept, not the picture or clip.

Three properties, in order of how much they matter:

1. **Content-addressed.** The only caller-supplied component of a read path is
   a 64-char hex digest, validated by regex. There is no directory to traverse
   and no name to guess: you cannot enumerate this store, you can only ask for
   a hash you already hold.
2. **Verified on read.** Bytes are re-hashed and refused if they do not match
   the address requested. A store that served the wrong file would be worse
   than one that served nothing.
3. **Expiring by default.** One kind of picture may stay longer, up to a hard
   `KEEP_LONG_CAP_SECONDS` (see `PerceptStore.put`). Retention is a foreground property, not a cleanup
   afterthought, because the failure mode of forgetting is an unbounded archive
   of a private home. `orion/schemas/...` retention work elsewhere in this repo
   exists because that is exactly what happens when nobody decides.

Deliberately separate from Hub's chat attachment store
(`HUB_CHAT_ATTACHMENT_DIR`): different content, different lifetime, and Hub is
the process holding the docker socket.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Iterator, NamedTuple, Optional, Tuple

from loguru import logger

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# The longest a picture may be kept, counted from its first storing: 50 hours,
# so that two nightly replays always fit. In code on purpose: no setting and no
# caller can go past it.
KEEP_LONG_CAP_SECONDS = 180_000
# How far in the future a first-stored time may lie before it is not believed.
CLOCK_SKEW_SECONDS = 60.0
# A temp file of put() that a crash left behind. It can hold a whole picture.
_PART_RE = re.compile(r"^[0-9a-f]{64}\.\d+(\.keep)?\.part$")


class Kept(NamedTuple):
    """What a valid `.keep` sidecar says."""

    first_stored_at: float
    until: float


def effective_keep_seconds(token: str, seconds: int, retention_seconds: int) -> int:
    """The longer time that really holds, or 0 when keeping long is off.

    Off without a key, at 0 or less, and when it is not longer than the normal
    retention (asking for "longer" must never shorten). Never above the cap.
    """
    seconds = min(int(seconds), KEEP_LONG_CAP_SECONDS)
    if not str(token or "").strip() or seconds <= 0 or seconds <= int(retention_seconds):
        return 0
    return seconds

# (mime, magic prefix). Order matters only for readability; prefixes are
# disjoint. WEBP needs the RIFF container check plus the WEBP fourcc.
_MAGIC: tuple[tuple[str, bytes], ...] = (
    ("image/jpeg", b"\xff\xd8\xff"),
    ("image/png", b"\x89PNG\r\n\x1a\n"),
)


def sniff_mime(data: bytes) -> Optional[str]:
    """Identify percept bytes by magic number (images, and since 2026-08-22
    the audio/video clips AffectGPT capture needs).

    The declared content-type is not trusted: it is caller-supplied and the
    value gets handed to a model downstream.
    """
    for mime, prefix in _MAGIC:
        if data.startswith(prefix):
            return mime
    if len(data) >= 12 and data[0:4] == b"RIFF":
        fourcc = data[8:12]
        if fourcc == b"WEBP":
            return "image/webp"
        # WAV: same RIFF container family as WEBP, different fourcc. ffmpeg's
        # default PCM WAV muxer writes this at a fixed offset. Also requires
        # a "fmt " subchunk marker somewhere in the header region (review
        # finding, 2026-08-22: the bare 12-byte RIFF/WAVE fourcc alone,
        # header with no real audio data, used to sniff as valid audio/wav
        # and would have been handed straight to orion-affectgpt-worker's
        # audio decode -- checking for "fmt " is still a cheap sniff, not a
        # full parser, but it rules out that specific degenerate case).
        if fourcc == b"WAVE" and b"fmt " in data[12:64]:
            return "audio/wav"
    # MP4 (ISO base media file format): the first box is [4-byte size][4-byte
    # type], so "ftyp" sits at offset 4, not offset 0 -- not a startswith()
    # prefix like the formats above. ffmpeg's default (non-fragmented) mp4
    # muxer writes ftyp as the first box; this is NOT universally true of
    # every possible MP4 producer (a fragmented/faststart stream can lead
    # with a different box name) -- correct for what this service's actual
    # producer (clip_capture.py) writes, not a general MP4 validator.
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "video/mp4"
    return None


class PerceptStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # DELETE runs in a worker thread, put and sweep on the event loop.
        # Without this a delete could leave a sidecar behind for a new blob.
        self._lock = threading.Lock()

    def _blob(self, sha256: str) -> Path:
        return self.root / f"{sha256}.bin"

    def _mime(self, sha256: str) -> Path:
        return self.root / f"{sha256}.mime"

    def _keep(self, sha256: str) -> Path:
        return self.root / f"{sha256}.keep"

    def put(
        self,
        data: bytes,
        *,
        mime: str,
        keep_long_seconds: int = 0,
        retention_seconds: int = 3600,
        now: Optional[float] = None,
    ) -> str:
        """Store bytes, return their sha256. Idempotent by construction.

        `keep_long_seconds` > 0 asks for the longer time, counted from the
        FIRST storing. Images only. A picture that already has an end keeps it:
        no later store, plain or long, moves it.
        """
        ts = float(now if now is not None else time.time())
        long = min(int(keep_long_seconds), KEEP_LONG_CAP_SECONDS) if mime.startswith("image/") else 0
        sha256 = hashlib.sha256(data).hexdigest()
        target = self._blob(sha256)
        with self._lock:
            if not target.exists():
                # A sidecar without its blob belongs to an earlier picture's life.
                self._keep(sha256).unlink(missing_ok=True)
                # The mime file goes first and is never touched again, so its
                # mtime is the first-stored time. The blob's own mtime is not:
                # every re-store refreshes it.
                self._mime(sha256).write_text(mime, encoding="utf-8")
                os.utime(self._mime(sha256), (ts, ts))
                # Write-then-rename so a concurrent GET never observes a partial
                # file. The pid in the temp name matters because content-addressing
                # means two uploads of the SAME frame collide on the same target --
                # which is the common case here, not the rare one.
                tmp = target.with_suffix(f".{os.getpid()}.part")
                tmp.write_bytes(data)
                os.utime(tmp, (ts, ts))
                tmp.replace(target)
                if long > 0:
                    self._write_keep(sha256, first=ts, until=ts + long)
            elif long > 0 and self._read_keep(sha256, now=ts) is None:
                self._keep_existing(sha256, long=long, retention=float(retention_seconds), ts=ts)
            else:
                # Refresh mtime so a frame that is still being requested does not
                # get swept out from under an in-flight interpretation.
                os.utime(target, (ts, ts))
        return sha256

    def _keep_existing(self, sha256: str, *, long: int, retention: float, ts: float) -> None:
        """A long store of a blob that has no valid sidecar yet."""
        target = self._blob(sha256)
        mtime = target.stat().st_mtime
        try:
            first = min(self._mime(sha256).stat().st_mtime, mtime, ts)
        except OSError:
            # No first-stored time to count from, so no longer time. The
            # normal refresh, as for any other store.
            os.utime(target, (ts, ts))
            return
        until = first + long
        if until > ts + retention:
            os.utime(target, (ts, ts))
            self._write_keep(sha256, first=first, until=until)
        else:
            # Old already (plain stores kept it alive). An end now would come
            # sooner than the normal hour, so it gets the normal hour, counted
            # no later than `until`: a long store can never carry a picture
            # past the longer time plus one normal retention.
            refreshed = max(mtime, min(ts, until))
            os.utime(target, (refreshed, refreshed))

    def _write_keep(self, sha256: str, *, first: float, until: float) -> None:
        tmp = self.root / f"{sha256}.{os.getpid()}.keep.part"
        try:
            tmp.write_text(json.dumps({"first_stored_at": first, "until": until}), encoding="utf-8")
            tmp.replace(self._keep(sha256))
        except OSError as exc:
            # The picture itself is stored. Without an end time it gets the
            # normal retention, which is the safe side.
            logger.warning("percept {}: no end time written, normal retention: {}", sha256[:12], exc)

    def _read_keep(self, sha256: str, *, now: float) -> Optional[Kept]:
        """The sidecar's times, or None when it is missing, broken or absurd."""
        try:
            raw = json.loads(self._keep(sha256).read_text(encoding="utf-8"))
            first, until = raw["first_stored_at"], raw["until"]
            if type(first) not in (int, float) or type(until) not in (int, float):
                return None
            first, until = float(first), float(until)
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            return None
        # NaN and infinity fail this too. 1 ms of room: these are floats near 1.8e9.
        if not 0 < until - first <= KEEP_LONG_CAP_SECONDS + 0.001 or first > now + CLOCK_SKEW_SECONDS:
            return None
        return Kept(first, until)

    def _life(
        self, sha256: str, *, mtime: float, max_age_seconds: float, keep_long_seconds: int, now: float
    ) -> Tuple[Optional[Kept], float]:
        """(the sidecar if it counts, when this blob ends). The one place that decides."""
        long = min(int(keep_long_seconds), KEEP_LONG_CAP_SECONDS)
        kept = self._read_keep(sha256, now=now) if long > 0 else None
        if kept is None:
            return None, mtime + float(max_age_seconds)
        # The setting of today counts too, so lowering it shortens what is stored.
        return kept, min(kept.until, kept.first_stored_at + long)

    def remaining_seconds(
        self, sha256: str, *, max_age_seconds: int, keep_long_seconds: int = 0, now: Optional[float] = None
    ) -> int:
        """How many seconds from now this blob will still be kept. 0 when it is gone or due."""
        ts = float(now if now is not None else time.time())
        try:
            mtime = self._blob(sha256).stat().st_mtime
        except OSError:
            return 0
        _, end = self._life(
            sha256, mtime=mtime, max_age_seconds=max_age_seconds, keep_long_seconds=keep_long_seconds, now=ts
        )
        return max(0, round(end - ts))

    def delete(self, sha256: str) -> bool:
        """Remove a blob and everything beside it. False when there was no blob.

        Raises OSError when a file could not be removed: "deleted" must be true.
        """
        if not SHA256_RE.match(sha256):
            raise ValueError("not a 64-char hex sha256")
        with self._lock:
            existed = self._blob(sha256).exists()
            self._blob(sha256).unlink(missing_ok=True)
            self._mime(sha256).unlink(missing_ok=True)
            self._keep(sha256).unlink(missing_ok=True)
            for part in self.root.glob(f"{sha256}.*.part"):
                part.unlink(missing_ok=True)
        return existed

    def get(self, sha256: str) -> Tuple[bytes, str]:
        """Return (bytes, mime). Raises KeyError if absent, ValueError if corrupt."""
        if not SHA256_RE.match(sha256):
            raise ValueError("not a 64-char hex sha256")
        target = self._blob(sha256)
        if not target.exists():
            raise KeyError(sha256)
        data = target.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != sha256:
            # Content-addressed storage that returns non-matching content is
            # worse than storage that returns nothing.
            raise ValueError(f"content hash mismatch: asked {sha256[:12]}, got {actual[:12]}")
        mime_path = self._mime(sha256)
        mime = mime_path.read_text(encoding="utf-8").strip() if mime_path.exists() else ""
        return data, (mime or sniff_mime(data) or "application/octet-stream")

    def sweep(self, *, max_age_seconds: int, keep_long_seconds: int = 0, now: Optional[float] = None) -> int:
        """Delete blobs past their end. Returns how many went.

        Normal: older than max_age_seconds. Age is mtime, and `put` refreshes
        mtime on a re-store, so "old" means "not seen recently" rather than
        "first seen long ago". With a valid sidecar and `keep_long_seconds` > 0
        the end is the sidecar's instead, however often it was stored again.
        """
        ts = float(now if now is not None else time.time())
        removed = 0
        with self._lock:
            for blob in list(self._iter_blobs()):
                try:
                    sha = blob.stem
                    kept, end = self._life(
                        sha,
                        mtime=blob.stat().st_mtime,
                        max_age_seconds=max_age_seconds,
                        keep_long_seconds=keep_long_seconds,
                        now=ts,
                    )
                    if ts < end or (kept is None and ts == end):
                        continue
                    blob.unlink(missing_ok=True)
                    self._mime(sha).unlink(missing_ok=True)
                    self._keep(sha).unlink(missing_ok=True)
                    removed += 1
                except OSError as exc:
                    logger.warning("percept sweep skipped {}: {}", blob.name[:12], exc)
            self._sweep_leftovers(cutoff=ts - float(max_age_seconds))
        return removed

    def _sweep_leftovers(self, *, cutoff: float) -> None:
        """Sidecars without a blob, and old temp files a crash left behind."""
        for p in list(self.root.iterdir()):
            try:
                if p.suffix in (".keep", ".mime") and SHA256_RE.match(p.stem):
                    if not self._blob(p.stem).exists():
                        p.unlink(missing_ok=True)
                elif _PART_RE.match(p.name) and p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("percept sweep skipped a leftover of {}: {}", p.name[:12], exc)

    def _iter_blobs(self) -> Iterator[Path]:
        if not self.root.exists():
            return
        for p in self.root.glob("*.bin"):
            if SHA256_RE.match(p.stem):
                yield p

    def stats(self, *, keep_long_seconds: int = 0, now: Optional[float] = None) -> dict:
        """Totals, and the same three numbers for long-kept and normal apart.

        A long-kept picture's age counts from its first storing. The total and
        the normal ones count from the last store, as before.
        """
        ts = float(now if now is not None else time.time())
        rows: dict[str, list[Tuple[int, float]]] = {"all": [], "long_kept": [], "normal": []}
        for blob in self._iter_blobs():
            try:
                st = blob.stat()
            except OSError:
                continue
            kept, _ = self._life(
                blob.stem, mtime=st.st_mtime, max_age_seconds=0, keep_long_seconds=keep_long_seconds, now=ts
            )
            rows["all"].append((st.st_size, st.st_mtime))
            if kept is None:
                rows["normal"].append((st.st_size, st.st_mtime))
            else:
                rows["long_kept"].append((st.st_size, kept.first_stored_at))

        def summed(got: list[Tuple[int, float]]) -> dict:
            return {
                "count": len(got),
                "bytes": sum(size for size, _ in got),
                "oldest_age_seconds": round(ts - min(at for _, at in got), 1) if got else None,
            }

        return {**summed(rows["all"]), "long_kept": summed(rows["long_kept"]), "normal": summed(rows["normal"])}
