"""orion-percept-store: short-lived, content-addressed camera frames.

Exists so a frame can cross from wherever it was captured to wherever a model
can look at it, without becoming an archive.

**Why this is not Hub.** Hub already serves a content-addressed attachment
store at `/api/chat/attachments/{sha256}`, and the gateway already knows how to
fetch from it. Reusing it would have been fewer moving parts and it is the
wrong call: that store holds user chat uploads, keeps them indefinitely, and
lives in the process that holds the docker socket. Camera frames of a private
home should not inherit any of those three. A separate service is the privacy
boundary made structural rather than promised.

**Retention is the point, not housekeeping.** Default 1 hour. A percept exists
to be interpreted once; the interpretation is the durable artifact. The sweep
runs in-process on a timer so "we will add retention later" cannot happen --
this repo has enough unbounded tables already. One exception, by key only: the
car's planner may keep its pictures up to 50 hours (README, "The car's
pictures").
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import re
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from loguru import logger

from app.settings import get_settings
from app.storage import (
    KEEP_LONG_CAP_SECONDS,
    SHA256_RE,
    PerceptStore,
    effective_keep_seconds,
    sniff_mime,
)

settings = get_settings()
store = PerceptStore(settings.PERCEPT_STORE_DIR)


class _ShortDeletedHash(logging.Filter):
    """uvicorn logs the whole path. A deleted picture's full hash must not stay in the log."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3 and args[1] == "DELETE":
            short = re.sub(r"([0-9a-f]{12})[0-9a-f]{52}", r"\1", str(args[2]))
            record.args = (*args[:2], short, *args[3:])
        return True


logging.getLogger("uvicorn.access").addFilter(_ShortDeletedHash())


def _check_token(supplied: Optional[str]) -> None:
    """Shared-secret gate. Empty config disables it -- see settings."""
    expected = str(settings.PERCEPT_STORE_TOKEN or "")
    if not expected:
        return
    if supplied != expected:
        raise HTTPException(status_code=401, detail="bad or missing X-Orion-Percept-Token")


def _holds_keep_key(supplied: Optional[str]) -> bool:
    """True only when a key is configured and the caller sent exactly it."""
    expected = str(settings.PERCEPT_KEEP_LONG_TOKEN or "").strip()
    if not expected or supplied is None:
        return False
    # Bytes, because compare_digest raises on a non-ASCII str.
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def _keep_long_seconds() -> int:
    """The longer time in force now, 0 when it is off."""
    return effective_keep_seconds(
        settings.PERCEPT_KEEP_LONG_TOKEN,
        settings.PERCEPT_KEEP_LONG_SECONDS,
        settings.PERCEPT_RETENTION_SECONDS,
    )


def _log_keep_setting() -> None:
    asked = settings.PERCEPT_KEEP_LONG_SECONDS
    if asked > KEEP_LONG_CAP_SECONDS:
        logger.warning(
            "[PERCEPT] PERCEPT_KEEP_LONG_SECONDS={} is above the cap, using {}", asked, KEEP_LONG_CAP_SECONDS
        )
    if 0 < asked <= settings.PERCEPT_RETENTION_SECONDS:
        logger.warning(
            "[PERCEPT] PERCEPT_KEEP_LONG_SECONDS={} is not longer than the normal {}s, so keeping long is off",
            asked,
            settings.PERCEPT_RETENTION_SECONDS,
        )
    logger.info(
        "[PERCEPT] keeping long: {}s (key configured: {})",
        _keep_long_seconds(),
        bool(str(settings.PERCEPT_KEEP_LONG_TOKEN or "").strip()),
    )


def _sweep() -> int:
    return store.sweep(
        max_age_seconds=settings.PERCEPT_RETENTION_SECONDS, keep_long_seconds=_keep_long_seconds()
    )


async def _sweep_loop() -> None:
    while True:
        try:
            removed = _sweep()
            if removed:
                logger.info("[PERCEPT] swept {} blob(s) past their time", removed)
        except Exception as exc:
            # A sweep failure must not take the store down -- serving reads
            # matters more than pruning on schedule.
            logger.warning("[PERCEPT] sweep failed: {}", exc)
        await asyncio.sleep(max(30, int(settings.PERCEPT_SWEEP_INTERVAL_SECONDS)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    _log_keep_setting()
    # Sweep once at boot: a crash-restart loop must not let expired frames
    # survive indefinitely by never reaching the first timer tick.
    try:
        removed = _sweep()
        logger.info("[PERCEPT] boot sweep removed {} expired blob(s)", removed)
    except Exception as exc:
        logger.warning("[PERCEPT] boot sweep failed: {}", exc)
    task = asyncio.create_task(_sweep_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


app = FastAPI(title="orion-percept-store", version=settings.SERVICE_VERSION, lifespan=lifespan)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "service": settings.SERVICE_NAME, "version": settings.SERVICE_VERSION}


@app.get("/readyz")
def readyz():
    return {"status": "ready", "detail": "ok"}


@app.get("/stats")
def stats():
    """Blob count/size/oldest. No hashes -- this endpoint must not enumerate."""
    return {
        **store.stats(keep_long_seconds=_keep_long_seconds()),
        "retention_seconds": settings.PERCEPT_RETENTION_SECONDS,
        "keep_long_seconds": _keep_long_seconds(),
    }


@app.post("/percepts")
async def put_percept(
    request: Request,
    x_orion_percept_token: Optional[str] = Header(default=None, alias="X-Orion-Percept-Token"),
    x_orion_percept_keep_token: Optional[str] = Header(default=None, alias="X-Orion-Percept-Keep-Token"),
):
    """Store raw image bytes, return the sha256 to fetch them by.

    Takes a raw body rather than multipart: the only caller is a capture agent
    posting one JPEG, and multipart would add a dependency and a parsing
    surface for no benefit.

    With the keep key an image stays longer. A wrong key, or none configured,
    is not an error: the blob gets the normal time. `keep_seconds` in the
    answer says how long it will really be kept from now.
    """
    _check_token(x_orion_percept_token)
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="empty body")
    if len(data) > settings.PERCEPT_MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"percept exceeds PERCEPT_MAX_BYTES ({settings.PERCEPT_MAX_BYTES})",
        )
    # Sniffed, never trusted from the header: the value ends up in a model
    # prompt downstream.
    mime = sniff_mime(data)
    allowed = {m.strip() for m in settings.PERCEPT_ALLOWED_MIMES.split(",") if m.strip()}
    if mime is None or mime not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"unsupported percept type (sniffed {mime!r}); allowed: {sorted(allowed)}",
        )
    keep_long = _keep_long_seconds()
    granted = keep_long if mime.startswith("image/") and _holds_keep_key(x_orion_percept_keep_token) else 0
    if x_orion_percept_keep_token is not None and not granted:
        logger.warning("[PERCEPT] a longer time was asked for and not given (mime={})", mime)
    retention = settings.PERCEPT_RETENTION_SECONDS
    now = time.time()
    sha256 = store.put(data, mime=mime, keep_long_seconds=granted, retention_seconds=retention, now=now)
    keep_seconds = store.remaining_seconds(
        sha256, max_age_seconds=retention, keep_long_seconds=keep_long, now=now
    )
    logger.info(
        "[PERCEPT] stored sha={} mime={} bytes={} keep_seconds={}", sha256[:12], mime, len(data), keep_seconds
    )
    return JSONResponse({"sha256": sha256, "mime": mime, "bytes": len(data), "keep_seconds": keep_seconds})


@app.delete("/percepts/{sha256}")
def delete_percept(
    sha256: str,
    x_orion_percept_token: Optional[str] = Header(default=None, alias="X-Orion-Percept-Token"),
    x_orion_percept_keep_token: Optional[str] = Header(default=None, alias="X-Orion-Percept-Keep-Token"),
):
    """Remove one picture now. Needs the keep key: this is how a forgotten place's pictures go."""
    _check_token(x_orion_percept_token)
    if not _holds_keep_key(x_orion_percept_keep_token):
        raise HTTPException(status_code=403, detail="bad or missing X-Orion-Percept-Keep-Token")
    if not SHA256_RE.match(sha256):
        raise HTTPException(status_code=400, detail="sha256 must be 64 hex chars")
    deleted = store.delete(sha256)
    logger.info("[PERCEPT] delete sha={} deleted={}", sha256[:12], deleted)
    return {"deleted": deleted}


@app.get("/percepts/{sha256}")
def get_percept(
    sha256: str,
    x_orion_percept_token: Optional[str] = Header(default=None, alias="X-Orion-Percept-Token"),
):
    _check_token(x_orion_percept_token)
    if not SHA256_RE.match(sha256):
        # 400 not 404: a malformed address is a caller bug, and saying so does
        # not leak whether any particular blob exists.
        raise HTTPException(status_code=400, detail="sha256 must be 64 hex chars")
    try:
        data, mime = store.get(sha256)
    except KeyError:
        raise HTTPException(status_code=404, detail="percept not found or expired")
    except ValueError as exc:
        logger.error("[PERCEPT] integrity failure for {}: {}", sha256[:12], exc)
        raise HTTPException(status_code=500, detail="stored content failed its own hash check")
    return Response(content=data, media_type=mime)
