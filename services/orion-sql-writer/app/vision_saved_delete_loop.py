"""Runs app/vision_saved_delete.py: on request from Hub, and on a clock for people nobody named.

- ``orion:vision:saved_pictures:delete``: "delete this picture" / "delete everything of this person".
- Every EXPIRY_EVERY_SEC: crops of unnamed people older than their camera's limit
  (VISION_UNNAMED_PERSON_EXPIRY_DAYS, e.g. ``carbon=30``; a camera not listed never expires).

Both ask orion-vision-host for the files over ``orion:vision:picture_files:delete`` and keep every row when
it does not confirm.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from app.settings import Settings
from app.vision_saved_delete import FilesReply, Span, Targets, delete_saved, resolve_targets, unnamed_expired
from orion.schemas.vision import (
    PICTURE_FILES_DELETE_CHANNEL,
    PICTURE_FILES_DELETE_KIND,
    PICTURE_FILES_DELETE_REPLY_PREFIX,
    PICTURE_FILES_MAX_PER_REQUEST,
    SAVED_PICTURES_DELETE_CHANNEL,
    SAVED_PICTURES_DELETE_REPLY_PREFIX,
    SAVED_PICTURES_DELETE_RESULT_KIND,
    VisionFaceFrameSpanV1,
    VisionPictureFilesDeleteResultV1,
    VisionPictureFilesDeleteV1,
    VisionSavedPicturesDeleteResultV1,
    VisionSavedPicturesDeleteV1,
)

logger = logging.getLogger("sql-writer.vision_saved_delete_loop")

EXPIRY_EVERY_SEC = 300.0
# One pass holds the individuals lock (camera matching waits), so it is kept short.
EXPIRY_BATCH = 200
EXPIRY_LOCK_WAIT_SEC = 20.0
# After a refusal that left a receipt: an outage of the file owner is one receipt an hour, not one a tick.
EXPIRY_BACKOFF = timedelta(hours=1)


def parse_expiry_days(value: str) -> Dict[str, float]:
    """``"carbon=30,porch=14"`` -> {"carbon": 30.0, ...}. An entry that does not parse is left out, loudly:
    a typo must never delete pictures."""
    out: Dict[str, float] = {}
    for part in (p.strip() for p in str(value or "").split(",")):
        if not part:
            continue
        stream, _, days = part.partition("=")
        try:
            n = float(days)
        except ValueError:
            n = -1.0
        if not stream.strip() or not 0 <= n < 36500:
            logger.error("VISION_UNNAMED_PERSON_EXPIRY_DAYS: ignored entry %r (want camera=days)", part)
        elif n > 0:
            out[stream.strip()] = n
    return out


class SavedPicturesDeleter:
    def __init__(self, *, engine: Any, bus: Any, rpc_bus: Any, service: Any, strip_dir: Optional[str],
                 files_timeout_sec: float) -> None:
        self.engine = engine
        self.bus = bus
        self.rpc_bus = rpc_bus
        self.service = service              # ServiceRef
        self.strip_dir = strip_dir
        self.files_timeout_sec = files_timeout_sec
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.expire_after: Dict[str, datetime] = {}

    # --- the file owner -----------------------------------------------------------------------------------
    async def _ask_file_owner(self, req: VisionPictureFilesDeleteV1) -> VisionPictureFilesDeleteResultV1:
        from orion.core.bus.bus_schemas import BaseEnvelope

        reply = f"{PICTURE_FILES_DELETE_REPLY_PREFIX}{uuid.uuid4().hex}"
        env = BaseEnvelope(kind=PICTURE_FILES_DELETE_KIND, source=self.service, correlation_id=uuid.uuid4(),
                           reply_to=reply, payload=req.model_dump(mode="json"))
        raw = await self.rpc_bus.rpc_request(PICTURE_FILES_DELETE_CHANNEL, env, reply_channel=reply,
                                             timeout_sec=self.files_timeout_sec, require_listener=True)
        decoded = self.rpc_bus.codec.decode(raw.get("data"))
        if not decoded.ok:
            raise ValueError("undecodable_reply")
        return VisionPictureFilesDeleteResultV1.model_validate(decoded.envelope.payload)

    def delete_files(self, refs: Sequence[str], spans: Sequence[Span]) -> FilesReply:
        """Called from the worker thread that holds the database locks. A timeout is a "no"."""
        frames = 0
        n = PICTURE_FILES_MAX_PER_REQUEST
        chunks = [VisionPictureFilesDeleteV1(refs=list(refs[i:i + n])) for i in range(0, len(refs), n)]
        chunks += [VisionPictureFilesDeleteV1(face_frames=[
            VisionFaceFrameSpanV1(stream_id=s, start=a, end=b) for s, a, b in spans[i:i + n]])
            for i in range(0, len(spans), n)]
        for req in chunks:
            try:
                res = asyncio.run_coroutine_threadsafe(self._ask_file_owner(req), self.loop).result(
                    timeout=self.files_timeout_sec + 10.0)
            except Exception as exc:  # noqa: BLE001 -- no listener, timeout, bad reply: all mean "not confirmed"
                logger.warning("picture_files_delete_not_confirmed error=%s: %s", type(exc).__name__, exc)
                return FilesReply(ok=False, error=f"no_confirmation:{type(exc).__name__}")
            frames += res.face_frames_deleted
            if not res.ok:
                return FilesReply(ok=False, error=res.error or "refused", face_frames=frames)
        return FilesReply(ok=True, face_frames=frames)

    # --- on request ---------------------------------------------------------------------------------------
    async def run(self, req: VisionSavedPicturesDeleteV1) -> VisionSavedPicturesDeleteResultV1:
        self.loop = asyncio.get_running_loop()
        return await asyncio.to_thread(
            delete_saved, self.engine, lambda conn: resolve_targets(conn, req.scope, req.target_id),
            delete_files=self.delete_files, strip_dir=self.strip_dir, asked_by="hub", scope=req.scope,
            target=req.target_id)

    async def on_request(self, msg: Dict[str, Any]) -> None:
        decoded = self.bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            logger.warning("saved_pictures_delete undecodable request: %s", decoded.error)
            return
        env = decoded.envelope
        try:
            result = await self.run(VisionSavedPicturesDeleteV1.model_validate(env.payload))
        except Exception as exc:  # noqa: BLE001 -- Juniper must hear a no, not silence
            logger.exception("saved_pictures_delete_failed")
            result = VisionSavedPicturesDeleteResultV1(ok=False, error=f"failed:{type(exc).__name__}")
        if not result.ok:
            logger.warning("[SAVED_PICTURES] not deleted: %s", result.error)
        reply_to = str(env.reply_to or "")
        if not reply_to.startswith(SAVED_PICTURES_DELETE_REPLY_PREFIX):
            logger.warning("saved_pictures_delete without a usable reply channel; result not sent")
            return
        await self.bus.publish(reply_to, env.derive_child(
            kind=SAVED_PICTURES_DELETE_RESULT_KIND, source=self.service, payload=result))

    # --- on a clock ---------------------------------------------------------------------------------------
    async def expire(self, days_by_stream: Dict[str, float], *, now: Optional[datetime] = None
                     ) -> List[VisionSavedPicturesDeleteResultV1]:
        """One bounded pass per camera. A refusal only waits: "busy" for the next tick, anything else an hour."""
        self.loop = asyncio.get_running_loop()
        now = now or datetime.now(timezone.utc)
        out = []
        for stream, days in days_by_stream.items():
            if now < self.expire_after.get(stream, now):
                continue
            def due(conn, stream=stream, days=days) -> Targets:
                return Targets(unnamed_expired(conn, stream, days, now, EXPIRY_BATCH))

            def look(due=due) -> bool:
                with self.engine.connect() as conn:
                    return bool(due(conn).crop_ids)

            if not await asyncio.to_thread(look):
                continue        # the usual tick: no lock taken
            res = await asyncio.to_thread(delete_saved, self.engine, due, delete_files=self.delete_files,
                                          strip_dir=self.strip_dir, now=now, lock_wait_sec=EXPIRY_LOCK_WAIT_SEC,
                                          asked_by="expiry", scope="camera", target=stream)
            (logger.info if res.ok else logger.warning)(
                "[SAVED_PICTURES] unnamed_expiry camera=%s days=%s ok=%s crops=%d pictures=%d error=%s",
                stream, days, res.ok, res.crops_deleted, res.pictures_deleted, res.error)
            if not res.ok and res.error != "busy":
                self.expire_after[stream] = now + EXPIRY_BACKOFF
            out.append(res)
        return out


async def vision_saved_delete_loop(settings: Settings) -> None:
    postgres_uri = str(getattr(settings, "postgres_uri", "") or "")
    if not settings.vision_saved_pictures_delete_enabled or not postgres_uri or not settings.orion_bus_enabled:
        logger.info("vision_saved_delete_loop DISABLED (VISION_SAVED_PICTURES_DELETE_ENABLED=%s)",
                    settings.vision_saved_pictures_delete_enabled)
        return
    from sqlalchemy import create_engine

    from orion.core.bus.async_service import OrionBusAsync
    from orion.core.bus.bus_schemas import ServiceRef
    from orion.core.bus.resilience import run_subscription

    days = parse_expiry_days(settings.vision_unnamed_person_expiry_days)
    engine = create_engine(postgres_uri, pool_pre_ping=True, pool_size=2, max_overflow=2)
    url = str(settings.orion_bus_url)
    # Two connections: one waits for requests, the other asks orion-vision-host while a request is handled.
    bus, rpc_bus = OrionBusAsync(url=url), OrionBusAsync(url=url)
    stop = asyncio.Event()

    async def listen() -> None:
        deleter = SavedPicturesDeleter(
            engine=engine, bus=bus, rpc_bus=rpc_bus,
            service=ServiceRef(name=settings.service_name, version=settings.service_version),
            strip_dir=str(settings.vision_story_strip_dir or "") or None,
            files_timeout_sec=float(settings.vision_picture_files_delete_timeout_sec))

        async def clock() -> None:
            while True:
                await asyncio.sleep(EXPIRY_EVERY_SEC)
                try:
                    await deleter.expire(days)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning("unnamed_person_expiry_failed error=%s", exc)

        tasks = [run_subscription(bus, SAVED_PICTURES_DELETE_CHANNEL, deleter.on_request, stop_event=stop,
                                  name="vision_saved_pictures_delete")]
        if days:
            tasks.append(clock())
        await asyncio.gather(*tasks)

    try:
        while True:
            try:
                await bus.connect()
                await rpc_bus.connect()
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("vision_saved_delete bus connect failed: %s -- retrying in 30s", exc)
                await asyncio.sleep(30.0)
        logger.info("vision_saved_delete_loop listening channel=%s unnamed_expiry_days=%s",
                    SAVED_PICTURES_DELETE_CHANNEL, days)
        await listen()
    finally:
        stop.set()
        engine.dispose()
        for b in (bus, rpc_bus):
            try:
                await b.close()
            except Exception:  # noqa: BLE001
                pass
