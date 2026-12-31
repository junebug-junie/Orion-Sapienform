"""Hub's introspect responder for the `daydream_pictures` tool (issue #5432).

Orion's now line can name a painting from days ago. This lets Orion find a picture they made (from a daydream,
inside a dream, or because they asked for it) by its caption, open the picture itself, and put it under the
reply for Juniper.

- No `picture` or `path`: a list, newest first or matched by caption words. Read-only; any caller may ask.
- With `picture`: Hub copies the file into the running turn's sandbox folder and returns the path. Orion
  looks at it with the Read tool, as with an attached picture. Only a turn that is running in this Hub
  (orion/hub/turn_pictures.py) can open one. `show_juniper` also puts it on that turn's reply.
- With `path` and `show_juniper`: any image file in Orion's own folder (a drawing made with code, a saved look, a
  crop) goes on the reply. Hub keeps a copy in the chat attachment store, because Orion's folder is swept.

Same trust and honesty rules as the other Hub responders (node_history_introspect_listener.py): it replies
only when reply_to is exactly orion:introspect:result:<corr> and the kind matches; every read is in a
READ ONLY transaction; a refusal or a failure is ok=false in words, never an empty list.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import HTTPException

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.harness.attachment_staging import STAGING_DIRNAME, discard_staged_file, sandbox_root, stage_picture_bytes
from orion.hub import turn_pictures
from orion.introspect.daydream_pictures import NothingToSearch, find_pictures, picture_item, resolve_picture
from orion.introspect.redact import safe_exception_detail
from orion.introspect.transport import DAYDREAM_PICTURES_REQUEST_CHANNEL, REQUEST_KIND, RESULT_KIND, RESULT_PREFIX
from orion.reverie.visual_storage import load_visual_artifact
from orion.schemas.introspect import (
    DaydreamPicturesArguments,
    IntrospectItemV1,
    IntrospectRequestV1,
    IntrospectResultV1,
    IntrospectToolBindingV1,
)

from scripts.chat_attachments import load_bytes, store_bytes
from scripts.chat_pictures import daydream_picture
from scripts.curiosity_introspect_listener import ReadOnlyPool
from scripts.settings import settings

logger = logging.getLogger("orion-hub.daydream_pictures_introspect")

OPERATION = "daydream_pictures"
QUERY_UNAVAILABLE = "daydream_pictures_unavailable; answer unknown"
TOO_SLOW = ("not opened: the picture store took too long to answer, so this try opened and showed nothing. "
            "One more try is fine")
# The tool gives up 15 s after it asks (orion.introspect.tools.RPC_TIMEOUT_SEC). The answer must come first, or
# Orion is told "unknown" about a picture that then appears under the reply. Counted from when the tool asked,
# because requests are answered one at a time and this one may have waited behind a slow one.
ANSWER_LIMIT_SEC = 12.0
_INVALID_CAP = 400


class Refused(Exception):
    """A plain-words reason the picture was not opened."""


def _failed(now: datetime, error: str) -> IntrospectResultV1:
    return IntrospectResultV1(ok=False, operation=OPERATION, as_of=now, error=error)


def _own_image(path: str) -> tuple[Path, bytes, datetime]:
    """An image file in Orion's own folder, with links followed first, so a link cannot lead out of it."""
    root = sandbox_root().resolve()
    try:
        file = Path(path).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise Refused(f"not found: Hub sees no file at that path. It can only see files under {root}") from exc
    if not file.is_relative_to(root):
        raise Refused(f"not opened: that file is outside {root}. Save a copy there and show that one")
    if not file.is_file():
        raise Refused("not opened: that path is not a file")
    limit = int(settings.HUB_CHAT_ATTACHMENT_MAX_BYTES)
    try:
        with file.open("rb") as handle:
            data = handle.read(limit + 1)
        modified = datetime.fromtimestamp(file.stat().st_mtime, timezone.utc)
    except OSError as exc:
        raise Refused("not opened: Hub could not read that file") from exc
    if len(data) > limit:
        raise Refused(f"not opened: the file is larger than {limit} bytes. Save a smaller copy and show that one")
    return file, data, modified


def _keep(data: bytes, name: str) -> None:
    """Her page draws the kept copy. The store decides what an image is by its bytes, not by its name."""
    try:
        store_bytes(data, filename=name)
    except HTTPException as exc:
        raise Refused(f"not opened: {exc.detail}") from exc


class DaydreamPicturesIntrospectListener:
    def __init__(self, *, pool_provider: Callable[[], Any], source_ref: Any, image_dir: str):
        self.pool_provider = pool_provider
        self.source_ref = source_ref
        self.image_dir = image_dir
        self.bus: Any = None
        self.task: asyncio.Task | None = None
        self._working: set[asyncio.Task] = set()

    def _pool(self) -> ReadOnlyPool:
        pool = self.pool_provider()
        if pool is None:
            raise RuntimeError("no memory pool")
        return ReadOnlyPool(pool)

    async def answer(
        self, args: DaydreamPicturesArguments, binding: IntrospectToolBindingV1, now: datetime,
        deadline: float,
    ) -> IntrospectResultV1:
        """``deadline`` is on the event loop's clock."""
        if args.path is not None:
            item = await self._show_file(args.path, binding, deadline)
            return IntrospectResultV1(ok=True, operation=OPERATION, as_of=now, total_available=1, items=[item])
        if args.picture is not None:
            item = await self._open(args.picture, args.show_juniper, binding, deadline)
            return IntrospectResultV1(ok=True, operation=OPERATION, as_of=now, total_available=1, items=[item])
        async with self._pool().acquire() as conn:
            try:
                items, total = await find_pictures(
                    conn, query=args.query, since=args.since, limit=args.limit, kind=args.kind)
            except NothingToSearch as exc:
                raise Refused(f"not searched: {exc}") from exc
        return IntrospectResultV1(ok=True, operation=OPERATION, as_of=now, total_available=total, items=items)

    @staticmethod
    def _turn(binding: IntrospectToolBindingV1, *, show: bool) -> turn_pictures.PictureTurn:
        turn = turn_pictures.running(binding.parent_trace_id)
        if turn is None:
            raise Refused("not opened: a picture can only be opened during a turn that is running in Hub")
        if show and not turn.can_show:
            raise Refused("not opened: only a saved chat turn with Juniper on her Hub chat page can show her a picture. "
                          "You can still look at it yourself, without show_juniper")
        return turn

    async def _held(self, turn: turn_pictures.PictureTurn, sha: str, deadline: float, work: Callable[[], Any]) -> Any:
        """Run ``work`` in a thread while ``sha`` holds one of the turn's places. A failure gives the place back."""
        again = sha in turn.opened
        if not turn.reserve(sha):
            raise Refused(f"not opened: this turn already opened {turn_pictures.MAX_OPENED_PER_TURN} pictures, "
                          "the most one turn may open")
        try:
            done = await asyncio.to_thread(work)
            # Nothing after this awaits. A stalled event loop can resume here after the tool gave up.
            if asyncio.get_running_loop().time() >= deadline:
                raise asyncio.TimeoutError
            return done
        except BaseException:  # also the time limit in _in_time, which cancels this wait but not the thread
            if not again:
                turn.release(sha)
            raise

    async def _show_file(self, path: str, binding: IntrospectToolBindingV1, deadline: float) -> IntrospectItemV1:
        turn = self._turn(binding, show=True)
        file, data, modified = await asyncio.to_thread(_own_image, path)
        sha = hashlib.sha256(data).hexdigest()
        async with self._pool().acquire() as conn:
            known = await resolve_picture(conn, sha)
        if known and known[0]["made"] != "file":
            return await self._open(sha, True, binding, deadline)  # a copy of a painting: show it as what it is
        if file.is_relative_to(sandbox_root().resolve() / STAGING_DIRNAME):
            raise Refused("not opened: that folder holds pictures that came with a message, so Juniper has that one already")
        await self._held(turn, sha, deadline, lambda: _keep(data, file.name))
        if not turn.active:
            raise Refused("not opened: the turn ended first")
        turn.show(daydream_picture(sha, file.name, origin="file"))
        return IntrospectItemV1(
            id=f"file_picture:{sha}", occurred_at=modified, kind="file_picture", epistemic_status="unsettled",
            text=f"{file.name} will be under your reply to Juniper. If this turn fails, she does not get it", extra={"path": str(file), "shown_to_juniper": True})

    async def _open(self, prefix: str, show: bool, binding: IntrospectToolBindingV1, deadline: float) -> Any:
        turn = self._turn(binding, show=show)
        async with self._pool().acquire() as conn:
            rows = await resolve_picture(conn, prefix)
        if not rows:
            raise Refused(f"not found: no picture you made has an id that starts with {prefix}")
        if len(rows) > 1:
            raise Refused(f"not opened: more than one picture has an id that starts with {prefix}; give more of the id")
        row = rows[0]
        sha = row["sha"]
        turn.staged = True  # before the write: the turn's cleanup must know a file may land
        staged = await self._held(turn, sha, deadline, lambda: self._stage(sha, turn, kept=row["made"] == "file"))
        if show:
            turn.show(daydream_picture(sha, row["caption"], origin=row["made"]))
        return picture_item(
            row, path=staged.path, mime=staged.mime, shown_to_juniper=any(p["sha256"] == sha for p in turn.shown),
            next="Use your Read tool on path to look at the picture before you speak about it. "
                 "If the Read does not show you the picture, say you could not see it.",
        )

    def _stage(self, sha: str, turn: turn_pictures.PictureTurn, *, kept: bool = False) -> Any:
        """Runs in a thread, which can outlive both the time limit and the turn. ``kept``: a file Orion showed
        before, which is in the chat attachment store and not among the paintings."""
        try:
            data = load_bytes(sha)[0] if kept else load_visual_artifact(sha, base_dir=self.image_dir)
        except (FileNotFoundError, HTTPException) as exc:
            raise Refused("not opened: the picture's file is missing from the store") from exc
        if hashlib.sha256(data).hexdigest() != sha:
            logger.error("daydream_picture_hash_mismatch sha=%s", sha[:12])
            raise Refused("not opened: the stored file is not the picture that was painted (its hash is wrong)")
        staged = stage_picture_bytes(data, correlation_id=turn.correlation_id)
        if staged is None:
            raise Refused("not opened: Hub could not put the file where this turn can read it")
        if not turn.active:
            # The turn ended during the read or the write, and its cleanup may have run already.
            discard_staged_file(staged, correlation_id=turn.correlation_id)
            raise Refused("not opened: the turn ended first")
        return staged

    async def _in_time(self, args: DaydreamPicturesArguments, binding: IntrospectToolBindingV1, now: datetime,
                       seconds: float) -> IntrospectResultV1:
        """The answer, or asyncio.TimeoutError. Not asyncio.wait_for: that waits until the cancelled work has
        cleaned up, and a rollback on a database that stopped answering has no end."""
        if seconds <= 0:
            raise asyncio.TimeoutError
        deadline = asyncio.get_running_loop().time() + seconds
        work = asyncio.create_task(self.answer(args, binding, now, deadline))
        self._working.add(work)
        work.add_done_callback(self._worked)
        try:
            done, _ = await asyncio.wait({work}, timeout=seconds)
        except asyncio.CancelledError:
            work.cancel()
            raise
        if not done:
            work.cancel()
            raise asyncio.TimeoutError
        return work.result()

    def _worked(self, work: asyncio.Task) -> None:
        self._working.discard(work)
        if not work.cancelled():
            work.exception()  # read, so an answer nobody waited for is not logged as lost

    async def handle(self, envelope: BaseEnvelope) -> None:
        reply = f"{RESULT_PREFIX}{envelope.correlation_id}"
        if envelope.reply_to != reply or envelope.kind != REQUEST_KIND:
            return
        now = datetime.now(timezone.utc)
        try:
            request = IntrospectRequestV1.model_validate(envelope.payload)
            if request.operation != OPERATION:
                raise ValueError(f"operation {request.operation!r} is not answered here")
            args = DaydreamPicturesArguments.model_validate(request.args)
        except ValueError as exc:
            await self._publish(reply, envelope, _failed(now, f"invalid daydream_pictures request: {str(exc)[:_INVALID_CAP]}"))
            return
        turn_corr = request.binding.parent_trace_id
        try:
            waited = max(0.0, (now - envelope.created_at).total_seconds())
            result = await self._in_time(args, request.binding, now, max(0.0, ANSWER_LIMIT_SEC - waited))
        except Refused as exc:
            logger.info("daydream_pictures_refused corr=%s turn=%s picture=%s reason=%s",
                        envelope.correlation_id, turn_corr, args.path or (args.picture or "")[:12], exc)
            result = _failed(now, str(exc))
        except asyncio.TimeoutError:
            logger.warning("daydream_pictures_too_slow corr=%s turn=%s picture=%s waited_sec=%.1f",
                           envelope.correlation_id, turn_corr, args.path or (args.picture or "")[:12], waited)
            result = _failed(now, TOO_SLOW if args.picture or args.path else QUERY_UNAVAILABLE)
        except Exception as exc:
            logger.warning(
                "introspect_failed op=daydream_pictures corr=%s category=daydream_pictures_failure "
                "exc_type=%s detail=%s",
                envelope.correlation_id, type(exc).__name__, safe_exception_detail(exc),
            )
            result = _failed(now, QUERY_UNAVAILABLE)
        else:
            logger.info(
                "daydream_pictures_introspect_answered corr=%s turn=%s mode=%s items=%d shown=%s",
                envelope.correlation_id, turn_corr, "file" if args.path else "open" if args.picture else "search" if args.query else "recent",
                len(result.items), args.show_juniper,
            )
        await self._publish(reply, envelope, result)

    async def _publish(self, reply: str, envelope: BaseEnvelope, result: IntrospectResultV1) -> None:
        await self.bus.publish(reply, BaseEnvelope(
            kind=RESULT_KIND, correlation_id=envelope.correlation_id,
            source=self.source_ref, payload=result.model_dump(mode="json"),
        ))

    async def _run(self) -> None:
        while True:
            try:
                async with self.bus.subscribe(DAYDREAM_PICTURES_REQUEST_CHANNEL) as pubsub:
                    logger.info("daydream_pictures_introspect_listening channel=%s", DAYDREAM_PICTURES_REQUEST_CHANNEL)
                    async for raw in self.bus.iter_messages(pubsub):
                        try:
                            decoded = self.bus.codec.decode(raw.get("data"))
                            if decoded.ok:
                                await self.handle(decoded.envelope)
                        except Exception:
                            logger.warning("daydream_pictures_introspect_message_failed", exc_info=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("daydream_pictures_introspect_reconnecting", exc_info=True)
                await asyncio.sleep(1)

    async def start(self, bus: Any) -> None:
        self.bus = bus
        self.task = asyncio.create_task(self._run(), name="hub-daydream-pictures-introspect")

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
            self.task = None
