"""Orion forgets a place, refuses one for good, or takes a refusal back.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8. Two steps. A request without a code changes
nothing: it says what would go and gives a code. The same request with that code does it. There is no undo.

Order: the pictures and the bets first, in their own services, then one database transaction, then memory. A failure
on the way answers not_finished and keeps the code, so the same request can finish the job. Nothing is said to be gone
that is not.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from orion.schemas.physical_body_roam import BodyPlaceReplyV1, BodyPlaceRequestV1

from app.map_keeper import MapKeeper, route_rows
from app.map_store import MapStore

logger = logging.getLogger("orion-body-roam.forgetting")

CODE_LIVES_S = 1800.0
# sql-writer stores the last looks of a roam a moment after it ends.
AFTER_ROAM_S = 30.0


@dataclass
class _Offer:
    code: str
    until: float


class Forgetting:
    def __init__(self, *, keeper: MapKeeper, store: MapStore, picture_there: Callable[[str], Awaitable[bool]],
                 drop_picture: Callable[[str], Awaitable[None]], bets: Callable[[str, bool], Awaitable[int]],
                 since_roam_s: Callable[[], Optional[float]], db_lock: asyncio.Lock,
                 mono: Callable[[], float] = time.monotonic) -> None:
        """since_roam_s: None while a roam runs, else the seconds since one was last seen."""
        self.keeper, self.store = keeper, store
        self._picture_there, self._drop_picture, self._bets = picture_there, drop_picture, bets
        self._since_roam_s, self._mono, self._db = since_roam_s, mono, db_lock
        self._offers: dict[tuple[str, str], _Offer] = {}
        self._one_at_a_time = asyncio.Lock()

    def roam_began(self) -> None:
        """What was offered may no longer be what is stored."""
        self._offers.clear()

    async def answer(self, req: BodyPlaceRequestV1) -> BodyPlaceReplyV1:
        def reply(**over: Any) -> BodyPlaceReplyV1:
            return BodyPlaceReplyV1(request_id=req.request_id, op=req.op, target_id=req.target_id, **over)

        async with self._one_at_a_time:
            since = self._since_roam_s()
            if since is None:
                return reply(ok=False, reason="roam_running")
            if since < AFTER_ROAM_S:
                return reply(ok=False, reason="roam_just_ended")
            if not self.keeper.known or not self.store.store.available:
                return reply(ok=False, reason="store_down")
            key = (req.op, req.target_id)
            if req.code is not None:
                offer = self._offers.get(key)
                if offer is None or self._mono() > offer.until or not secrets.compare_digest(
                        offer.code.encode(), req.code.strip().lower().encode()):
                    return reply(ok=False, reason="bad_code")
            try:
                said = await (self._unrefuse(req) if req.op == "unrefuse" else self._forget(req))
            except Exception as exc:  # noqa: BLE001 - said in the answer. The place's id stays out of the log
                logger.warning("body_place_not_finished op=%s step=%s err=%s", req.op, "do" if req.code else "ask",
                               type(exc).__name__)
                return reply(ok=False, reason="not_finished" if req.code is not None else "store_down")
            if said.get("ok") and req.code is None:
                code = secrets.token_hex(3)
                self._offers[key] = _Offer(code, self._mono() + CODE_LIVES_S)
                said["code"] = code
            elif said.get("ok"):
                self._offers.pop(key, None)
            return reply(**said)

    async def _unrefuse(self, req: BodyPlaceRequestV1) -> dict[str, Any]:
        if req.code is None:
            there = await asyncio.to_thread(self.store.has_refusal, req.target_id)
            return {"ok": True} if there else {"ok": False, "reason": "unknown_refusal"}
        async with self._db:
            gone = await asyncio.to_thread(self.store.unrefuse, req.target_id)
        self.keeper.refusals.pop(req.target_id, None)
        return {"ok": True, "done": True} if gone else {"ok": False, "reason": "unknown_refusal"}

    async def _forget(self, req: BodyPlaceRequestV1) -> dict[str, Any]:
        holds = await asyncio.to_thread(self.store.holds, req.target_id)
        if holds is None or (req.op == "refuse" and holds.embedding is None):
            return {"ok": False, "reason": "unknown_place"}
        there = await asyncio.gather(*(self._picture_there(sha) for sha in holds.pictures))
        kept = [sha for sha, yes in zip(holds.pictures, there) if yes]
        said: dict[str, Any] = {"ok": True, "looks": holds.looks, "routes": holds.routes, "pictures": len(kept),
                                "since": holds.since}
        if req.code is None:
            said["bets"] = await self._bets(req.target_id, True)
            if req.op == "refuse":
                said["would_catch"], said["looks_total"] = await asyncio.to_thread(
                    self.store.would_catch, req.target_id, holds.embedding, holds.embedding_model,
                    self.keeper.places.threshold)
            return said
        # From here a roam that starts remembers nothing until this is done.
        self.keeper.known = False
        try:
            async with self._db:
                # Side by side: the verb waits 45 s for the answer, and a big place has many pictures.
                await asyncio.gather(*(self._drop_picture(sha) for sha in kept))
                said["bets"] = await self._bets(req.target_id, False)
                refuse = (holds.embedding, holds.embedding_model) if req.op == "refuse" else None
                looks, routes, refusal_id = await asyncio.to_thread(
                    lambda: self.store.forget(req.target_id, pictures=len(kept), refuse=refuse))
                said.update(looks=looks, routes=routes, refusal_id=refusal_id, done=True)
                # The place is gone from the database. Memory drops it even if the rest cannot be read again.
                self.keeper.places.forget(req.target_id)
                stored = await asyncio.to_thread(self.store.read)
                self.keeper.forgot(req.target_id, stored)
                await asyncio.to_thread(lambda: self.store.save_routes(route_rows(self.keeper.routes), replace=True))
        except Exception:
            if not said.get("done"):
                self.keeper.known = True  # nothing in the database changed: the refusals in memory are still true
                raise
            # Done, but the map in memory could not be read again: it stays closed until a start reads it.
            logger.exception("body_place_done_but_not_reread op=%s", req.op)
            return said
        self.keeper.known = True
        return said
