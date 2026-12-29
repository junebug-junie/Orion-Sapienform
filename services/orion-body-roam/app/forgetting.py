"""Orion forgets a place, refuses one for good, or takes a refusal back.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8. Two steps. A request without a code changes
nothing: it says what would go and gives a code. The same request with that code does it. There is no undo.

A refusal goes by likeness. It gets a code only when its reach was worked out from the looks' own numbers, every one (Orion,
2026-12-29): a look that kept none is counted by the middle of its place, and that is a stand-in. Such looks are from before
the map, from after its end, or never stored. One that its middle puts outside does not close it, but is counted and said. No setting opens this. The place can be forgotten.

Order: memory closes first, so that a roam that starts now remembers nothing. Then the pictures and the bets go, in
their own services (the pictures while the database still knows their addresses), then one database transaction, then memory reads the database again and opens. A failure on the way
answers not_finished and keeps the code, so the same request can finish the job. Nothing is said to be gone that is not.
Something of the place can still arrive while it goes: a look sql-writer stored late, or a stretch the Pi sent again. The
steps that are still open are dropped first, so a late stretch makes no route. A late look found after the deletion is
not_finished too, and the same request deletes it.

When the database breaks off during the transaction, nobody knows whether it happened. Then only the database can say:
memory stays closed until it was read again, by the next request or by the task beside it.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Optional

from orion.schemas.physical_body_roam import BodyPlaceReplyV1, BodyPlaceRequestV1

from app.clients import PictureKeyError
from app.map_keeper import MapKeeper, route_rows
from app.map_store import MapStore

logger = logging.getLogger("orion-body-roam.forgetting")

CODE_LIVES_S = 1800.0
# sql-writer stores the last looks of a roam a moment after it ends. Rows that are known to be on their way are waited
# for by name (still_storing). This is for what the planner cannot see: the last stretch of driving.
AFTER_ROAM_S = 30.0
# Memory that could not be read again is tried again after 5 s, 10 s, 20 s ... then every 5 minutes.
REOPEN_FIRST_S, REOPEN_MAX_S = 5.0, 300.0
GONE, THERE = "gone", "there"
COUNTS = ("looks", "routes", "pictures", "bets", "since")


@dataclass
class _Offer:
    """What the first call said, and what became of it."""
    code: str
    until: float
    said: dict[str, Any] = field(default_factory=dict)
    refusal_id: Optional[str] = None  # chosen here, so that a refusal whose commit was not confirmed can be looked up
    tried: bool = False               # its write was sent to the database
    checked: bool = False             # refuse: the gate was asked again before anything went
    went: bool = False                # and it happened. A later try only takes away what came after it


@dataclass
class _Gone:
    """What went of one place, over all tries. It outlives the code: a new code goes on where the old one stopped."""
    asked: set[str] = field(default_factory=set)    # pictures whose deletion was sent, and may have happened
    dropped: set[str] = field(default_factory=set)  # of those: known to be gone
    bets: int = 0                                   # bets known to be gone
    bets_before: Optional[int] = None               # how many there were when a deletion was sent that nobody confirmed
    noted: int = 0                                  # of the pictures: already in a stored receipt
    receipt: Optional[tuple[str, int]] = None       # its id and what noted becomes, while nobody confirmed that it is stored
    tried: bool = False                             # the deletion of the rows was sent

    @property
    def any(self) -> bool:
        return bool(self.asked or self.bets or self.bets_before is not None or self.tried)


@dataclass(frozen=True)
class _Closed:
    """Memory is closed until the database was read again. place_id: the place whose deletion was sent, if any."""
    place_id: Optional[str]


class Forgetting:
    def __init__(self, *, keeper: MapKeeper, store: MapStore, picture_there: Callable[[str], Awaitable[bool]],
                 drop_picture: Callable[[str], Awaitable[None]], bets: Callable[[str, bool], Awaitable[int]],
                 since_roam_s: Callable[[], Optional[float]], db_lock: asyncio.Lock,
                 still_storing: Callable[[], bool] = lambda: False,
                 lost_pictures: Callable[[str], Iterable[str]] = lambda _place: (),
                 has_picture_key: Callable[[], bool] = lambda: True,
                 mono: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        """since_roam_s: None while a roam runs, else the seconds since one was last seen. still_storing: something a
        roam left is still on its way to a store. lost_pictures: addresses of this place's looks whose rows never
        reached the database."""
        self.keeper, self.store = keeper, store
        self._picture_there, self._drop_picture, self._bets = picture_there, drop_picture, bets
        self._since_roam_s, self._mono, self._db, self._sleep = since_roam_s, mono, db_lock, sleep
        self._still_storing, self._lost_pictures, self._has_picture_key = still_storing, lost_pictures, has_picture_key
        self._offers: dict[tuple[str, str], _Offer] = {}
        self._gone: dict[str, _Gone] = {}  # by place, until its deletion is done
        self._one_at_a_time = asyncio.Lock()
        self._closed: Optional[_Closed] = None
        self._reopener: Optional[asyncio.Task] = None

    def roam_began(self) -> None:
        """What was offered may no longer be what is stored."""
        self._offers.clear()

    def stop(self) -> None:
        if self._reopener is not None:
            self._reopener.cancel()

    def _half_way(self, req: BodyPlaceRequestV1) -> bool:
        """An earlier try may have changed something and did not finish, so "nothing changed" would not be true."""
        offer = self._offers.get((req.op, req.target_id))
        gone = self._gone.get(req.target_id) if req.op != "unrefuse" else None
        return bool((offer is not None and offer.tried) or (gone is not None and gone.any))

    async def answer(self, req: BodyPlaceRequestV1) -> BodyPlaceReplyV1:
        def reply(**over: Any) -> BodyPlaceReplyV1:
            return BodyPlaceReplyV1(request_id=req.request_id, op=req.op, target_id=req.target_id, **over)

        async with self._one_at_a_time:
            if self._closed is not None:
                await self._reopen()
            # No await between these checks and known = False: a roam that starts after them names nothing.
            since = self._since_roam_s()
            if since is None:
                return reply(ok=False, reason="roam_running")
            if since < AFTER_ROAM_S or self._still_storing():
                return reply(ok=False, reason="roam_just_ended")
            if not self.keeper.known or not self.store.store.available:
                return reply(ok=False, reason="not_finished" if self._half_way(req) else "store_down")
            key, offer = (req.op, req.target_id), None
            if req.code is not None:
                offer = self._offers.get(key)
                if offer is None or self._mono() > offer.until or not secrets.compare_digest(
                        offer.code.encode(), req.code.strip().lower().encode()):
                    return reply(ok=False, reason="bad_code")
                self.keeper.known = False
                if req.op != "unrefuse":
                    self.keeper.drop_steps()
            try:
                if offer is None:
                    said = await (self._ask_unrefuse(req) if req.op == "unrefuse" else self._ask(req))
                else:
                    said = await (self._unrefuse(req, offer) if req.op == "unrefuse" else self._forget(req, offer))
            except PictureKeyError:
                logger.warning("body_place_picture_key op=%s step=%s", req.op, "do" if req.code else "ask")
                return reply(ok=False, reason="not_finished_picture_key" if self._half_way(req) else "picture_key")
            except Exception as exc:  # noqa: BLE001 - said in the answer. The place's id stays out of the log
                logger.warning("body_place_not_finished op=%s step=%s err=%s", req.op, "do" if req.code else "ask",
                               type(exc).__name__)
                return reply(ok=False, reason="not_finished" if offer is not None or self._half_way(req) else "store_down")
            finally:
                if offer is not None and self._closed is None:
                    self.keeper.known = True  # memory and the database say the same
            if said.get("ok") and offer is None:
                offer = _Offer(secrets.token_hex(3), self._mono() + CODE_LIVES_S, {k: said.get(k) for k in COUNTS},
                               f"refusal-{uuid.uuid4().hex[:12]}" if req.op == "refuse" else None)
                self._offers[key] = offer
                said["code"] = offer.code
            elif said.get("ok"):
                self._offers.pop(key, None)
                if req.op != "unrefuse":
                    self._gone.pop(req.target_id, None)
            return reply(**said)

    # ------------------------------------------------------------ the first call
    async def _ask_unrefuse(self, req: BodyPlaceRequestV1) -> dict[str, Any]:
        there = await asyncio.to_thread(self.store.has_refusal, req.target_id)
        return {"ok": True} if there else {"ok": False, "reason": "unknown_refusal"}

    async def _kept(self, place_id: str, stored: Iterable[str]) -> list[str]:
        """The addresses of this place's pictures that are still there."""
        shas = list(dict.fromkeys([*stored, *self._lost_pictures(place_id)]))
        there = await asyncio.gather(*(self._picture_there(sha) for sha in shas))
        return [sha for sha, yes in zip(shas, there) if yes]

    async def _reach(self, place_id: str, holds: Any) -> tuple[Any, bool]:
        """How far a refusal of this place reaches, and whether that was worked out from the looks' own numbers."""
        reach = await asyncio.to_thread(self.store.reach, place_id, holds.embedding, holds.embedding_model,
                                        self.keeper.places.threshold)
        # A place's own looks without numbers are caught by its middle, so they are in the first count. No stored look
        # at all: its rows were lost, and nothing says what its looks were either.
        return reach, not (reach.caught_by_middle or reach.looks_not_compared or not holds.looks)

    async def _ask(self, req: BodyPlaceRequestV1) -> dict[str, Any]:
        holds = await asyncio.to_thread(self.store.holds, req.target_id)
        if holds is None or (req.op == "refuse" and holds.embedding is None):
            return {"ok": False, "reason": "unknown_place"}
        if req.op == "refuse":
            reach, own_numbers = await self._reach(req.target_id, holds)
            if not own_numbers:
                return {"ok": False, "reason": "looks_without_numbers", "looks": holds.looks, "reach": reach}
        kept = await self._kept(req.target_id, holds.pictures)
        if kept and not self._has_picture_key():
            raise PictureKeyError("no key for the picture store")
        said: dict[str, Any] = {"ok": True, "looks": holds.looks, "routes": holds.routes, "pictures": len(kept),
                                "since": holds.since, "bets": await self._bets(req.target_id, True)}
        said["other_routes"] = holds.other_routes
        if req.op == "refuse":
            said["reach"] = reach
        return said

    # ------------------------------------------------------------ the second call
    async def _unrefuse(self, req: BodyPlaceRequestV1, offer: _Offer) -> dict[str, Any]:
        done, before = {"ok": True, "done": True}, offer.tried
        try:
            async with self._db:
                self._closed, offer.tried = _Closed(None), True
                gone = await asyncio.to_thread(self.store.unrefuse, req.target_id)
        except Exception:
            if await self._reopen() and req.target_id not in self.keeper.refusals:
                return done  # it happened, and only the answer was lost
            raise
        self.keeper.refusals.pop(req.target_id, None)
        self._closed = None
        return done if gone or before else {"ok": False, "reason": "unknown_refusal"}

    async def _forget(self, req: BodyPlaceRequestV1, offer: _Offer) -> dict[str, Any]:
        place, refuses = req.target_id, req.op == "refuse"
        done = {**offer.said, "ok": True, "done": True, "refusal_id": offer.refusal_id}
        holds = await asyncio.to_thread(self.store.holds, place)
        if offer.tried and refuses and not offer.went:
            offer.went = await asyncio.to_thread(self.store.has_refusal, offer.refusal_id)  # its answer may be lost
        if holds is None:
            # An earlier try with this code did it.
            if offer.went or (offer.tried and not refuses):
                return done
            return {"ok": False, "reason": "unknown_place"}
        gone = self._gone.setdefault(place, _Gone())
        if gone.receipt is not None:
            if await asyncio.to_thread(self.store.has_receipt, gone.receipt[0]):
                # The deletion happened and only its answer was lost. What is there now came after it.
                gone.noted = gone.receipt[1]
                offer.went = offer.went or (offer.tried and not refuses)
            gone.receipt = None
        if refuses and not offer.went and holds.embedding is None:
            return {"ok": False, "reason": "unknown_place"}
        if refuses and not offer.checked and not offer.went:
            # A row can be stored between the two calls. Only before the first try: a refusal that began must be able to end.
            reach, own_numbers = await self._reach(place, holds)
            if not own_numbers:
                return {"ok": False, "reason": "looks_without_numbers", "looks": holds.looks, "reach": reach}
            offer.checked = True
        kept = await self._kept(place, holds.pictures)
        gone.dropped |= gone.asked - set(kept)  # an earlier try deleted it, and only the answer was lost

        async def drop(sha: str) -> None:
            earlier = sha in gone.asked
            gone.asked.add(sha)
            try:
                await self._drop_picture(sha)
            except PictureKeyError:
                if not earlier:
                    gone.asked.discard(sha)  # the store refused, so this one is still there
                raise
            gone.dropped.add(sha)

        try:
            async with self._db:
                # Side by side: the verb waits 45 s for the answer, and a big place has many pictures.
                # Every one is tried before the first failure is raised, so that what went is counted.
                failed = [e for e in await asyncio.gather(*(drop(sha) for sha in kept), return_exceptions=True) if e is not None]
                if failed:
                    # A key that is not taken needs a hand, and another try does not: it is the one to say.
                    raise next((e for e in failed if isinstance(e, PictureKeyError)), failed[0])
                before = await self._bets(place, True)
                if gone.bets_before is not None:
                    gone.bets += max(0, gone.bets_before - before)  # what the unconfirmed deletion took
                gone.bets_before = before
                gone.bets += await self._bets(place, False)
                gone.bets_before = None
                offer.said.update(pictures=len(gone.dropped), bets=gone.bets)
                if not offer.went:
                    offer.said.update(since=holds.since)
                done.update(offer.said)
                refuse = (holds.embedding, holds.embedding_model) if refuses and not offer.went else None
                receipt = f"forgot-{uuid.uuid4().hex[:12]}"
                gone.receipt = (receipt, len(gone.dropped))
                self._closed, offer.tried, gone.tried = _Closed(place), True, True
                looks, routes, _ = await asyncio.to_thread(
                    lambda: self.store.forget(place, pictures=len(gone.dropped) - gone.noted, refuse=refuse,
                                              refusal_id=offer.refusal_id, forgotten_id=receipt))
                gone.noted, gone.receipt = len(gone.dropped), None
            if not offer.went:
                offer.went = True
                offer.said.update(looks=looks, routes=routes)
                done.update(offer.said)
        except Exception:
            if self._closed is None:
                raise  # nothing was sent to the database, so what memory holds is still true
            if await self._reopen() == GONE:
                return done
            raise
        # The place is gone from the database. Memory drops it even if the rest cannot be read again now.
        self.keeper.places.forget(place)
        if await self._reopen() == THERE:
            raise RuntimeError("something of the place arrived after it was deleted")
        return done

    # ------------------------------------------------------------ memory after a write
    async def _reopen(self) -> Optional[str]:
        """Read the database again and open memory. gone or there: what became of the place. None: it could not be
        read. Then memory stays closed, and a task beside this keeps trying."""
        closed = self._closed
        if closed is None:
            return THERE
        try:
            async with self._db:
                gone = closed.place_id is not None and await asyncio.to_thread(self.store.holds, closed.place_id) is None
                stored = await asyncio.to_thread(self.store.read)
                if gone:
                    self.keeper.forgot(closed.place_id, stored)
                    rows = route_rows(self.keeper.routes)
                    try:
                        await asyncio.to_thread(lambda: self.store.save_routes(rows, replace=True))
                    except Exception as exc:  # noqa: BLE001 - a read copy, without the place: written again after a roam
                        logger.warning("house_map_routes_not_saved err=%s", type(exc).__name__)
                else:
                    self.keeper.take_refusals(stored)
                    if closed.place_id is not None:
                        self.keeper.take_routes(stored.all_routes())
        except Exception as exc:  # noqa: BLE001 - closed is the safe side. Tried again
            logger.warning("body_place_memory_stays_closed err=%s", type(exc).__name__)
            if self._reopener is None or self._reopener.done():
                self._reopener = asyncio.create_task(self._keep_reopening())
            return None
        self._closed, self.keeper.known = None, True
        return GONE if gone else THERE

    async def _keep_reopening(self) -> None:
        delay = REOPEN_FIRST_S
        while self._closed is not None:
            await self._sleep(delay)
            async with self._one_at_a_time:
                await self._reopen()
            delay = min(delay * 2, REOPEN_MAX_S)
        logger.info("body_place_memory_open_again")
