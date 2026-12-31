"""The planner loop: follow the roam's status, plan while it runs, publish steers and decisions.

It reads two channels:
* orion:physical_body:roam:status: what the roam is doing. The planner only steers a roam whose
  newest status is fresh (BODY_ROAM_STATUS_MAX_AGE_S) and whose phase is not idle or ended.
* orion:physical_body:roam:segment: the stored stretches. The planner takes the roam's correlation id
  from them, and after the last one (roam_ended_reason set) fits the speed table once.

* orion:body_place:request: Orion forgets a place, refuses one, or takes a refusal back (forgetting.py). The answer
  goes out on orion:body_place:reply.

Beside the loop, never waited for by a step: a bet on the way Kev chose, its settling when the stored motor trace
covers the step, and the learned routes. A bet that could not be placed or settled is counted, not made up.
Also beside it: every row that names a place is looked up in the database until it is there. Only then is its picture
kept longer. While one is still on its way, nothing can be forgotten: it would land after the answer.

It writes two: a steer on orion:physical_body:roam:request (chooser planner), and every decision on
orion:body_roam:decision.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Coroutine, Optional

from pydantic import ValidationError

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.physical_body_roam import (
    BODY_PLACE_REQUEST_KIND,
    BODY_ROAM_DECISION_KIND,
    PHYSICAL_BODY_ROAM_REQUEST_KIND,
    PHYSICAL_BODY_ROAM_SEGMENT_KIND,
    PHYSICAL_BODY_ROAM_STATUS_KIND,
    BodyPlaceReplyV1,
    BodyPlaceRequestV1,
    BodyRoamDecisionV1,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamSegmentV1,
    PhysicalBodyRoamStatusV1,
)

from app.clients import StageError
from app.planner import Planner, RoamView, StepResult

logger = logging.getLogger("orion-body-roam.service")

STATUS_CHANNEL = "orion:physical_body:roam:status"
SEGMENT_CHANNEL = "orion:physical_body:roam:segment"
REQUEST_CHANNEL = "orion:physical_body:roam:request"
DECISION_CHANNEL = "orion:body_roam:decision"
PLACE_REQUEST_CHANNEL = "orion:body_place:request"
PLACE_REPLY_CHANNEL = "orion:body_place:reply"
# A roam whose status stopped arriving is dropped after this long. One stale_roam decision is stored first.
FORGET_STALE_ROAM_S = 60.0
# The bus waits up to a minute for a stuck connection. A steer is no use that late, so it gets this long.
PUBLISH_TIMEOUT_S = 2.0
# The decision row waits longer: while the bus is stuck no steer can go out, so the loop loses nothing by waiting.
DECISION_PUBLISH_TIMEOUT_S = 30.0

# A bet is settled again once after this long. Else orion-prediction voids it by itself after an hour.
BET_AGAIN_S = 2.0
# sql-writer stores a row a moment after it was sent. All rows on their way are asked for together, this often.
ROWS_ASK_S = 2.0
# A row not there after this long counts as one that did not land (three in a row hold up the map).
ROW_LATE_S = 30.0
# Then it is given up. Its picture's address is remembered for as long as the picture can be there: an hour.
ROW_LOST_S = 600.0
PICTURE_LIVES_S = 3600.0

Publish = Callable[[str, BaseEnvelope], Awaitable[Any]]


@dataclass
class _Sent:
    """A decision row on its way to the database, and the picture that waits for it."""
    place_id: str
    look_sha256: Optional[str]
    picture: Optional[bytes]
    waited_s: float = 0.0


def envelope_correlation_id(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(raw))
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, str(raw))


class RoamService:
    def __init__(self, *, planner: Planner, publish: Publish, source: ServiceRef, enabled: bool,
                 period_s: float, learn: Optional[Callable[[], Awaitable[str]]] = None, learn_delay_s: float = 20.0,
                 save_routes: Optional[Callable[[list[dict[str, Any]]], Awaitable[None]]] = None,
                 reread_routes: Optional[Callable[[], Awaitable[None]]] = None,
                 place_bet: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
                 settle_bet: Optional[Callable[[str, str, str, dict[str, Any]], Awaitable[None]]] = None,
                 rows_stored: Optional[Callable[[list[str]], Awaitable[set[str]]]] = None,
                 mono: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.planner, self.publish, self.source = planner, publish, source
        self.enabled, self.period_s = enabled, period_s
        self._learn, self.learn_delay_s = learn, learn_delay_s
        self._mono, self._sleep = mono, sleep
        self.publish_timeout_s, self.decision_timeout_s = PUBLISH_TIMEOUT_S, DECISION_PUBLISH_TIMEOUT_S
        self.roam: Optional[RoamView] = None
        self._stale_said_for: Optional[str] = None
        self._correlation: dict[str, str] = {}
        self._learned: set[str] = set()
        self._tasks: set[asyncio.Task] = set()
        self._save_routes, self._reread_routes = save_routes, reread_routes
        self._place_bet, self._settle_bet = place_bet, settle_bet
        self._bets: dict[str, tuple[str, asyncio.Task]] = {}   # decision id -> (roam, its placing), until settled
        self._rows_stored = rows_stored
        self._sent: dict[str, _Sent] = {}                      # rows on their way to the database
        self._lost: dict[str, tuple[str, str, float]] = {}     # decision id -> (place, picture address, when given up)
        self._confirming: Optional[asyncio.Task] = None
        self._storing: set[asyncio.Task] = set()               # routes and bets on their way to their stores
        self._stepping = False
        self.beside = {"bets_placed": 0, "bets_settled": 0, "bets_failed": 0, "routes_saved": 0, "routes_failed": 0,
                       "rows_lost": 0}
        # Set by main once the map's tables can be read. None: nothing can be forgotten, and the answer says so.
        self.forgetting: Any = None
        # A roam may be running that this planner has not heard of yet, so a start counts as one just seen.
        self._roam_seen_mono = mono()
        self.counts: dict[str, int] = {}
        self.last_decision: Optional[dict[str, Any]] = None
        self.last_learn: Optional[str] = None

    # ------------------------------------------------------------ bus in
    async def on_envelope(self, env: BaseEnvelope) -> None:
        if env.kind == PHYSICAL_BODY_ROAM_STATUS_KIND:
            await self.on_status(env)
        elif env.kind == PHYSICAL_BODY_ROAM_SEGMENT_KIND:
            await self.on_segment(env)
        elif env.kind == BODY_PLACE_REQUEST_KIND:
            self._beside_the_loop(self.on_place_request(env))  # it can take seconds: the car's status must not wait

    def _beside_the_loop(self, work: Coroutine[Any, Any, None]) -> asyncio.Task:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _to_a_store(self, work: Coroutine[Any, Any, Any]) -> asyncio.Task:
        task = self._beside_the_loop(work)
        self._storing.add(task)
        task.add_done_callback(self._storing.discard)
        return task

    def still_storing(self) -> bool:
        """Something that can name a place is on its way: a look, its row, its picture, a route or a bet."""
        return self._stepping or bool(self._sent) or bool(self._storing) or self.planner.pictures_moving

    def lost_pictures(self, place_id: str) -> list[str]:
        """Addresses of this place's looks whose rows never reached the database. Their pictures may still be there."""
        now = self._mono()
        self._lost = {i: x for i, x in self._lost.items() if now - x[2] <= PICTURE_LIVES_S}
        return [sha for place, sha, _ in self._lost.values() if place == place_id]

    async def _confirm_rows(self) -> None:
        """Ask for the rows on their way until each is there or given up."""
        while self._sent:
            await self._sleep(ROWS_ASK_S)
            asked = list(self._sent)
            try:
                there = await self._rows_stored(asked)
            except Exception as exc:  # noqa: BLE001 - not there, as far as anybody can say
                logger.warning("roam_rows_not_checked n=%s err=%s", len(asked), type(exc).__name__)
                there = set()
            keeper = self.planner.keeper
            for i in asked:
                row = self._sent[i]
                before, row.waited_s = row.waited_s, row.waited_s + ROWS_ASK_S
                if i in there:
                    del self._sent[i]
                    keeper.row_landed()
                    if row.picture is not None:
                        self.planner.keep(row.picture)
                    continue
                if before < ROW_LATE_S <= row.waited_s:
                    keeper.row_did_not_land()
                if row.waited_s >= ROW_LOST_S:
                    del self._sent[i]
                    self.beside["rows_lost"] += 1
                    if row.look_sha256:
                        self._lost[i] = (row.place_id, row.look_sha256, self._mono())

    async def settle_tasks(self) -> None:
        """Wait for everything started beside the loop."""
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    def since_roam_s(self) -> Optional[float]:
        """Seconds since a roam was last seen, or None while one runs."""
        now = self._mono()
        if self.roam is not None and self.roam.age_s(now) <= FORGET_STALE_ROAM_S:
            return None
        return now - self._roam_seen_mono

    async def on_place_request(self, env: BaseEnvelope) -> None:
        try:
            req = BodyPlaceRequestV1.model_validate(env.payload or {})
        except ValidationError as exc:
            logger.warning("body_place_request_invalid fields=%s", [".".join(map(str, e["loc"])) for e in exc.errors()][:5])
            return
        if self.forgetting is None:
            answer = BodyPlaceReplyV1(request_id=req.request_id, op=req.op, target_id=req.target_id, ok=False,
                                      reason="store_down")
        else:
            answer = await self.forgetting.answer(req)
        logger.info("body_place_answered op=%s ok=%s done=%s reason=%s", req.op, answer.ok, answer.done, answer.reason)
        await self._publish(PLACE_REPLY_CHANNEL, answer.kind, answer.model_dump(mode="json"), req.correlation_id,
                            self.decision_timeout_s)

    async def on_status(self, env: BaseEnvelope) -> None:
        try:
            status = PhysicalBodyRoamStatusV1.model_validate(env.payload or {})
        except ValidationError as exc:
            logger.warning("roam_status_invalid err=%s", str(exc)[:200])
            return
        if not status.roam_id or status.phase in ("idle", "ended"):
            if self.roam is not None and (not status.roam_id or status.roam_id == self.roam.roam_id):
                logger.info("roam_over roam_id=%s phase=%s reason=%s", self.roam.roam_id, status.phase,
                            status.ended_reason)
                self.roam = None
                self._roam_seen_mono = self._mono()
            return
        now = self._roam_seen_mono = self._mono()
        self.planner.keeper.status(status.roam_id, status.observed_at, status.left, status.right)
        if self.roam is None or self.roam.roam_id != status.roam_id:
            logger.info("roam_seen roam_id=%s started_by=%s", status.roam_id, status.started_by)
            # The first status may already name decisions that got the car stuck (this planner restarted in the roam).
            # Starting from none lets take_status see them as new, and say that it does not hold them.
            self.roam = RoamView(status=status.model_copy(update={"stuck_decision_ids": []}), received_mono=now,
                                 correlation_id=self._correlation.get(status.roam_id))
            if self.forgetting is not None:
                self.forgetting.roam_began()
        self.roam.take_status(status, now)
        self._stale_said_for = None

    async def on_segment(self, env: BaseEnvelope) -> None:
        try:
            seg = PhysicalBodyRoamSegmentV1.model_validate(env.payload or {})
        except ValidationError:
            return  # sql-writer rejects and reports it; the planner only reads two fields
        self._correlation[seg.roam_id] = seg.correlation_id
        if self.roam is not None and self.roam.roam_id == seg.roam_id:
            self.roam.correlation_id = seg.correlation_id
        settled = self.planner.keeper.segment(seg.model_dump())
        if settled.routes and self._save_routes is not None:
            self._to_a_store(self._keep_routes(settled.routes))
        for decision_id, result, outcome, detail in settled.bets:
            if decision_id in self._bets:
                self._to_a_store(self._settle(decision_id, result, outcome, detail))
        if seg.roam_ended_reason is not None and seg.roam_id not in self._learned:
            self._learned.add(seg.roam_id)
            self._beside_the_loop(self._after_roam(seg.roam_id))

    async def _keep_routes(self, rows: list[dict[str, Any]]) -> None:
        try:
            await self._save_routes(rows)
            self.beside["routes_saved"] += len(rows)
        except Exception as exc:  # noqa: BLE001 - worked out again from the stored rows after the roam and at a start
            self.beside["routes_failed"] += len(rows)
            logger.warning("roam_routes_not_saved n=%s err=%s", len(rows), type(exc).__name__)

    async def _bet(self, bet: dict[str, Any]) -> bool:
        try:
            await self._place_bet(bet)
            self.beside["bets_placed"] += 1
            return True
        except Exception as exc:  # noqa: BLE001 - no bet is no bet: the guess is still on the decision row
            self.beside["bets_failed"] += 1
            logger.warning("roam_bet_not_placed bet_id=%s err=%s", bet["bet_id"], str(exc)[:160])
            return False

    async def _settle(self, decision_id: str, result: str, outcome: str, detail: dict[str, Any]) -> None:
        if not await self._bets.pop(decision_id)[1]:
            return
        for last in (False, True):
            try:
                await self._settle_bet(f"car-{decision_id}", result, outcome, detail)
                self.beside["bets_settled"] += 1
                return
            except StageError as exc:
                if last:
                    self.beside["bets_failed"] += 1
                    logger.warning("roam_bet_not_settled decision_id=%s err=%s", decision_id, str(exc)[:160])
                else:
                    await self._sleep(BET_AGAIN_S)

    async def _after_roam(self, roam_id: str) -> None:
        # sql-writer stores the last segment a moment after the Pi sends it.
        await self._sleep(self.learn_delay_s)
        # A bet nobody will settle now: its place was forgotten, or its roam is no longer followed. The service voids it.
        self._bets = {i: x for i, x in self._bets.items() if x[0] != roam_id}
        if self._reread_routes is not None and self.since_roam_s() is not None:
            try:
                await self._reread_routes()
            except Exception as exc:  # noqa: BLE001 - the routes in memory stay, a start reads them again
                logger.warning("roam_routes_not_reread roam_id=%s err=%s", roam_id, type(exc).__name__)
        if self._learn is None:
            return
        try:
            self.last_learn = await self._learn()
            logger.info("roam_learned roam_id=%s\n%s", roam_id, self.last_learn)
        except Exception as exc:  # noqa: BLE001 - the fit can be run by hand later
            self.last_learn = f"fit failed: {type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("roam_learn_failed roam_id=%s err=%s", roam_id, self.last_learn)

    # ------------------------------------------------------------ bus out
    async def _publish(self, channel: str, kind: str, payload: Any, correlation_id: str,
                       timeout_s: float) -> None:
        env = BaseEnvelope(kind=kind, source=self.source, correlation_id=envelope_correlation_id(correlation_id),
                           payload=payload)
        await asyncio.wait_for(self.publish(channel, env), timeout_s)

    async def emit(self, result: StepResult) -> None:
        """The steer first (it is what the car waits for), then the decision row. When the bus did not
        confirm the steer, the row keeps Kev's choice, claims no steer and says steer_unconfirmed: it may
        or may not have reached the car. The Pi's segment names the decisions whose steer it took."""
        d: BodyRoamDecisionV1 = result.decision
        if result.steer is not None:
            req: PhysicalBodyRoamRequestV1 = result.steer
            try:
                await self._publish(REQUEST_CHANNEL, PHYSICAL_BODY_ROAM_REQUEST_KIND, req.model_dump(mode="json"), d.correlation_id,
                                    self.publish_timeout_s)
            except Exception as exc:  # noqa: BLE001 - the row below is the record of it
                logger.warning("roam_steer_unconfirmed roam_id=%s decision_id=%s err=%s", d.roam_id, d.decision_id,
                               type(exc).__name__)
                d = d.model_copy(update={"bias": None, "pace": None, "outcome": "steer_unconfirmed"})
            else:
                bet = self.planner.keeper.bet(d) if self._place_bet is not None else None
                if bet is not None:
                    self._bets[d.decision_id] = (d.roam_id, self._to_a_store(self._bet(bet)))
        if d.place_id and self._rows_stored is not None:
            # Before it is sent. Also when the bus then says no: a message whose sending timed out can still arrive.
            self._sent[d.decision_id] = _Sent(d.place_id, d.look_sha256, result.picture)
            if self._confirming is None or self._confirming.done():
                self._confirming = self._beside_the_loop(self._confirm_rows())
        try:
            await self._publish(DECISION_CHANNEL, BODY_ROAM_DECISION_KIND, d.message(), d.correlation_id,
                                self.decision_timeout_s)
        except Exception:
            # The row is gone. Counted, so /health shows it; the loop logs the error.
            self.counts["decision_not_sent"] = self.counts.get("decision_not_sent", 0) + 1
            raise
        self.counts[d.outcome] = self.counts.get(d.outcome, 0) + 1
        self.last_decision = {"decision_id": d.decision_id, "roam_id": d.roam_id, "outcome": d.outcome,
                              "chosen": d.chosen, "pace": d.pace, "bias": d.bias, "timings_ms": d.timings_ms,
                              "decided_at": d.decided_at.isoformat()}
        logger.info("roam_decision roam_id=%s outcome=%s chosen=%s pace=%s timings_ms=%s", d.roam_id, d.outcome,
                    d.chosen, d.pace, d.timings_ms)

    # ------------------------------------------------------------ the loop
    async def tick(self) -> Optional[StepResult]:
        """One pass. Returns the step it ran, or None when there was nothing to plan."""
        roam = self.roam
        if not self.enabled or roam is None or not roam.active():
            return None
        age = roam.age_s(self._mono())
        if age > self.planner.cfg.status_max_age_s:
            if age > FORGET_STALE_ROAM_S:
                logger.warning("roam_forgotten roam_id=%s status_age_s=%.0f", roam.roam_id, age)
                self.roam = None
                self._roam_seen_mono = self._mono()
                return None
            if self._stale_said_for == roam.roam_id:
                return None  # said once; no row every three seconds for a car that went quiet
            self._stale_said_for = roam.roam_id
        self._stepping = True
        try:
            result = await self.planner.step(
                roam, current=lambda: self.roam if self.roam is not None and self.roam.roam_id == roam.roam_id else None)
            await self.emit(result)
        finally:
            self._stepping = False
        return result

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            started = self._mono()
            try:
                await self.tick()
            except Exception:  # noqa: BLE001 - one bad pass must not stop the planner
                logger.exception("roam_tick_failed")
            wait = max(0.0, self.period_s - (self._mono() - started))
            try:
                await asyncio.wait_for(stop.wait(), timeout=wait if wait > 0 else 0.01)
            except asyncio.TimeoutError:
                pass
