"""The planner loop: follow the roam's status, plan while it runs, publish steers and decisions.

It reads two channels:
* orion:physical_body:roam:status: what the roam is doing. The planner only steers a roam whose
  newest status is fresh (BODY_ROAM_STATUS_MAX_AGE_S) and whose phase is not idle or ended.
* orion:physical_body:roam:segment: the stored stretches. The planner takes the roam's correlation id
  from them, and after the last one (roam_ended_reason set) fits the speed table once.

It writes two: a steer on orion:physical_body:roam:request (chooser planner), and every decision on
orion:body_roam:decision.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Awaitable, Callable, Optional

from pydantic import ValidationError

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.physical_body_roam import (
    BODY_ROAM_DECISION_KIND,
    PHYSICAL_BODY_ROAM_REQUEST_KIND,
    PHYSICAL_BODY_ROAM_SEGMENT_KIND,
    PHYSICAL_BODY_ROAM_STATUS_KIND,
    BodyRoamDecisionV1,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamSegmentV1,
    PhysicalBodyRoamStatusV1,
)

from app.planner import Planner, RoamView, StepResult

logger = logging.getLogger("orion-body-roam.service")

STATUS_CHANNEL = "orion:physical_body:roam:status"
SEGMENT_CHANNEL = "orion:physical_body:roam:segment"
REQUEST_CHANNEL = "orion:physical_body:roam:request"
DECISION_CHANNEL = "orion:body_roam:decision"
# A roam whose status stopped arriving is dropped after this long. One stale_roam decision is stored first.
FORGET_STALE_ROAM_S = 60.0
# The bus waits up to a minute for a stuck connection. A steer is no use that late, so it gets this long.
PUBLISH_TIMEOUT_S = 2.0
# The decision row waits longer: while the bus is stuck no steer can go out, so the loop loses nothing by waiting.
DECISION_PUBLISH_TIMEOUT_S = 30.0

Publish = Callable[[str, BaseEnvelope], Awaitable[Any]]


def envelope_correlation_id(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(raw))
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, str(raw))


class RoamService:
    def __init__(self, *, planner: Planner, publish: Publish, source: ServiceRef, enabled: bool,
                 period_s: float, learn: Optional[Callable[[], Awaitable[str]]] = None, learn_delay_s: float = 20.0,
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
        self._learn_tasks: set[asyncio.Task] = set()
        self.counts: dict[str, int] = {}
        self.last_decision: Optional[dict[str, Any]] = None
        self.last_learn: Optional[str] = None

    # ------------------------------------------------------------ bus in
    async def on_envelope(self, env: BaseEnvelope) -> None:
        if env.kind == PHYSICAL_BODY_ROAM_STATUS_KIND:
            await self.on_status(env)
        elif env.kind == PHYSICAL_BODY_ROAM_SEGMENT_KIND:
            await self.on_segment(env)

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
            return
        now = self._mono()
        if self.roam is not None and self.roam.roam_id == status.roam_id:
            self.roam.status, self.roam.received_mono = status, now
        else:
            logger.info("roam_seen roam_id=%s started_by=%s", status.roam_id, status.started_by)
            self.roam = RoamView(status=status, received_mono=now,
                                 correlation_id=self._correlation.get(status.roam_id))
        self._stale_said_for = None

    async def on_segment(self, env: BaseEnvelope) -> None:
        try:
            seg = PhysicalBodyRoamSegmentV1.model_validate(env.payload or {})
        except ValidationError:
            return  # sql-writer rejects and reports it; the planner only reads two fields
        self._correlation[seg.roam_id] = seg.correlation_id
        if self.roam is not None and self.roam.roam_id == seg.roam_id:
            self.roam.correlation_id = seg.correlation_id
        if seg.roam_ended_reason is not None and seg.roam_id not in self._learned and self._learn is not None:
            self._learned.add(seg.roam_id)
            task = asyncio.create_task(self._learn_later(seg.roam_id))
            self._learn_tasks.add(task)
            task.add_done_callback(self._learn_tasks.discard)

    async def _learn_later(self, roam_id: str) -> None:
        # sql-writer stores the last segment a moment after the Pi sends it.
        await self._sleep(self.learn_delay_s)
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
                           payload=payload.model_dump(mode="json"))
        await asyncio.wait_for(self.publish(channel, env), timeout_s)

    async def emit(self, result: StepResult) -> None:
        """The steer first (it is what the car waits for), then the decision row. When the bus did not
        confirm the steer, the row keeps Kev's choice, claims no steer and says steer_unconfirmed: it may
        or may not have reached the car. The Pi's segment names the decisions whose steer it took."""
        d: BodyRoamDecisionV1 = result.decision
        if result.steer is not None:
            req: PhysicalBodyRoamRequestV1 = result.steer
            try:
                await self._publish(REQUEST_CHANNEL, PHYSICAL_BODY_ROAM_REQUEST_KIND, req, d.correlation_id,
                                    self.publish_timeout_s)
            except Exception as exc:  # noqa: BLE001 - the row below is the record of it
                logger.warning("roam_steer_unconfirmed roam_id=%s decision_id=%s err=%s", d.roam_id, d.decision_id,
                               type(exc).__name__)
                d = d.model_copy(update={"bias": None, "pace": None, "outcome": "steer_unconfirmed"})
        try:
            await self._publish(DECISION_CHANNEL, BODY_ROAM_DECISION_KIND, d, d.correlation_id,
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
                return None
            if self._stale_said_for == roam.roam_id:
                return None  # said once; no row every three seconds for a car that went quiet
            self._stale_said_for = roam.roam_id
        result = await self.planner.step(
            roam, current=lambda: self.roam if self.roam is not None and self.roam.roam_id == roam.roam_id else None)
        await self.emit(result)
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
