"""One model call of a commissioned run, through every gate (issue #5159, step 7b; issue #5619).

Order: Prime's saved state, the lane rule (R33), the counter (share, band, day, then the hour for this one call), the body's bid, then cortex and the GPU
pool. The first no ends the attempt. A no is ``Wait``: no model ran, nothing is billed, and the run asks again later. ``Lost`` means that a model may have run and
there is no reply to use. That call is billed.

A run plans its calls before its first one (``plan``), so it never starts work it has no calls for. The plan is found again by the run's id, so a restart does not
plan twice. A planned call that was given back after a no is replaced one at a time.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AbstractContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from app.call_budget_sweeper import SESSION_LIMITS_SQL, _connect
from app.exploration_pick import _whole, gateway_reply
from orion.core.bus.async_service import RpcPublishedToNobody
from orion.exploration.call_budget import CallBudgetConfig, PostgresCallBudget, guard_reserved_call
from orion.exploration.lane_rule import LANE_FULL_SQL, LaneRule, lane_rule
from orion.physiology.binding import bind_verdict
from orion.schemas.grammar import ActCostV2
from orion.schemas.physiology_want import WantV1, WantWindowV1

logger = logging.getLogger("orion-durable-runs.commission")

FAMILY, PRODUCER = "explore.investigation", "orion-durable-runs.exploration_commission.binding"
ROUTE = "commission"                        # its own pool class: the lanes below and no other, so never chat's card
BAND, TIER = 3, 2
LANES = ["fast", "agent", "agent-gpu2"]     # config/physiology/families.yaml explore.investigation
SEAT_WAIT_SEC = 60.0
CALL_MAX_SEC = 120.0                        # the verbs' own limit, and what the want states as its cost
RPC_TIMEOUT_SEC = 240.0
MAX_TOKENS = 1200


class Wait(Exception):
    """Not now, and why. No model ran."""


class Lost(Exception):
    """The call was sent and gave nothing to use."""


@dataclass(frozen=True)
class Reply:
    text: str
    served_by: Optional[str]


def lane_full(conn: Any, rule: LaneRule) -> Optional[str]:
    """Why this lane takes no exploration call now, or None. An unread pool is a no: ``lane_unread``."""
    try:
        cur = conn.execute(LANE_FULL_SQL, rule.params)
        row = cur.fetchone()
        return rule.why_full(None if row is None else dict(zip([c.name for c in cur.description], row)))
    except Exception as exc:  # noqa: BLE001
        return f"lane_unread: {type(exc).__name__}"


class CommissionCalls:
    def __init__(self, dsn: Callable[[], str], share: int, *, market: Callable[[], Any], call: Callable[..., Awaitable[dict[str, Any]]],
                 prime_no: Callable[[], Awaitable[Optional[str]]], connect: Callable[[str], AbstractContextManager[Any]] = _connect,
                 budget: Callable[..., Any] = PostgresCallBudget, lane: Callable[[Any], Optional[str]] | None = None,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.dsn, self.share, self._market, self._call, self._prime_no = dsn, share, market, call, prime_no
        self._connect, self._budget, self.now = connect, budget, now
        self._lane = lane or (lambda conn: lane_full(conn, lane_rule(ROUTE)))

    @asynccontextmanager
    async def _counter(self):
        def start() -> tuple[Any, Any]:
            holder = self._connect(self.dsn())
            conn = holder.__enter__()
            for sql in SESSION_LIMITS_SQL:
                conn.execute(sql)
            return holder, conn
        holder, conn = await self._counted(start)
        try:
            yield conn, self._budget(conn, CallBudgetConfig(exploration_share=self.share))
        finally:
            await self._after(lambda: holder.__exit__(None, None, None), "closed")

    @staticmethod
    async def _counted(fn: Callable[[], Any]) -> Any:
        """A step with the counter before the call is sent. No counter, no call: the run waits and says so."""
        try:
            return await _whole(fn)
        except Exception as exc:  # noqa: BLE001
            raise Wait(f"counter_unavailable: {type(exc).__name__}") from exc

    @staticmethod
    async def _after(fn: Callable[[], Any], what: str) -> None:
        """A step with the counter after the call. It never costs the run its reply: the sweeper settles what is left open."""
        try:
            await _whole(fn)
        except Exception as exc:  # noqa: BLE001
            logger.warning("commission_call_not_%s err=%s", what, type(exc).__name__)

    async def plan(self, run_id: str, use: str, count: int) -> None:
        async with self._counter() as (_, budget):
            planned, _ = await self._counted(lambda: budget.planned_calls(run_id))
            if not planned:
                self._took(await self._counted(lambda: self._reserve(budget, run_id, use, count)))

    def _reserve(self, budget: Any, run_id: str, use: str, count: int) -> Any:
        return budget.reserve_planned_calls(use, BAND, count, self.now(), caller_ref=f"commission:{run_id}", plan_batch_id=run_id)

    @staticmethod
    def _took(res: Any) -> str:
        if not res.allowed:
            raise Wait(f"counter: {res.reason}")
        return res.call_ids[0]

    async def give_back(self, run_id: str) -> int:
        """The calls this run planned and did not send. The sweeper would do it too, minutes later (app/call_budget_sweeper.py)."""
        async with self._counter() as (_, budget):
            _, waiting = await _whole(lambda: budget.planned_calls(run_id))
            return await _whole(lambda: budget.refund_calls(waiting, self.now(), reason="run_over")) if waiting else 0

    async def ask(self, run_id: str, use: str, verb: str, prompt_key: str, prompt: str, *, want_since: datetime, object_ref: str) -> Reply:
        if (why := await self._prime_no()) is not None:
            raise Wait(why)
        async with self._counter() as (conn, budget):
            if (why := await _whole(lambda: self._lane(conn))) is not None:
                raise Wait(why)
            _, waiting = await self._counted(lambda: budget.planned_calls(run_id))
            call_id = waiting[0] if waiting else self._took(await self._counted(lambda: self._reserve(budget, run_id, use, 1)))
            guard = guard_reserved_call(budget, call_id, clock=self.now)
            market, bid_made = self._market(), False
            try:
                await self._counted(guard.__enter__)
                if not guard.allowed:
                    raise Wait(f"counter: {guard.refusal_reason}")      # the hour is full: the planned call stays held
                if market is None:
                    raise self._no(guard, "body_market_off")
                now, bid_made = self.now(), True
                want = WantV1(
                    want_id=run_id, family=FAMILY, producer=PRODUCER, verb=verb, tier=TIER, object_ref=object_ref, correlation_id=run_id,
                    opened_at=min(want_since, now), window=WantWindowV1(latest=now + timedelta(seconds=RPC_TIMEOUT_SEC)), lanes=LANES,
                    cost=ActCostV2(gpu_slot_s_by_lane={LANES[0]: CALL_MAX_SEC}))
                try:
                    decision = await market.bid(want)
                except Exception as exc:  # noqa: BLE001 -- a market that broke said nothing
                    raise self._no(guard, f"body: no_answer ({type(exc).__name__})") from exc
                if bind_verdict(decision, now, None).why != "funded":
                    raise self._no(guard, f"body: {getattr(decision, 'reason', None) or 'no_answer'}")
                await self._counted(guard.mark_dispatched)
                try:
                    payload = await self._call(verb, {prompt_key: prompt}, ROUTE, seat_wait_sec=SEAT_WAIT_SEC, timeout_sec=RPC_TIMEOUT_SEC,
                                               options={"max_tokens": MAX_TOKENS})
                except RpcPublishedToNobody as exc:
                    raise self._no(guard, "not_sent: no cortex worker is listening") from exc
                except Exception as exc:  # noqa: BLE001 -- the model may have run: counted
                    raise Lost(f"no reply: {type(exc).__name__}") from exc
                raw, served_by = gateway_reply(payload)
                if not guard.record_gateway_outcome(raw, served_by=served_by):
                    raise Wait(f"no_model: {guard.refund_reason}")
                if not payload.get("ok"):
                    raise Lost(f"verb_failed: {str(payload.get('error') or payload.get('status'))[:200]}")
                if not (text := str(payload.get("final_text") or "").strip()):
                    raise Lost("the model said nothing")
                return Reply(text=text, served_by=served_by)
            finally:
                if bid_made:
                    market.release(run_id)
                await self._after(guard.settle, "settled")

    @staticmethod
    def _no(guard: Any, why: str) -> Wait:
        guard.mark_refund(why)
        return Wait(why)


__all__ = ["CommissionCalls", "FAMILY", "Lost", "PRODUCER", "ROUTE", "Reply", "Wait", "lane_full"]
