"""One small model call for an explorer whose next steps are tied (issue #5619): the first caller of the shared model-call counter.

Order, from docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, "How one call is admitted": the counter (share, band, day and
hour), then the body's bid, whose no is final, then Prime's saved state (at rest or gathering, with a body
that is engaged or idle), then cortex and the GPU pool. A place given out at the counter is given back when no call reached a model. One reservation is one attempt: nothing here tries again. Every refusal says why, and the explorer
then keeps code's step.

Ties are far more than the share, so picks are spread over the day: at most one per (24 h / share). The same clock is the want's age.
It starts at boot, so a restart can not release a burst.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import AbstractContextManager
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from app.call_budget_sweeper import SESSION_LIMITS_SQL, _connect
from orion.core.bus.async_service import RpcPublishedToNobody
from orion.exploration.call_budget import CallBudgetConfig, PostgresCallBudget, reserved_model_call
from orion.physiology.binding import bind_verdict
from orion.schemas.exploration import ExplorationPickAnswerV1, ExplorationPickRequestV1
from orion.schemas.physiology_want import WantV1, WantWindowV1
from orion.schemas.grammar import ActCostV2

logger = logging.getLogger("orion-durable-runs.exploration-pick")

VERB, FAMILY, PRODUCER = "explore_next_step", "explore.step", "orion-durable-runs.exploration_pick.binding"
ROUTE = "quick_background"      # the small model at background priority; the agent route would run as system
BAND, TIER = 2, 2
SEAT_WAIT_SEC = 30.0            # a look has 300 s in all
CALL_MAX_SEC = 60.0             # the verb's own limit. The want states it as its cost: a family that closes no act is never measured, and
                                # an unmeasured one is priced as a whole hour of the lane
RPC_TIMEOUT_SEC = 120.0         # the seat wait, the verb's 60 s, and room for the reply
RETRY_AFTER_SEC = 120.0         # after a no, one physiology tick: a sooner bid reads the same prices
DAY_SEC = 86400.0

Call = Callable[..., Awaitable[dict[str, Any]]]


def gateway_reply(payload: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """The gateway's own reply inside a cortex result, and which worker served it. None: no step holds one."""
    for step in reversed(payload.get("steps") or []):
        got = ((step or {}).get("result") or {}).get("LLMGatewayService") if isinstance(step, dict) else None
        if isinstance(got, dict):
            raw = got.get("raw") if isinstance(got.get("raw"), dict) else None
            return raw, (got.get("meta") or {}).get("served_by") or (raw or {}).get("served_by")
    return None, None


def read_choice(text: str, n: int) -> int:
    """The number the model gave. Raises on anything that is not a whole number from 0 to n."""
    got = json.loads(text)
    choice = got.get("choice") if isinstance(got, dict) else None
    if isinstance(choice, bool) or not isinstance(choice, int) or not 0 <= choice <= n:
        raise ValueError(f"choice {choice!r} is not one of 0..{n}")
    return choice


async def _whole(fn: Callable[[], Any]) -> Any:
    """``fn`` in a thread, waited for also when this request is cancelled: the bill is never settled from half a step."""
    task = asyncio.ensure_future(asyncio.to_thread(fn))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait({task})
        raise


class ExplorationPicker:
    def __init__(self, dsn: Callable[[], str], share: int, *, market: Callable[[], Any], call: Call, prime_no: Callable[[], Awaitable[Optional[str]]],
                 connect: Callable[[str], AbstractContextManager[Any]] = _connect,
                 budget: Callable[..., Any] = PostgresCallBudget, lane_full: Optional[Callable[[Any], Optional[str]]] = None,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.dsn, self.share, self._market, self._call, self._connect, self._budget = dsn, share, market, call, connect, budget
        self._prime_no, self._lane_full = prime_no, lane_full       # lane_full: rule R33, None while it is switched off
        self.now, self.since, self._not_before = now, now(), None
        self._one = asyncio.Lock()
        self.counts: dict[str, int] = {}
        self.last: Optional[dict[str, Any]] = None

    @property
    def spacing(self) -> Optional[timedelta]:
        return timedelta(seconds=DAY_SEC / self.share) if self.share > 0 else None

    async def pick(self, ask: ExplorationPickRequestV1) -> ExplorationPickAnswerV1:
        answer = await self._pick(ask)
        key = answer.outcome if answer.outcome != "refused" else f"refused:{str(answer.reason).split(':')[0]}"
        self.counts[key] = self.counts.get(key, 0) + 1
        self.last = {"at": self.now().isoformat(), "pick_id": ask.pick_id, "outcome": answer.outcome, "reason": answer.reason}
        if key not in ("refused:exploration_share_zero", "refused:paced"):
            logger.info("exploration_pick pick_id=%s outcome=%s reason=%s served_by=%s options=%d", ask.pick_id, answer.outcome, answer.reason,
                        answer.served_by, len(ask.options))
        return answer

    def _open(self) -> tuple[Any, Any]:
        """Connecting may take 10 s, so it runs in a thread like every other database step."""
        with_conn = self._connect(self.dsn())
        return with_conn, with_conn.__enter__()

    async def _pick(self, ask: ExplorationPickRequestV1) -> ExplorationPickAnswerV1:
        def no(reason: str, served_by: Optional[str] = None) -> ExplorationPickAnswerV1:
            return ExplorationPickAnswerV1(pick_id=ask.pick_id, outcome="refused", reason=reason[:300], served_by=served_by)

        now = self.now()
        if self.spacing is None:
            return no("exploration_share_zero")
        if now < self.since + self.spacing or (self._not_before and now < self._not_before):
            return no("paced")
        if self._one.locked():
            return no("busy: another pick is under way")
        async with self._one:
            self._not_before = now + timedelta(seconds=RETRY_AFTER_SEC)
            try:
                with_conn, conn = await asyncio.to_thread(self._open)
            except Exception as exc:  # noqa: BLE001 -- no counter, no call
                return no(f"counter_unavailable: {type(exc).__name__}")
            try:
                return await self._reserved(ask, conn, no)
            except Exception as exc:  # noqa: BLE001 -- the look goes on with code's step
                logger.warning("exploration_pick_failed pick_id=%s", ask.pick_id, exc_info=True)
                return no(f"failed: {type(exc).__name__}: {exc}")
            finally:
                await asyncio.to_thread(with_conn.__exit__, None, None, None)

    async def _reserved(self, ask: ExplorationPickRequestV1, conn: Any, no: Callable[..., ExplorationPickAnswerV1]) -> ExplorationPickAnswerV1:
        def limits() -> None:
            for sql in SESSION_LIMITS_SQL:
                conn.execute(sql)
        await asyncio.to_thread(limits)
        guard = reserved_model_call(self._budget(conn, CallBudgetConfig(exploration_share=self.share)), "explorer", BAND,
                                    caller_ref=f"explorer:{ask.pick_id}", clock=self.now)
        market, bid_made = self._market(), False
        try:
            await _whole(guard.__enter__)
            if not guard.allowed:
                return no(str(guard.refusal_reason))
            if self._lane_full is not None and (why := await _whole(lambda: self._lane_full(conn))) is not None:
                guard.mark_refund(why)
                return no(why)
            if market is None:
                guard.mark_refund("body_market_off")
                return no("body_market_off")
            now, bid_made = self.now(), True
            decision = await market.bid(WantV1(
                want_id=ask.pick_id, family=FAMILY, producer=PRODUCER, verb=VERB, tier=TIER, object_ref=ask.start.ref, correlation_id=ask.pick_id,
                opened_at=self.since, window=WantWindowV1(latest=now + timedelta(seconds=RPC_TIMEOUT_SEC)), lanes=["fast"],
                cost=ActCostV2(gpu_slot_s_by_lane={"fast": CALL_MAX_SEC})))
            verdict = bind_verdict(decision, now, None)
            if verdict.why != "funded":
                # Stricter than the rule for held work: a look does not wait, and the design admits no model work on a full lane, so
                # ``queued_at_pool`` is a no too. Full means the market's hourly line. The live queue is rule R33, above, behind its own switch.
                why = f"body: {getattr(decision, 'reason', None) or 'no_answer'}"
                guard.mark_refund(why)
                return no(why)
            why = await self._prime_no()
            if why is not None:
                # The explorer asked when Prime allowed it. The steps above can take many seconds: a thought or a strain may have begun since.
                guard.mark_refund(why)
                return no(why)
            await _whole(guard.mark_dispatched)
            try:
                payload = await self._call(
                    VERB, {"start": ask.start.model_dump(include={"kind", "label"}),
                           "options": [o.model_dump(include={"kind", "label"}) for o in ask.options]},
                    ROUTE, seat_wait_sec=SEAT_WAIT_SEC, timeout_sec=RPC_TIMEOUT_SEC, options=answer_shape(len(ask.options)))
            except RpcPublishedToNobody:
                # Only this one. Its parent RpcNoListener can come after a worker took the request, so that call is counted.
                guard.mark_refund("not_sent:no_listener")
                return no("not_sent: no cortex worker is listening")
            raw, served_by = gateway_reply(payload)
            if not guard.record_gateway_outcome(raw, served_by=served_by):
                return no(f"no_model: {guard.refund_reason}", served_by)
            if not payload.get("ok"):
                return no(f"verb_failed: {payload.get('error') or payload.get('status')}", served_by)
            try:
                choice = read_choice(str(payload.get("final_text") or ""), len(ask.options))
            except ValueError as exc:
                return no(f"unusable_answer: {exc}", served_by)
            if choice == 0:
                return ExplorationPickAnswerV1(pick_id=ask.pick_id, outcome="stopped", reason="the model chose to stop", served_by=served_by)
            return ExplorationPickAnswerV1(pick_id=ask.pick_id, outcome="picked", ref=ask.options[choice - 1].ref, served_by=served_by)
        finally:
            if bid_made:
                market.release(ask.pick_id)
            if await _whole(guard.settle) == "consumed":
                self.since = self.now()     # only a call that was counted meets the want and starts the wait for the next one

    def health(self) -> dict[str, Any]:
        return {"share": self.share, "spacing_sec": self.spacing.total_seconds() if self.spacing else None, "since": self.since.isoformat(),
                "counts": dict(self.counts), "last": self.last}


def answer_shape(n: int) -> dict[str, Any]:
    return {"structured_output_schema": {"type": "object", "additionalProperties": False, "required": ["choice"],
                                         "properties": {"choice": {"type": "integer", "enum": list(range(n + 1))}}},
            "structured_output_schema_name": VERB, "structured_output_method": "json_object_schema",
            "structured_output_thinking_policy": "disabled_for_artifact", "max_tokens": 64}
