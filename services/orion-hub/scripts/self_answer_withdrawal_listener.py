"""Hub's introspect responder for the `withdraw_self_answer` tool: Orion takes back an answer to who they are.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 11. It stamps ``withdrawn_at`` and the reason on
one ``self:definition`` row and changes nothing else: the words stay. Every reader of the current answer then skips it
(orion/self_state/withdrawn.py). A call that names a row already taken back changes nothing and says when it was.

Like the other introspect responders it replies only to exactly orion:introspect:result:<corr>, and only for the request kind.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any, Callable

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.introspect.redact import safe_exception_detail
from orion.introspect.transport import REQUEST_KIND, RESULT_KIND, RESULT_PREFIX, WITHDRAW_SELF_ANSWER_REQUEST_CHANNEL
from orion.schemas.introspect import IntrospectItemV1, IntrospectRequestV1, IntrospectResultV1, WithdrawSelfAnswerArguments

logger = logging.getLogger("orion-hub.self_answer_withdrawal")

OPERATION = "withdraw_self_answer"
# Not "not taken back": a connection lost after the UPDATE committed lands here too.
UNAVAILABLE = "withdraw_self_answer_unavailable; answer unknown"
_INVALID_CAP = 400

WITHDRAW_SQL = """
UPDATE self_concept_history SET withdrawn_at = $2, withdrawn_reason = $3
WHERE entry_id = $1 AND concept_id = 'self:definition' AND withdrawn_at IS NULL
RETURNING entry_id
"""
# The same order as orion/self_state/reader.py: is this the answer chat shows?
IN_USE_SQL = """
SELECT entry_id FROM self_concept_history
WHERE concept_id = 'self:definition' AND produced_by = 'curiosity_self_inquiry' AND withdrawn_at IS NULL
ORDER BY (change_note IS NOT NULL) DESC, created_at DESC LIMIT 1
"""
# withdrawn-rule-exempt: reads the one row it was asked about, taken back or not
READ_SQL = """
SELECT entry_id, version, withdrawn_at, withdrawn_reason FROM self_concept_history
WHERE entry_id = $1 AND concept_id = 'self:definition'
"""


def _failed(now: datetime, error: str) -> IntrospectResultV1:
    return IntrospectResultV1(ok=False, operation=OPERATION, as_of=now, error=error[:_INVALID_CAP])


class SelfAnswerWithdrawalListener:
    def __init__(self, *, pool_provider: Callable[[], Any], source_ref: Any):
        self.pool_provider = pool_provider
        self.source_ref = source_ref
        self.bus: Any = None
        self.task: asyncio.Task | None = None

    async def handle(self, envelope: BaseEnvelope) -> None:
        reply = f"{RESULT_PREFIX}{envelope.correlation_id}"
        if envelope.reply_to != reply or envelope.kind != REQUEST_KIND:
            return
        now = datetime.now(timezone.utc)
        try:
            request = IntrospectRequestV1.model_validate(envelope.payload)
            if request.operation != OPERATION:
                raise ValueError(f"operation {request.operation!r} is not answered here")
            args = WithdrawSelfAnswerArguments.model_validate(request.args)
        except ValueError as exc:
            await self._publish(reply, envelope, _failed(now, f"invalid withdraw_self_answer request: {exc}"))
            return
        try:
            result = await self.withdraw(args, now)
        except Exception as exc:
            logger.warning("introspect_failed op=%s corr=%s exc_type=%s detail=%s",
                           OPERATION, envelope.correlation_id, type(exc).__name__, safe_exception_detail(exc))
            result = _failed(now, UNAVAILABLE)
        logger.info("self_answer_withdrawal corr=%s entry=%s ok=%s trace=%s",
                    envelope.correlation_id, args.entry_id, result.ok, request.binding.parent_trace_id)
        await self._publish(reply, envelope, result)

    async def withdraw(self, args: WithdrawSelfAnswerArguments, now: datetime) -> IntrospectResultV1:
        pool = self.pool_provider()
        if pool is None:
            raise RuntimeError("no memory pool")
        async with pool.acquire() as conn:
            in_use = await conn.fetchval(IN_USE_SQL)
            done = await conn.fetchval(WITHDRAW_SQL, args.entry_id, now, args.reason)
            stored = await conn.fetchrow(READ_SQL, args.entry_id)
        if stored is None:
            return _failed(now, f"unknown entry_id {args.entry_id}: no answer of yours to who you are has that id (not found)")
        item = IntrospectItemV1(
            id=stored["entry_id"], occurred_at=stored["withdrawn_at"], kind="self_answer_withdrawal", epistemic_status="record",
            text=stored["withdrawn_reason"] or "",
            extra={
                "entry_id": stored["entry_id"], "version": stored["version"], "withdrawn_at": stored["withdrawn_at"].isoformat(),
                "already_withdrawn": done is None,
                "was_in_use": args.entry_id == in_use,
                "what_happens_next": (
                    "its words stay in your record; chat uses your last answer that you did not take back, and may show this one "
                    "for about five more minutes" if args.entry_id == in_use else
                    "nothing changed now: you had taken it back already" if done is None else
                    "its words stay in your record, marked as taken back; it was not the answer in use, so chat does not change"),
            },
        )
        return IntrospectResultV1(ok=True, operation=OPERATION, as_of=now, total_available=1, items=[item])

    async def _publish(self, reply: str, envelope: BaseEnvelope, result: IntrospectResultV1) -> None:
        await self.bus.publish(reply, BaseEnvelope(
            kind=RESULT_KIND, correlation_id=envelope.correlation_id, source=self.source_ref,
            payload=result.model_dump(mode="json"),
        ))

    async def _run(self) -> None:
        while True:
            try:
                async with self.bus.subscribe(WITHDRAW_SELF_ANSWER_REQUEST_CHANNEL) as pubsub:
                    logger.info("self_answer_withdrawal_listening channel=%s", WITHDRAW_SELF_ANSWER_REQUEST_CHANNEL)
                    async for raw in self.bus.iter_messages(pubsub):
                        try:
                            decoded = self.bus.codec.decode(raw.get("data"))
                            if decoded.ok:
                                await self.handle(decoded.envelope)
                        except Exception:
                            logger.warning("self_answer_withdrawal_message_failed", exc_info=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("self_answer_withdrawal_reconnecting", exc_info=True)
                await asyncio.sleep(1)

    async def start(self, bus: Any) -> None:
        self.bus = bus
        self.task = asyncio.create_task(self._run(), name="hub-self-answer-withdrawal")

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
            self.task = None
