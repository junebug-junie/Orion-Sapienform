"""What Orion said when something came back to them: the writes of ``mind_answer`` in this service (Join 6, part 6c; orion/mind_answer.py).

* ``answer_back``: a picture run's answers, and the pursuits Orion asked for there. The pursuit goes through the cortex verb skills.pursuit.v1,
  as every pursuit does. What the reply said decides nothing about it: the pursuit's own row says whether it opened.
* ``past_act`` / ``store_act_answer``: was one of Prime's past take-ons worth doing (POST /prime/worth-doing, GET the same).

Only used with WAY_ROUND_ANSWERS_ENABLED. Logs carry ids and counts, never words."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence
from uuid import uuid4

from pydantic import ValidationError

from orion.mind_answer import FULL_HOUSE, INSERT_SQL, one_line
from orion.pursuit.verb import REFUSED, STORED, UNKNOWN, picture_request, pursuit_of, result_of
from orion.schemas.mind_answer import MindAnswerV1
from orion.schemas.orion_pursuit import PursuitActRequestV1, PursuitTurnEndV1
from orion.schemas.orion_want import WAIT_JUNIPER_CHAT

logger = logging.getLogger("orion-durable-runs.mind_answers")

CORTEX_CHANNEL = "orion:cortex:exec:request:background"
CORTEX_REPLY_PREFIX = "orion:exec:result:"
CORTEX_TIMEOUT_SEC = 20.0  # the verb's own wait for this service is 8 s

OPENED_SQL = """
SELECT pursuit_id, state FROM orion_pursuit WHERE opened_turn_id = %(run)s AND words = %(words)s AND about_ref = %(about)s LIMIT 1
"""
Send = Callable[[PursuitActRequestV1], Awaitable[tuple[str, Optional[str], Optional[str]]]]


def send_through_cortex(bus: Callable[[], Any], source: Callable[[], Any]) -> Send:
    """(stored | refused | outcome_unknown, why, the pursuit). No answer is unknown, and nothing is sent twice."""
    async def send(act: PursuitActRequestV1) -> tuple[str, Optional[str], Optional[str]]:
        from orion.core.bus.bus_schemas import BaseEnvelope

        corr = str(uuid4())
        req, reply = picture_request(act, request_id=f"picture-{act.op}-{corr}"), f"{CORTEX_REPLY_PREFIX}{corr}"
        try:
            live = bus()
            msg = await live.rpc_request(
                CORTEX_CHANNEL, BaseEnvelope(kind=req.kind, source=source(), correlation_id=corr, reply_to=reply, payload=req.model_dump(mode="json")),
                reply_channel=reply, timeout_sec=CORTEX_TIMEOUT_SEC, require_listener=True)
            decoded = live.codec.decode(msg.get("data"))
            payload = decoded.envelope.payload if decoded.ok else None
        except Exception as exc:  # noqa: BLE001 -- no answer is not a yes
            return UNKNOWN, type(exc).__name__, None
        return (*result_of(payload), pursuit_of(payload))
    return send


async def store(pool: Any, rows: Sequence[Mapping[str, Any]]) -> int:
    """How many were new. A row that is stored already stays as it is."""
    n = 0
    async with pool.connection() as conn, conn.transaction():
        for row in rows:
            n += max(0, (await conn.execute(INSERT_SQL, MindAnswerV1.model_validate(row).model_dump())).rowcount)
    return n


def why_not(status: str, why: Optional[str]) -> str:
    """In words Orion can be told. A full house has one name, whatever the verb wrote around it."""
    if why and FULL_HOUSE in why:
        return FULL_HOUSE
    return one_line(f"it was refused: {why or 'no reason was given'}" if status == REFUSED else f"whether it opened is unknown ({why or 'no answer'})", 300)


class PictureAnswers:
    """The step ``answer_back`` of a picture run."""

    def __init__(self, pool: Any, send: Send, turn_ended: Callable[[PursuitTurnEndV1], Awaitable[Any]],
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.send, self.turn_ended, self.now = pool, send, turn_ended, now

    async def _opened(self, run_id: str, words: str, about: str) -> Optional[Mapping[str, Any]]:
        async with self.pool.connection() as conn:
            return await (await conn.execute(OPENED_SQL, {"run": run_id, "words": words, "about": about})).fetchone()

    async def _go_after(self, run_id: str, row: Mapping[str, Any], ask: Mapping[str, Any]) -> dict[str, Any]:
        """The pursuit about this guess, opened with what is next. A second run of the step finds the first one's pursuit."""
        words, because, about = ask["what"], row["reason"] or ask["what"], row["source_ref"]
        found = await self._opened(run_id, words, about)
        status, why = STORED, None
        if found is None:
            try:
                act = PursuitActRequestV1(op="open", turn_id=run_id, words=words, about="question", about_ref=about, because=because)
            except ValidationError as exc:
                return {"pursue": True, "pursue_refused": why_not(REFUSED, "; ".join(str(e["msg"]) for e in exc.errors(include_input=False, include_url=False)))}
            status, why, _ = await self.send(act)
            found = await self._opened(run_id, words, about)
        if found is None:
            return {"pursue": True, "pursue_refused": why_not(status, why)}
        if found["state"] == "open" and ask.get("next"):
            more = {"now": {}, "at": {"at": self.now() + timedelta(hours=int(ask.get("hours") or 1))}, "wait": {"wait_ref": WAIT_JUNIPER_CHAT}}[ask["next"]]
            said, why, _ = await self.send(PursuitActRequestV1(op="next", turn_id=run_id, pursuit_id=found["pursuit_id"], because=because, next=ask["next"], **more))
            if said != STORED:  # then it rests, as any pursuit whose turn ended with no choice
                logger.warning("mind_answer_next_not_stored run=%s pursuit=%s status=%s", run_id, found["pursuit_id"], said)
        return {"pursue": True, "pursuit_id": found["pursuit_id"]}

    async def __call__(self, run_id: str, back: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        rows = []
        for one in back:
            row, ask = {k: v for k, v in one.items() if k != "ask"}, one.get("ask")
            if ask:
                try:
                    row.update(await self._go_after(run_id, row, ask))
                except Exception as exc:  # noqa: BLE001 -- the answer is stored either way
                    logger.warning("mind_answer_pursue_failed run=%s err=%s", run_id, type(exc).__name__)
                    row.update(pursue=True, pursue_refused=why_not(UNKNOWN, type(exc).__name__))
            rows.append(row)
        opened = sum(bool(r["pursuit_id"]) for r in rows)
        if any(r["pursue"] for r in rows):
            # What the picture was made from can hold outside content. No list is said, so the pursuit counts as marked.
            await self.turn_ended(PursuitTurnEndV1(turn_id=run_id, outside_sources=None, ran=True))
        await store(self.pool, rows)
        logger.info("mind_answers_stored run=%s rows=%d pursuits=%d", run_id, len(rows), opened)
        return {"asked": len(rows), "answered": sum(r["answer"] != "not_answered" for r in rows), "pursued": sum(bool(r["pursue"]) for r in rows), "opened": opened}
