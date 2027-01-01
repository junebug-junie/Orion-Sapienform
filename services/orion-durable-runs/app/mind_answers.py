"""What Orion said when something came back to them: the writes of ``mind_answer`` in this service (Join 6, part 6c; orion/mind_answer.py).

* ``answer_back``: a picture run's answers, and the pursuits Orion asked for there. The pursuit goes through the cortex verb skills.pursuit.v1,
  as every pursuit does. What the reply said decides nothing about it: the pursuit's own row says whether it opened.
* ``past_act`` / ``store_act_answer``: was a concern Prime took up before worth it (GET and POST /prime/worth-doing, orion/prime/worth_doing.py).

Only used with WAY_ROUND_ANSWERS_ENABLED. Logs carry ids and counts, never words."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence
from uuid import uuid4

from pydantic import ValidationError

from orion.mind_answer import FULL_HOUSE, INSERT_SQL, answer_id_for, next_showing, one_line, showings
from orion.prime.worth_doing import ABOUT_MAX, CAME_MAX, PastActV1, WorthDoingAnswerV1, WorthDoingReadV1
from orion.pursuit.verb import REFUSED, STORED, UNKNOWN, picture_request, pursuit_of, result_of
from orion.schemas.mind_answer import MindAnswerV1
from orion.schemas.orion_pursuit import PursuitActRequestV1, PursuitTurnEndV1
from orion.schemas.orion_want import WAIT_JUNIPER_CHAT

logger = logging.getLogger("orion-durable-runs.mind_answers")

CORTEX_CHANNEL = "orion:cortex:exec:request:background"
CORTEX_REPLY_PREFIX = "orion:exec:result:"
CORTEX_TIMEOUT_SEC = 20.0  # the verb's own wait for this service is 8 s

OPENED_SQL = """
SELECT pursuit_id, state FROM orion_pursuit WHERE opened_turn_id = %(run)s AND words = %(words)s LIMIT 1
"""

# One past concern of Prime's. Not one the look-back may still draw (it asks about acts of its own window), and none that it did draw or that
# Orion chose for it: those are asked there. A want has questions of its own, and a replica's plan was never Prime's choice.
PAST_ACT_SQL = """
SELECT act_id, actor, verb, object_ref, goal_ref, correlation_id, opened_at, closed_at, outcome_note FROM grammar_acts g
 WHERE actor = 'prime' AND verb = 'predict' AND closed_at IS NOT NULL
   AND opened_at < %(newest)s AND opened_at >= %(oldest)s
   AND coalesce(goal_ref, '') NOT LIKE 'want:%%' AND coalesce(object_ref, '') NOT LIKE 'curiosity_replica_plan:%%'
   AND act_id <> ALL(%(done)s::text[])
   AND NOT EXISTS (SELECT 1 FROM mind_answer m WHERE m.source_ref = 'act:' || g.act_id AND (m.shown_count >= 2 OR m.answer <> 'not_answered'))
 ORDER BY opened_at DESC, act_id LIMIT 5
"""
ASKED_TODAY_SQL = "SELECT 1 AS yes FROM mind_answer WHERE source_ref LIKE 'act:%%' AND answered_at > %(since)s LIMIT 1"
SHOWN_SQL = "SELECT source_ref, about_ref, shown_count, answer FROM mind_answer WHERE source_ref = %(ref)s"
OLDEST_DAYS = 60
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

    async def _opened(self, run_id: str, words: str) -> Optional[Mapping[str, Any]]:
        """By the run and the words, as the store of pursuits does it: one answer to two guesses opens one pursuit, and both rows name it."""
        async with self.pool.connection() as conn:
            return await (await conn.execute(OPENED_SQL, {"run": run_id, "words": words})).fetchone()

    async def _go_after(self, run_id: str, row: Mapping[str, Any], ask: Mapping[str, Any]) -> dict[str, Any]:
        """The pursuit about this guess's claim (the ref that seats in the now go by), opened with what is next. A second run of the step finds the first one's pursuit."""
        words, because, about = ask["what"], row["reason"] or ask["what"], row["about_ref"]
        found = await self._opened(run_id, words)
        status, why = STORED, None
        if found is None:
            try:
                act = PursuitActRequestV1(op="open", turn_id=run_id, words=words, about="question", about_ref=about, because=because)
            except ValidationError as exc:
                return {"pursue": True, "pursue_refused": why_not(REFUSED, "; ".join(str(e["msg"]) for e in exc.errors(include_input=False, include_url=False)))}
            from app.pursuit_store import PICTURE_ASKS

            # ``back`` holds only what stood in the prompt the model answered. The store opens this one thing and nothing else in the run's name.
            asks, one = PICTURE_ASKS.setdefault(run_id, set()), (act.about_ref, act.words)
            asks.add(one)
            try:
                status, why, _ = await self.send(act)
            finally:
                asks.discard(one)
                if not asks:
                    PICTURE_ASKS.pop(run_id, None)
            found = await self._opened(run_id, words)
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


async def past_act(pool: Any, self_dir: Any, now: datetime) -> WorthDoingReadV1:
    """The one act a thought of Prime's is asked about now, with its facts, or why there is none. No mark of code's and no earlier answer is in it."""
    from app.look_back_poll import reader
    from app.look_back_store import DRAWS_UP_TO_DAYS, LookBackStore, act_facts  # ids and facts. The look-back's answers stay there.

    try:
        drawn = LookBackStore(self_dir).asked_about()
    except FileNotFoundError:
        # An unmounted directory must never read as "the look-back asked nothing".
        return WorthDoingReadV1(reason="look_back_unread")
    fetch = reader(pool)
    if await fetch(ASKED_TODAY_SQL, {"since": now - timedelta(hours=24)}):
        return WorthDoingReadV1(reason="asked_today")
    acts = await fetch(PAST_ACT_SQL, {"newest": now - timedelta(days=DRAWS_UP_TO_DAYS + 1), "oldest": now - timedelta(days=OLDEST_DAYS), "done": sorted(drawn)})
    for act in acts:
        if (facts := await act_facts(fetch, act, now=now)) is None:
            continue
        when, meant, came = facts
        return WorthDoingReadV1(act=PastActV1(source_ref=f"act:{act['act_id']}", when=when, about=one_line(meant, ABOUT_MAX), came=one_line(came, CAME_MAX)))
    return WorthDoingReadV1(reason="nothing_to_ask")


async def store_act_answer(pool: Any, said: WorthDoingAnswerV1) -> bool:
    """True when this call wrote the row. The thought is the run; the act is both what came back and what it is about."""
    async with pool.connection() as conn:
        rows = await (await conn.execute(SHOWN_SQL, {"ref": said.source_ref})).fetchall()
    nth = next_showing(showings(rows), said.source_ref, said.source_ref)
    if nth is None:
        return False
    return await store(pool, [{"answer_id": answer_id_for(said.source_ref, said.source_ref, said.thought_id), "source_ref": said.source_ref, "about_ref": said.source_ref,
                               "run_id": said.thought_id, "shown_count": nth, "answer": said.answer, "reason": said.reason, "answered_at": said.answered_at}]) == 1
