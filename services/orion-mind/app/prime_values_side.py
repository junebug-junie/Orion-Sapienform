"""After a choice of Prime's, a second question: was one of the duties or articles at work in it, or none (rules in orion/prime/values.py; design
docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30, part 4). On when PRIME_VALUES_ENABLED is true.

**Orion's rule: nothing of the charter is read at the moment of choosing.** The files are opened inside the job below, and nowhere else. It
starts after the thought is over, and it keeps nothing of them: the next thought finds no text, no answer and no id on this object.

**Where it sits, and why.** ``tick`` starts it as its last step. By then the act is closed, the bid is given back, the thought's own records are
posted and the state is saved, so there is nothing left that it could change, fail or hold back. It is a task of its own, not a part of the tick:
the pool and Juniper's turns may keep a call waiting, and the tick also hears turns, settles acts and saves. It asks for its own seat in the
pool, on the route of the thought it is about, and gives up after LIMIT_SEC.

**It is over before the next choice may begin.** Two thoughts start at least PRIME_REFRACTORY_SEC apart, and that counts from the start of the first,
its own wait for a seat included. So the question only gets the time that is left of it. With too little left it is not asked, and the row says so: a
call can not be taken back from the pool, and it would stand in the line in front of the next thought, with the texts in it.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Collection, Mapping, Optional, Sequence

from orion.mindloop.backoff import classify_try
from orion.prime import intention as it
from orion.prime import values as pv
from orion.prime.thought import Applied, PrimeAnswerV1, RegulateMoveV1, TakeOnMoveV1

logger = logging.getLogger("orion-mind.prime")

SEAT_WAIT_SEC = 60.0        # for a place in the pool. Prime's own call may wait 600
CALL_SEC = 45.0             # for the model: about 5,500 tokens in, one or two sentences out
MARGIN_SEC = 15.0           # the bus waits this much longer, so that the gateway's own answer arrives first (app/llm_client.py)
LIMIT_SEC = SEAT_WAIT_SEC + CALL_SEC + MARGIN_SEC
SEAT_WAIT_LEAST_SEC = 5.0   # with less than this left for the wait, it is not asked
MAX_TOKENS = 400            # thinking is switched off in the request, as in Prime's own call, so none of this goes to it
POST_TIMEOUT_SEC = 3.0
VERB = "mind_prime_value"   # llm_call_usage.verb: its cost can be told from the cost of thinking

# The gateway neither publishes the question and its reply as a spark candidate nor puts the reply in the vector store. It would be a way back to Prime.
OPTIONS = {"verb": VERB, "skip_spark_candidate_publish": True, "skip_embedding_publish": True}


class ValuesSide:
    """Mixed into PrimeRuntime. Uses the loop's own ``s``, ``llm``, ``turns``, ``clock`` and ``_post_value``."""

    def _init_values(self) -> None:
        self._value_choice: Optional[pv.Choice] = None      # what the thought of this tick chose. Never in the state
        self._value_jobs: set[asyncio.Task] = set()

    def _values_on(self) -> bool:
        return bool(getattr(self.s, "PRIME_VALUES_ENABLED", False))

    # --- what the thought chose (reads only) ---------------------------------------------------------------------------------------
    def _note_choice(self, applied: Applied, answer: PrimeAnswerV1, *, thought_id: str, now: datetime, route: str, not_sent: Optional[str],
                     held_before: Mapping[str, str], waiting_before: Collection[str], shown: Sequence[str] = (), unknown: Any = None) -> None:
        """The last step of a thought that concluded. It changes nothing, and a fault in it never reaches the thought.
        One rule for every move: a refusal by a gate, a check or Hub is no choice, and an outcome nobody knows is one. ``unknown``: a pursuit stop
        that may have been carried out (the thought is told so, and the loop no longer holds it as its move)."""
        self._value_choice = None
        if not self._values_on():
            return
        try:
            sent = not_sent is None
            if isinstance(applied.move, RegulateMoveV1) and self.state.open_regulations:
                sent = sent and self.state.open_regulations[-1].written is not False
            chosen = pv.what_was_chosen(applied, sent=sent, held_before=held_before, waiting_before=waiting_before,
                                        drop_whys={d.concern_id: d.why for d in answer.concerns.drop}, shown=shown, unknown=unknown,
                                        order_refused=self._orders_refused(applied))
            if chosen:
                self._value_choice = pv.Choice(thought_id=thought_id, thought_at=now, route=route, reading=answer.reading, chosen=chosen)
                self._state_saved = False       # only a save from here on holds this choice
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_choice_not_noted thought=%s err=%s", thought_id, type(exc).__name__)

    def _orders_refused(self, applied: Applied) -> set[str]:
        """The concerns this thought took on and Hub refused at once: their take-on is over already, or waits only for its close to be sent."""
        out = set()
        for m in (applied.move, *applied.also_taken):
            if isinstance(m, TakeOnMoveV1):
                op = it.find_open(self.intentions, m.concern_id)
                if op is None or op.pending_close is not None:
                    out.add(m.concern_id)
        return out

    def _note_thought_closed(self, done: bool) -> None:
        if self._value_choice is not None:
            self._value_choice.act_closed = done

    # --- the question --------------------------------------------------------------------------------------------------------------
    def _start_value_question(self) -> None:
        """The last step of a tick. Starts the job and does not wait for it."""
        choice, self._value_choice = self._value_choice, None
        if choice is None:
            return
        choice.state_saved = self._state_saved      # read now: a later tick saves too
        waiting = any(not job.done() for job in self._value_jobs)
        job = asyncio.create_task(self._value_job(choice, waiting), name="orion-prime-value")
        self._value_jobs.add(job)
        job.add_done_callback(self._value_jobs.discard)

    async def _value_tick_failed(self, exc: BaseException) -> None:
        """The tick broke after a choice. Nothing is asked, and the row says so before the fault goes on its way."""
        choice, self._value_choice = self._value_choice, None
        if choice is not None:
            await self._store_value(choice, pv.no_answer(f"not asked: the tick failed after the choice: {type(exc).__name__}"), None)

    async def _value_job(self, choice: pv.Choice, one_is_open: bool) -> None:
        version: Optional[str] = None
        try:
            if one_is_open:
                answer = pv.no_answer("not asked: the question about the thought before it was still open")
            elif not choice.act_closed:
                answer = pv.no_answer("not asked: the close of the thought was not recorded")
            elif not choice.state_saved:
                answer = pv.no_answer("not asked: the state with the choice could not be saved")
            elif self._is_off():
                answer = pv.no_answer("not asked: Prime was switched off")
            elif self.turns.active():
                answer = pv.no_answer("not asked: a Juniper turn was running")
            elif (seat := self._value_seat_wait(choice)) < SEAT_WAIT_LEAST_SEC:
                answer = pv.no_answer("not asked: the next thought could have begun before there was an answer")
            else:
                texts = await asyncio.to_thread(pv.read_value_texts)
                version = texts.version
                answer = await self._ask_value(choice, texts, seat)
        except pv.ValuesUnread as exc:
            logger.warning("prime_value_texts_unread thought=%s why=%s", choice.thought_id, exc)     # every question fails until the files are right again
            answer = pv.no_answer(f"not asked: the duties and articles could not be read: {exc}")
        except asyncio.CancelledError:
            await self._store_value(choice, pv.no_answer("orion-mind was stopped before there was an answer"), version)
            raise
        except Exception as exc:  # noqa: BLE001
            answer = pv.no_answer(f"the question failed: {type(exc).__name__}")
        await self._store_value(choice, answer, version)

    def _value_seat_wait(self, choice: pv.Choice) -> float:
        """How long it may wait for a seat, so that the whole question ends before the next thought may start (orion/prime/state.py ``wants_to_think``)."""
        left = float(getattr(self.s, "PRIME_REFRACTORY_SEC", 0.0)) - (self.clock() - choice.thought_at).total_seconds()
        return min(SEAT_WAIT_SEC, left - CALL_SEC - MARGIN_SEC)

    async def _ask_value(self, choice: pv.Choice, texts: pv.ValueTexts, seat: float) -> pv.ValueAnswer:
        """The same client, route and settings as Prime's own call (orion/mindloop/runtime.py ``_call``), with short limits."""
        try:
            parsed, err, meta = await asyncio.wait_for(asyncio.to_thread(
                self.llm.request_json, system_prompt=pv.SYSTEM_PROMPT, user_prompt=pv.question_prompt(choice, texts), route=choice.route,
                max_tokens=MAX_TOKENS, temperature=self.identity.temperature, thinking=False, timeout_sec=CALL_SEC,
                pool_wait_sec=seat, extra_options=OPTIONS), min(LIMIT_SEC, seat + CALL_SEC + MARGIN_SEC))
        except asyncio.TimeoutError:
            return pv.no_answer(f"no answer within {min(LIMIT_SEC, seat + CALL_SEC + MARGIN_SEC):.0f} s")
        except Exception as exc:  # noqa: BLE001
            return pv.no_answer(f"the call failed: {type(exc).__name__}: {exc}")
        gateway = (meta or {}).get("gateway_error") if isinstance(meta, dict) else None
        gateway = gateway if isinstance(gateway, dict) else None
        if err == "json_parse_failed":
            return pv.unreadable("the answer is not JSON")
        if err or gateway or parsed is None:
            said = " ".join(str(x) for x in ((gateway or {}).get("error"), (gateway or {}).get("reason")) if x)
            return pv.no_answer(f"the call failed ({classify_try(err, gateway)}): {said or err or 'an empty answer'}")
        return pv.parse_value(parsed, texts.ids)

    async def _store_value(self, choice: pv.Choice, answer: pv.ValueAnswer, version: Optional[str]) -> None:
        """One row, in orion-durable-runs. A row that can not be stored is only logged."""
        try:
            row = pv.choice_value_row(choice, answer, named_at=self.clock(), text_version=version)
            logger.info("prime_choice_value thought=%s status=%s value=%s chose=%s reason=%s", row.thought_id, row.status, row.value_id or "-",
                        row.chose, row.reason or "-")
            await asyncio.to_thread(self._post_value, f"{self.s.PRIME_DURABLE_RUNS_URL.rstrip('/')}{pv.CHOICE_VALUE_PATH}",
                                    row.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("prime_choice_value_not_stored thought=%s err=%s", choice.thought_id, type(exc).__name__)

    async def _stop_values(self) -> None:
        jobs = [job for job in self._value_jobs if not job.done()]
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


__all__ = ["LIMIT_SEC", "ValuesSide"]
